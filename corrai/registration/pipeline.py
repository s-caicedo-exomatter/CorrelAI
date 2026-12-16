"""Register every frame group of a field to its SE reference.

Pipeline per moving frame group (see ``README`` for the rationale):

1. **Metadata initialisation** – stage coordinates give ``T_metadata``.
2. **Working grid** – reference and moving images resampled to a common pitch
   (the coarser of the two), so proxies are compared at equal resolution.
3. **Global translation** – masked NCC over a search window around the
   metadata prediction, for every candidate proxy pair (reference channel ×
   moving channel × {intensity, gradient} × polarity). The pair with the
   highest peak-to-sidelobe ratio wins; agreement among the top candidates is
   recorded as ``consensus``.
4. **Refinement** – SimpleITK Mattes-MI similarity/affine starting from the
   translation; accepted only if MI improves and the transform stays physical.
5. **Quality** – NCC / NMI before vs after, and tile residuals → drift.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..loaders.channel import Field
from . import proxies as P
from .quality import drift_summary, ncc, normalized_mi, tile_residuals
from .refine import refine_mi
from .search import search_translation
from .transforms import (FrameGroup, PairResult, decompose, frame_groups, metadata_transform,
                         scale_matrix, warp_to_reference)

# proxy kinds whose sign can flip between modalities (search also the most negative NCC)
INVERTIBLE_KINDS = ("intensity", "ws_mask")

REF_CANDIDATES = {
    "EDS": ("SE", "BSD_COMP"),
    "AFM": ("SE", "BSD_HEIGHT", "BSD_COMP"),
    "FIRE": ("SE", "BSD_HEIGHT", "BSD_COMP"),
}


@dataclass
class RegConfig:
    """Tunable parameters (defaults used for all three samples)."""

    search_radius_um: float | dict[str, float] = 15.0  # float or {group_name: radius}
    min_overlap: float | dict[str, float] = 0.25      # float or {group_name: fraction}
    max_candidates: int = 6
    kinds: tuple[str, ...] = ("intensity", "gradient")  # also "ws_mask", "ws_boundary" (watershed)
    refine: bool = True
    max_rotation_deg: float = 3.0
    max_scale_dev: float = 0.1
    max_shear: float = 0.05
    consensus_tol_um: float = 0.5
    feature_scales_um: tuple[float | None, ...] = (None, 1.0)  # None -> 2 × working pitch
    weak_psr: float = 6.0          # below this (or low consensus) try chained references
    fallback_psr: float = 5.0      # below this + low consensus -> keep stage coordinates
    coarse_max_px: int = 600       # candidate screen runs on a pyramid level at most this large
    extra: dict[str, Any] = field(default_factory=dict)

    def radius(self, group: str) -> float:
        r = self.search_radius_um
        return float(r.get(group, r.get("default", 15.0))) if isinstance(r, dict) else float(r)

    def overlap(self, group: str) -> float:
        """Minimum overlap (fraction of the smaller image) for ``group``.

        Use ~0.9 for a scan known to be nested inside the reference field: it
        stops partial-overlap positions at the field edge from winning.
        """
        o = self.min_overlap
        return float(o.get(group, o.get("default", 0.25))) if isinstance(o, dict) else float(o)


@dataclass
class Working:
    """Images of one candidate on the working grid."""

    label: str
    img: np.ndarray
    mask: np.ndarray


def _to_working(img: np.ndarray, pitch_in, pw: float) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(img)
    w = P.resample_to_pitch(img, pitch_in, pw)
    m = P.resample_to_pitch(finite.astype(np.float32), pitch_in, pw) > 0.99
    return w, m


def _moving_candidates(fld: Field, g: FrameGroup, cap: int) -> list[tuple[str, np.ndarray]]:
    """(label, base image) candidates for a moving group, most useful first."""
    chans = [fld[k] for k in g.keys]
    out: list[tuple[str, np.ndarray]] = []
    if g.name.startswith("EDS"):
        if fld.cubes:
            cube = next(iter(fld.cubes.values()))
            if cube.shape == g.shape and np.allclose(cube.extent_um, g.extent_um, atol=1e-3):
                out.append(("eds_cube:total_counts", cube.total_counts().astype(np.float32)))
        def structure(c):
            # spatial structure = std of a smoothed, normalised map (noise averages out)
            return float(cv2.GaussianBlur(P.robust_normalise(c.data), (0, 0), 2.0).std())
        maps = sorted((c for c in chans if c.modality == "EDS_MAP"), key=structure, reverse=True)
        out += [(c.key, P.base_image(c)) for c in maps]
    else:
        def pref(c):
            proc = c.attrs.get("processing") == "processed"
            return (c.modality != "AFM_HEIGHT", not proc, c.attrs.get("direction") != "retrace", c.key)
        out += [(c.key, P.base_image(c)) for c in sorted(chans, key=pref)]
    return out[:cap]


def landmark_transform(moving_px: tuple[float, float], reference_px: tuple[float, float],
                       T_metadata: np.ndarray) -> np.ndarray:
    """Initial transform from one manual landmark (e.g. a scratch picked by eye).

    Keeps the metadata transform's linear part (pixel-size ratio) and sets the
    translation so that ``moving_px`` (col, row) lands on ``reference_px`` (col, row).
    """
    T = np.array(T_metadata, dtype=np.float64, copy=True)
    T[:2, 2] = 0.0
    mapped = T @ np.array([moving_px[0], moving_px[1], 1.0])
    T[0, 2] = reference_px[0] - mapped[0]
    T[1, 2] = reference_px[1] - mapped[1]
    return T


def register_group(fld: Field, g: FrameGroup, cfg: RegConfig,
                   extra_refs: list[tuple[str, np.ndarray]] | None = None,
                   init_T: np.ndarray | None = None) -> PairResult:
    """Register one moving frame group to the field's reference channel.

    ``extra_refs`` are additional reference-grid images (e.g. EDS maps already
    warped onto the SE grid by their own registration) offered as proxies;
    this lets a hard pair be solved through an easier intermediate modality.
    ``init_T`` (moving px → reference px) replaces the stage-coordinate
    initialisation, e.g. from :func:`landmark_transform`; ``T_metadata`` in the
    result then records this initialisation.
    """
    ref = fld[fld.reference]
    mov0 = fld[g.keys[0]]
    T_meta = metadata_transform(mov0, ref) if init_T is None else np.asarray(init_T, dtype=np.float64)
    pr, pm = ref.pixel_size_um, mov0.pixel_size_um
    pw = max(abs(pr[0]), abs(pr[1]), abs(pm[0]), abs(pm[1]))
    S_ref = scale_matrix(abs(pr[1]) / pw, abs(pr[0]) / pw)
    S_mov = scale_matrix(abs(pm[1]) / pw, abs(pm[0]) / pw)
    T_meta_w = S_ref @ T_meta @ np.linalg.inv(S_mov)
    pred_rc = (T_meta_w[1, 2], T_meta_w[0, 2])

    ref_group = next(x for x in frame_groups(fld) if x.name == "REF")
    wanted = REF_CANDIDATES.get(g.name.split("_")[0], ("SE",))
    ref_cands = [fld[k] for k in ref_group.keys if fld[k].modality in wanted]
    ref_cands.sort(key=lambda c: (wanted.index(c.modality), c.key != fld.reference, c.key))
    scales = sorted({2.0 * pw if f is None else max(float(f), 2.0 * pw) for f in cfg.feature_scales_um})

    def W(label, img, pitch) -> Working:
        w, m = _to_working(img, pitch, pw)
        return Working(label, w, m)

    ref_w = [W(c.key, P.base_image(c), pr) for c in ref_cands]
    ref_w += [W(lbl, img, pr) for lbl, img in (extra_refs or [])]
    mov_w = [W(lbl, img, pm) for lbl, img in _moving_candidates(fld, g, cfg.max_candidates)]
    radius_px = cfg.radius(g.name) / pw
    min_ov = cfg.overlap(g.name)

    # coarse level for the candidate screen (keeps big fields tractable)
    f = max(1, int(np.ceil(max(max(r.img.shape) for r in ref_w) / cfg.coarse_max_px)))

    def down(a, interp=cv2.INTER_AREA):
        if f == 1:
            return a
        return cv2.resize(a.astype(np.float32), (max(a.shape[1] // f, 4), max(a.shape[0] // f, 4)),
                          interpolation=interp)

    cands = []
    for rw in ref_w:
        for mw in mov_w:
            for kind in cfg.kinds:
                for fs in scales:
                    a = down(P.make_proxy(rw.img, kind, pw, fs))
                    b = down(P.make_proxy(mw.img, kind, pw, fs))
                    ma = down(rw.mask.astype(np.float32)) > 0.99
                    mb = down(mw.mask.astype(np.float32)) > 0.99
                    try:
                        pk = search_translation(a, b, (pred_rc[0] / f, pred_rc[1] / f), radius_px / f, ma, mb,
                                                allow_inversion=(kind in INVERTIBLE_KINDS),
                                                min_overlap=min_ov)
                    except RuntimeError:
                        continue
                    pk.offset_rc = (pk.offset_rc[0] * f, pk.offset_rc[1] * f)
                    cands.append({"ref": rw.label, "mov": mw.label, "kind": kind, "scale_um": fs, "peak": pk})
    if not cands:
        raise RuntimeError(f"{fld.sample}/{fld.name}/{g.name}: no candidate produced a valid overlap")
    cands.sort(key=lambda d: -d["peak"].psr)
    best = cands[0]
    tol = cfg.consensus_tol_um / pw
    top = cands[:5]
    consensus = float(np.mean([np.hypot(c["peak"].offset_rc[0] - best["peak"].offset_rc[0],
                                        c["peak"].offset_rc[1] - best["peak"].offset_rc[1]) <= tol for c in top]))

    rw = next(x for x in ref_w if x.label == best["ref"])
    mw = next(x for x in mov_w if x.label == best["mov"])
    if f > 1:  # polish the winner at full working resolution
        a = P.make_proxy(rw.img, best["kind"], pw, best["scale_um"])
        b = P.make_proxy(mw.img, best["kind"], pw, best["scale_um"])
        fine = search_translation(a, b, best["peak"].offset_rc, 2.0 * f, rw.mask, mw.mask,
                                  allow_inversion=(best["kind"] in INVERTIBLE_KINDS), min_overlap=min_ov)
        best["peak"].offset_rc = fine.offset_rc
        best["peak"].ncc = fine.ncc
    T_w0 = np.eye(3)
    T_w0[0, 2], T_w0[1, 2] = best["peak"].offset_rc[1], best["peak"].offset_rc[0]
    fs = best["scale_um"]
    a_int = P.make_proxy(rw.img, "intensity", pw, fs)
    b_int = best["peak"].polarity * P.make_proxy(mw.img, "intensity", pw, fs)
    a_gr = P.make_proxy(rw.img, "gradient", pw, fs)
    b_gr = P.make_proxy(mw.img, "gradient", pw, fs)
    # proxy of the winning kind (identical to the above for intensity/gradient)
    if best["kind"] == "intensity":
        a_best, b_best = a_int, b_int
    elif best["kind"] == "gradient":
        a_best, b_best = a_gr, b_gr
    else:
        a_best = P.make_proxy(rw.img, best["kind"], pw, fs)
        b_best = best["peak"].polarity * P.make_proxy(mw.img, best["kind"], pw, fs)

    warnings: list[str] = []
    T_w, method, refine_info = T_w0, "translation (masked NCC)", None
    if cfg.refine:
        kind = "affine" if min(mw.img.shape) >= 150 else "similarity"
        try:
            r = refine_mi(a_best, b_best, T_w0, kind, rw.mask, mw.mask)
            d = decompose(r["T"])
            dT = np.hypot(*(r["T"][:2, 2] - T_w0[:2, 2]))
            sane = (abs(d["rotation_deg"]) <= cfg.max_rotation_deg
                    and abs(d["scale_x"] - 1) <= cfg.max_scale_dev and abs(d["scale_y"] - 1) <= cfg.max_scale_dev
                    and abs(d["shear"]) <= cfg.max_shear and dT < 0.25 * min(mw.img.shape))
            improved = r["metric_final"] < r["metric_init"] - 1e-4
            refine_info = {"kind": kind, "mattes_mi_init": r["metric_init"], "mattes_mi_final": r["metric_final"],
                           "accepted": bool(sane and improved), "decomposition": d, "stop": r["stop"]}
            if sane and improved:
                T_w, method = r["T"], f"translation (masked NCC) + {kind} (Mattes MI)"
            else:
                warnings.append(f"MI refinement rejected (improved={improved}, physical={sane}); kept translation")
        except Exception as e:  # pragma: no cover - SimpleITK failures are reported, not fatal
            warnings.append(f"MI refinement failed: {e}")

    def warped(img, T):
        return warp_to_reference(np.where(mw.mask, img, np.nan), T, rw.img.shape)

    # The intensity proxy's polarity only comes from the search when "intensity" won;
    # otherwise pick the sign that correlates positively after registration, so the
    # reported intensity NCC is not negative just because contrast is inverted.
    intensity_polarity = best["peak"].polarity if best["kind"] == "intensity" else 1
    if best["kind"] != "intensity":
        n0 = ncc(a_int, warp_to_reference(np.where(mw.mask, b_int, np.nan), T_w, rw.img.shape), rw.mask)
        if np.isfinite(n0) and n0 < 0:
            b_int = -b_int
            intensity_polarity = -1

    def scores(T):
        wi, wg = warped(b_int, T), warped(b_gr, T)
        msk = rw.mask
        ov = np.isfinite(wi) & msk
        return {"ncc_intensity": ncc(a_int, wi, msk), "ncc_gradient": ncc(a_gr, wg, msk),
                "ncc_best_kind": ncc(a_best, warped(b_best, T), msk), "best_kind": best["kind"],
                "intensity_polarity": intensity_polarity,
                "nmi_intensity": normalized_mi(a_int, wi, mask=msk),
                "overlap_fraction_of_moving": float(ov.sum() / max(mw.mask.sum(), 1))}

    before, after = scores(T_meta_w), scores(T_w)
    n_t = 4 if min(rw.img.shape) >= 200 else 3 if min(rw.img.shape) >= 90 else 2
    tiles = tile_residuals(a_int, warped(b_int, T_w), n_tiles=n_t)
    drift = drift_summary(tiles, pw)
    drift["tiles"] = tiles
    status = "registered"
    low_ncc = max(after["ncc_intensity"], after["ncc_gradient"], after["ncc_best_kind"]) < 0.2
    unsupported = ((low_ncc and (best["peak"].psr < cfg.weak_psr or consensus < 0.6))
                   or (best["peak"].psr < cfg.fallback_psr and consensus < 0.6))
    if unsupported:
        T_w, method, status = T_meta_w, "stage coordinates only (data do not support a fit)", "nominal"
        after = before
        tiles = tile_residuals(a_int, warped(b_int, T_w), n_tiles=n_t)
        drift = drift_summary(tiles, pw)
        drift["tiles"] = tiles
        warnings.append("registration not supported by the data; fell back to stage coordinates")
    if max(after["ncc_intensity"], after["ncc_gradient"], after["ncc_best_kind"]) < 0.2:
        warnings.append("low cross-modal correlation after registration: treat as nominal/uncertain")
    if best["peak"].psr < 5:
        warnings.append(f"weak search peak (PSR={best['peak'].psr:.1f})")
    if consensus < 0.6:
        warnings.append(f"top candidates disagree (consensus={consensus:.2f})")

    T_final = np.linalg.inv(S_ref) @ T_w @ S_mov
    shift_vs_meta_um = (T_final[:2, 2] - T_meta[:2, 2]) * np.array([abs(pr[1]), abs(pr[0])])
    return PairResult(
        sample=fld.sample, field=fld.name, group=g.name, moving_keys=list(g.keys), reference_key=ref.key,
        T_metadata=T_meta.tolist(), T_final=T_final.tolist(), method=method,
        status=status,
        proxies={"working_pitch_um": pw, "coarse_factor": f, "best": {"ref": best["ref"], "mov": best["mov"], "kind": best["kind"],
                                                  "scale_um": best["scale_um"],
                                                  "polarity": best["peak"].polarity, "ncc": best["peak"].ncc,
                                                  "psr": best["peak"].psr},
                 "consensus_top5": consensus,
                 "candidates": [{"ref": c["ref"], "mov": c["mov"], "kind": c["kind"], "scale_um": c["scale_um"],
                                 "psr": c["peak"].psr,
                                 "ncc": c["peak"].ncc, "polarity": c["peak"].polarity,
                                 "offset_rc_px": list(c["peak"].offset_rc)} for c in cands[:10]],
                 "search_radius_um": cfg.radius(g.name), "min_overlap": min_ov, "kinds": list(cfg.kinds),
                 "refinement": refine_info},
        metrics={"before_metadata": before, "after": after,
                 "correction_vs_metadata_um_xy": shift_vs_meta_um.tolist(),
                 "final_decomposition_ref_px": decompose(T_final)},
        drift=drift, warnings=warnings)


def check_shared_frame(fld: Field) -> list[dict]:
    """Verify that channels sharing the reference frame are pixel-aligned.

    Returns the phase-correlation shift (px) of each REF-group channel
    against the reference, using gradient proxies.
    """
    from skimage.registration import phase_cross_correlation
    ref = fld[fld.reference]
    pitch = abs(ref.pixel_size_um[1])
    g = next(x for x in frame_groups(fld) if x.name == "REF")
    a = P.make_proxy(P.base_image(ref), "gradient", pitch, 3 * pitch)
    out = []
    for k in g.keys:
        if k == ref.key:
            continue
        b = P.make_proxy(P.base_image(fld[k]), "gradient", pitch, 3 * pitch)
        s, _, _ = phase_cross_correlation(a, b, upsample_factor=10, normalization=None)
        out.append({"key": k, "shift_rc_px": [float(s[0]), float(s[1])], "ncc_gradient": ncc(a, b)})
    return out


def _is_weak(r: PairResult, cfg: RegConfig) -> bool:
    return r.status != "registered" or r.proxies["best"]["psr"] < cfg.weak_psr or r.proxies["consensus_top5"] < 0.6


def register_field(fld: Field, cfg: RegConfig | None = None,
                   init_T: dict[str, np.ndarray] | None = None) -> tuple[list[PairResult], list[dict]]:
    """Register all moving groups of a field; also check the shared frame.

    ``init_T`` maps a group name to an initial transform (e.g. from a manual
    landmark, :func:`landmark_transform`) replacing the stage coordinates.

    Groups whose direct result is weak are retried with the channels of
    strongly registered groups (warped onto the reference grid) as extra
    reference proxies; the better of the two results (by PSR) is kept.
    """
    cfg = cfg or RegConfig()
    groups = [g for g in frame_groups(fld) if g.name != "REF"]
    init_T = init_T or {}
    results = {g.name: register_group(fld, g, cfg, init_T=init_T.get(g.name)) for g in groups}
    strong = [results[g.name] for g in groups if not _is_weak(results[g.name], cfg)]
    ref = fld[fld.reference]
    for g in groups:
        r0 = results[g.name]
        if not _is_weak(r0, cfg) or not strong:
            continue
        extra = []
        for s in strong:
            if s.group == g.name:
                continue
            for k in s.moving_keys[: cfg.max_candidates]:
                c = fld[k]
                extra.append((f"{k} [via {s.group}]", warp_to_reference(P.base_image(c), s.T, ref.shape)))
        if not extra:
            continue
        r1 = register_group(fld, g, cfg, extra_refs=extra, init_T=init_T.get(g.name))
        # accept only if the chained result is strong on its own (more candidates
        # inflate the best PSR by chance, so "better than direct" is not enough)
        if not _is_weak(r1, cfg) and r1.proxies["best"]["psr"] > r0.proxies["best"]["psr"]:
            r1.warnings.append(f"chained: solved via already-registered group(s) (direct PSR was "
                               f"{r0.proxies['best']['psr']:.1f})")
            r1.method += " [chained reference]"
            results[g.name] = r1
        else:
            r0.warnings.append("chained references tried; did not improve")
    return [results[g.name] for g in groups], check_shared_frame(fld)
