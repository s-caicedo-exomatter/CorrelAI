"""Composition phases and EDS recommendations from the SE image alone (fields without BSD).

The BSD path (:mod:`.bsd_contrast`, :mod:`.phases`) needs the BSD quadrants. A field with only SE,
AFM and EDS (the Nb3Sn wire) gets no phase map and no EDS plan from it. This module finds phases
in the SE image only and feeds them to the same recommendation code (:func:`.features.phase_features`
and :func:`.features.object_features`), so the plan follows the same rules: one EDS map across each
phase boundary, one point spectrum per phase, objects grouped within 5 µm into ≤ 20 µm maps.

SE contrast is mostly relief and edges, with weak atomic-number contrast. Phases can still differ
in SE through brightness (material contrast, polishing relief) and through texture (grain,
granular matrix). Four methods, all with only the SE image as input:

* ``contrast``: smoothed SE brightness with the BSD phase logic (:func:`.phases.choose_n_phases`:
  Gaussian mixture on phase interiors, BIC with an effective sample size, separation / dip /
  area / coherence tests), i.e. the BSD method run on SE;
* ``texture``: Gaussian mixture on per-pixel SE brightness and local standard deviation at two
  scales, with the number of phases from the same BIC with an effective sample size and
  separation / area / coherence tests (a boundary band can become an extra phase);
* ``watershed``: the survey's watershed segmentation (:func:`corrai.features.objects.detect_objects`,
  as in ``scripts/run_features.py``): objects vs background as two phases, and the objects
  themselves as EDS targets;
* ``superpixel``: SLIC superpixels (≈ 2 µm) of the smoothed SE, clustered on their mean brightness
  and internal standard deviation (Gaussian mixture, BIC on the number of superpixels). The
  number of phases depends on the superpixel size and compactness (1–4 on the wire for 1–3 µm).

``contrast`` and ``texture`` can also split **recursively** (:func:`split_recursively`, method names
``contrast+split`` / ``texture+split``): the method runs again inside each phase it found, and a
phase is replaced by its sub-phases when they pass the same tests. A very bright, broad phase (a
charging mount) otherwise dominates the fit and hides the weaker contrast between the other phases.

For the EDS plan, phase islands smaller than a quarter of the boundary-map box are merged into
their surroundings first (:func:`clean_small_regions`), so a speck cannot attract a boundary map.

Phase indices are ordered by mean SE brightness (0 = darkest). AFM and EDS are not used here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi

from ..features.schema import Feature, Grid
from .features import object_features, phase_features
from .phases import _open_fraction, phase_map_by_contrast

SE_ONLY_METHODS = ("contrast", "texture", "watershed", "superpixel", "contrast+split", "texture+split")


@dataclass
class SEPhases:
    """Phase map found in the SE image (all arrays on the working grid)."""

    method: str
    labels: np.ndarray                 # int8, 0 = darkest … n−1 brightest, −1 unassigned
    brightness: np.ndarray             # smoothed SE / median (for the phase properties)
    n_phases: int
    separation_D: float                # smallest separation between neighbouring phases (Ashman's D)
    info: dict = field(default_factory=dict)
    objects: np.ndarray | None = None  # int object labels (watershed only), 0 = background
    object_features: list = field(default_factory=list)


def phase_smooth_um(pitch_um: float) -> float:
    """Phase smoothing scale: 0.6 µm as in the BSD path, at least 2 pixels on coarse grids."""
    return max(0.6, 2 * pitch_um)


def _normalised(se: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = valid & np.isfinite(se)
    return np.where(valid, se / np.median(se[valid]), 1.0).astype(np.float64), valid


def _order_by_brightness(lab: np.ndarray, E: np.ndarray, k: int) -> np.ndarray:
    means = [np.mean(E[lab == j]) if (lab == j).any() else np.inf for j in range(k)]
    remap = np.full(k + 1, -1, np.int8)
    remap[:k] = np.argsort(np.argsort(means))
    return remap[np.where(lab < 0, k, lab)]


def _ashman_D(x0: np.ndarray, x1: np.ndarray) -> float:
    if x0.size < 2 or x1.size < 2:
        return 0.0
    return float(np.sqrt(2) * abs(x1.mean() - x0.mean()) / np.hypot(x0.std(), x1.std()))


def _min_neighbour_D(lab: np.ndarray, E: np.ndarray, k: int) -> float:
    """Smallest D between phases adjacent in brightness (on the smoothed brightness)."""
    if k < 2:
        return 0.0
    return min(_ashman_D(E[lab == j], E[lab == j + 1]) for j in range(k - 1))


# ------------------------------------------------------------------ methods

def se_contrast_phases(se: np.ndarray, valid: np.ndarray, pitch_um: float, k_max: int = 5,
                       seed: int = 0) -> SEPhases:
    """The BSD phase method (:func:`.phases.phase_map_by_contrast` with ``n_phases="auto"``) on SE."""
    E, valid = _normalised(se, valid)
    s_um = phase_smooth_um(pitch_um)
    pm = phase_map_by_contrast(E, valid, pitch_um, smooth_um=s_um, n_phases="auto", k_max=k_max, seed=seed)
    choice = pm.info["n_phases_choice"]
    k = choice.n_phases
    D = choice.table[k - 1]["min_D"] if k >= 2 else 0.0
    return SEPhases("contrast", pm.labels, np.nan_to_num(pm.smoothed, nan=1.0), k, float(D),
                    {"smooth_um": s_um, "n_bic": choice.n_bic, "choice": choice.summary()})


def _texture_features(E: np.ndarray, valid: np.ndarray, sigma_px: float) -> tuple[np.ndarray, list[str]]:
    feats, names = [], []
    for f in (1, 2):
        s = f * sigma_px
        m1 = ndi.gaussian_filter(E, s)
        m2 = ndi.gaussian_filter(E * E, s)
        feats += [m1, np.sqrt(np.maximum(m2 - m1 * m1, 0))]
        names += [f"E@{f}s", f"stdE@{f}s"]
    F = np.stack(feats, -1)
    med = np.median(F[valid], 0)
    iqr = np.subtract(*np.percentile(F[valid], [75, 25], 0))
    return (F - med) / np.where(iqr > 0, iqr, 1), names


def _gmm_choose(X: np.ndarray, n_eff: float, k_max: int, seed: int, accept) -> tuple[object, int, int, list[dict]]:
    """Gaussian mixtures k = 1 … k_max; BIC with the effective sample size picks the candidate,
    then walk down to the largest k that ``accept(gm, k)`` passes (returns (ok, diagnostics))."""
    from sklearn.mixture import GaussianMixture
    models, table = {}, []
    for k in range(1, k_max + 1):
        gm = GaussianMixture(k, covariance_type="full", n_init=2, random_state=seed).fit(X)
        n_par = k * (X.shape[1] + X.shape[1] * (X.shape[1] + 1) / 2) + k - 1
        bic = -2 * n_eff * gm.score(X) + n_par * np.log(n_eff)
        ok, diag = accept(gm, k) if k > 1 else (True, {})
        models[k] = gm
        table.append({"k": k, "bic": float(bic), "passes": bool(ok), **diag})
    n_bic = int(min(table, key=lambda r: r["bic"])["k"])
    n_ok = next(r["k"] for r in reversed(table[:n_bic]) if r["passes"])
    return models[n_ok], n_ok, n_bic, table


def _projected_D(gm, i: int, j: int) -> float:
    """Ashman's D of two mixture components along the line joining their means."""
    d = gm.means_[j] - gm.means_[i]
    nd = np.linalg.norm(d)
    if nd == 0:
        return 0.0
    u = d / nd
    si = float(np.sqrt(u @ gm.covariances_[i] @ u))
    sj = float(np.sqrt(u @ gm.covariances_[j] @ u))
    return float(np.sqrt(2) * nd / np.hypot(si, sj))


def _min_nearest_D(gm) -> float:
    k = gm.n_components
    return min(min(_projected_D(gm, i, j) for j in range(k) if j != i) for i in range(k))


def se_texture_phases(se: np.ndarray, valid: np.ndarray, pitch_um: float, k_max: int = 5, min_D: float = 2.0,
                      min_area_frac: float = 0.005, min_coherence: float = 0.5, n_fit: int = 60000,
                      seed: int = 0) -> SEPhases:
    """Gaussian mixture on SE brightness + local std at the phase scale and twice it. Known weakness:
    the band of intermediate values along a boundary can come out as an extra phase."""
    E, valid = _normalised(se, valid)
    s_um = phase_smooth_um(pitch_um)
    sigma_px = s_um / pitch_um
    F, names = _texture_features(E, valid, sigma_px)
    # all pixels are used for the fit: fitting on low-gradient interiors only (as choose_n_phases)
    # was tried and gave more, not fewer, spurious phases on the wire (3 on wire10, 7 on wire11)
    idx = np.flatnonzero(valid.ravel())
    rng = np.random.default_rng(seed)
    X = F.reshape(-1, F.shape[-1])[rng.choice(idx, min(n_fit, idx.size), replace=False)]
    n_eff = max(valid.sum() / (4 * np.pi * sigma_px ** 2), 2.0)
    Xall = F[valid]

    def accept(gm, k):
        lab = np.full(valid.shape, -1)
        lab[valid] = gm.predict(Xall)
        fr, co = [], []
        for j in range(k):
            m = lab == j
            fr.append(float(m.sum() / valid.sum()))
            co.append(float(_open_fraction(m, sigma_px).sum() / max(m.sum(), 1)))
        D = _min_nearest_D(gm)
        failing = [n for n, bad in (("separation", D < min_D), ("area", min(fr) < min_area_frac),
                                    ("coherence", min(co) < min_coherence)) if bad]
        return not failing, {"min_D": D, "min_area_frac": min(fr), "min_coherence": min(co), "failing": failing}

    gm, k, n_bic, table = _gmm_choose(X, n_eff, k_max, seed, accept)
    lab = np.full(valid.shape, -1, np.int16)
    lab[valid] = gm.predict(Xall)
    Es = ndi.gaussian_filter(E, sigma_px)
    lab = _order_by_brightness(lab, Es, k)
    D = next(r.get("min_D", 0.0) for r in table if r["k"] == k) if k > 1 else 0.0
    return SEPhases("texture", lab, Es, k, float(D), {"smooth_um": s_um, "features": names, "n_bic": n_bic,
                                                      "table": table})


def se_watershed_phases(se: np.ndarray, valid: np.ndarray, grid: Grid, feature_um: float = 1.0,
                        background_um: float = 8.0, min_area_um2: float = 0.5) -> SEPhases:
    """The survey's watershed objects (``detect_objects``, same defaults as ``run_features.py``):
    objects = phase 1, background = phase 0. Feature size at least 3 pixels on coarse grids."""
    from ..features.objects import detect_objects
    pitch = float(np.sqrt(abs(grid.pitch_um[0] * grid.pitch_um[1])))
    E, valid = _normalised(se, valid)
    feature_um = max(feature_um, 3 * pitch)
    background_um = max(background_um, 8 * feature_um)
    feats, labels, stats = detect_objects(np.where(valid, se, np.nan), grid, feature_um=feature_um,
                                          background_um=background_um, min_area_um2=min_area_um2)
    fg = labels > 0
    lab = np.where(valid, fg.astype(np.int8), -1).astype(np.int8)
    Es = ndi.gaussian_filter(E, phase_smooth_um(pitch) / pitch)
    D = _ashman_D(Es[valid & ~fg], Es[valid & fg])
    if Es[valid & fg].mean() < Es[valid & ~fg].mean():      # keep 0 = darker
        lab = np.where(lab >= 0, 1 - lab, -1).astype(np.int8)
    return SEPhases("watershed", lab, Es, 2 if fg.any() and (~fg & valid).any() else 1, D,
                    {"feature_um": feature_um, "background_um": background_um, **stats},
                    objects=labels, object_features=feats)


def se_superpixel_phases(se: np.ndarray, valid: np.ndarray, pitch_um: float, region_um: float | None = None,
                         k_max: int = 5, min_D: float = 2.0, min_area_frac: float = 0.005,
                         compactness: float = 0.1, max_superpixels: int = 20000, seed: int = 0) -> SEPhases:
    """SLIC superpixels (≈ ``region_um`` across) clustered on mean brightness and internal std."""
    from skimage.segmentation import slic
    E, valid = _normalised(se, valid)
    s_um = phase_smooth_um(pitch_um)
    region_um = region_um or max(2.0, 4 * pitch_um)
    region_um = max(region_um, float(np.sqrt(valid.sum() * pitch_um ** 2 / max_superpixels)))
    lo, hi = np.percentile(E[valid], [1, 99])
    Es_fine = ndi.gaussian_filter(E, 0.25 * region_um / pitch_um)
    img = np.clip((Es_fine - lo) / (hi - lo), 0, 1)
    n_seg = int(valid.sum() * pitch_um ** 2 / region_um ** 2)
    sp = slic(img, n_segments=max(n_seg, 10), compactness=compactness, channel_axis=None, mask=valid,
              start_label=1)
    ids = np.arange(1, sp.max() + 1)
    cnt = ndi.sum(np.ones_like(E), sp, ids)
    m1 = ndi.sum(E, sp, ids) / np.maximum(cnt, 1)
    m2 = ndi.sum(E * E, sp, ids) / np.maximum(cnt, 1)
    keep = cnt > 0
    Xs = np.stack([m1, np.sqrt(np.maximum(m2 - m1 * m1, 0))], 1)
    med = np.median(Xs[keep], 0)
    iqr = np.subtract(*np.percentile(Xs[keep], [75, 25], 0))
    Xs = (Xs - med) / np.where(iqr > 0, iqr, 1)

    def accept(gm, k):
        lab = gm.predict(Xs[keep])
        fr = [float(cnt[keep][lab == j].sum() / cnt[keep].sum()) for j in range(k)]
        D = _min_nearest_D(gm)
        failing = [n for n, bad in (("separation", D < min_D), ("area", min(fr) < min_area_frac)) if bad]
        return not failing, {"min_D": D, "min_area_frac": min(fr), "failing": failing}

    gm, k, n_bic, table = _gmm_choose(Xs[keep], float(keep.sum()), k_max, seed, accept)
    sp_lab = np.full(sp.max() + 1, -1, np.int16)
    sp_lab[ids[keep]] = gm.predict(Xs[keep])
    lab = np.where(valid & (sp > 0), sp_lab[sp], -1)
    Es = ndi.gaussian_filter(E, s_um / pitch_um)
    lab = _order_by_brightness(lab, Es, k)
    D = next(r.get("min_D", 0.0) for r in table if r["k"] == k) if k > 1 else 0.0
    return SEPhases("superpixel", lab, Es, k, float(D), {"region_um": region_um, "n_superpixels": int(keep.sum()),
                                                         "n_bic": n_bic, "table": table})


def split_recursively(method: str, se: np.ndarray, valid: np.ndarray, grid: Grid, max_depth: int = 2,
                      min_region_frac: float = 0.05, **kw) -> SEPhases:
    """Run ``method`` ("contrast" or "texture"), then again inside each phase covering ≥ ``min_region_frac``
    of the field; a phase whose pixels split into ≥ 2 accepted sub-phases is replaced by them."""
    if method not in ("contrast", "texture"):
        raise ValueError("recursive splitting is defined for 'contrast' and 'texture'")
    top = se_phases(method, se, valid, grid, **kw)
    if max_depth <= 1 or top.n_phases < 1:
        return top
    lab = top.labels.astype(np.int16)
    n = top.n_phases
    Ds = [top.separation_D] if top.n_phases >= 2 else []
    tree = []
    for j in range(top.n_phases):
        region = top.labels == j
        if region.sum() < min_region_frac * valid.sum():
            continue
        sub = split_recursively(method, se, region, grid, max_depth - 1, min_region_frac, **kw)
        tree.append({"phase": j, "sub_phases": sub.n_phases, "D": sub.separation_D})
        if sub.n_phases < 2:
            continue
        Ds.append(sub.separation_D)
        for sj in range(1, sub.n_phases):
            lab[region & (sub.labels == sj)] = n
            n += 1
        lab[region & (sub.labels < 0)] = -1
    E, ok = _normalised(se, valid)
    Es = ndi.gaussian_filter(E, phase_smooth_um(float(np.sqrt(abs(grid.pitch_um[0] * grid.pitch_um[1])))) /
                             float(np.sqrt(abs(grid.pitch_um[0] * grid.pitch_um[1]))))
    lab = _order_by_brightness(np.where(ok, lab, -1), Es, n)
    return SEPhases(f"{method}+split", lab, Es, n, float(min(Ds)) if Ds else 0.0,
                    {"top": top.info, "tree": tree, "max_depth": max_depth})


def clean_small_regions(labels: np.ndarray, min_px: int) -> np.ndarray:
    """Merge connected phase regions smaller than ``min_px`` into the nearest larger region."""
    out = labels.copy()
    small = np.zeros(labels.shape, bool)
    for ph in np.unique(labels[labels >= 0]):
        lab, n = ndi.label(labels == ph)
        if n == 0:
            continue
        sizes = ndi.sum(np.ones_like(lab), lab, np.arange(1, n + 1))
        small |= np.isin(lab, np.flatnonzero(sizes < min_px) + 1)
    keep = (labels >= 0) & ~small
    if small.any() and keep.any():
        idx = ndi.distance_transform_edt(~keep, return_distances=False, return_indices=True)
        out[small] = labels[idx[0][small], idx[1][small]]
    return out


def se_phases(method: str, se: np.ndarray, valid: np.ndarray, grid: Grid, **kw) -> SEPhases:
    """Run one of :data:`SE_ONLY_METHODS` on the SE image (on ``grid``)."""
    pitch = float(np.sqrt(abs(grid.pitch_um[0] * grid.pitch_um[1])))
    if method.endswith("+split"):
        return split_recursively(method[:-len("+split")], se, valid, grid, **kw)
    if method == "contrast":
        return se_contrast_phases(se, valid, pitch, **kw)
    if method == "texture":
        return se_texture_phases(se, valid, pitch, **kw)
    if method == "watershed":
        return se_watershed_phases(se, valid, grid, **kw)
    if method == "superpixel":
        return se_superpixel_phases(se, valid, pitch, **kw)
    raise ValueError(f"method must be one of {SE_ONLY_METHODS}, not {method!r}")


# ------------------------------------------------------------------ recommendations

def _relabel(feats: list[Feature], method: str) -> list[Feature]:
    """The shared recommendation code words its texts for BSD; say SE instead."""
    def fix(s):
        return s.replace("BSD phase", "SE phase").replace("BSD contrast", "SE contrast") if isinstance(s, str) else s
    for f in feats:
        f.source = f"composition:se-{method}"
        for r in f.recommendations:
            r["why"] = fix(r["why"])
        f.properties = {k.replace("bsd", "se"): fix(v) for k, v in f.properties.items()}
        f.evidence = {k.replace("bsd_composition", "se_contrast").replace("bsd_phase", "se_phase"): v
                      for k, v in f.evidence.items() if k != "bsd_shading"}
    return feats


def _object_table(objects: np.ndarray, E: np.ndarray, valid: np.ndarray, ring_px: int = 6) -> SimpleNamespace:
    """Watershed objects in the layout :func:`.features.object_features` reads."""
    from ..features.topography import contrast_zscore
    med = float(np.median(E[valid]))
    rows = []
    for lab in range(1, int(objects.max()) + 1):
        region = objects == lab
        if not region.any():
            continue
        rows.append({"label": lab, "class": "compositional", "S_rel": float(E[region].mean() / med - 1),
                     "S_contrast": float(contrast_zscore(E, region, ring_px)), "d_peak": 0.0, "dipole": 0.0,
                     "relief_detected": False})
    return SimpleNamespace(labels=objects, table=rows)


def _points_on_raw_phases(feats: list[Feature], labels: np.ndarray, grid: Grid) -> None:
    """Move each phase's point spectrum to the pixel of that phase farthest from every other phase
    (and from unassigned pixels) in the uncleaned map, so it never sits on a merged island."""
    dmin = min(abs(grid.pitch_um[0]), abs(grid.pitch_um[1]))
    for f in feats:
        for r in f.recommendations:
            if r["action"] != "EDS point spectrum":
                continue
            ph = f.properties["phase_index"]
            dist = ndi.distance_transform_edt(np.pad(labels == ph, 1))[1:-1, 1:-1]
            ir, ic = np.unravel_index(int(np.argmax(dist)), dist.shape)
            r["position_um"] = list(grid.to_world(float(ir), float(ic)))
            r["why"] = (f"composition of SE phase {ph + 1} of {f.properties['n_phases']}: the point of this phase "
                        f"farthest from any other ({dist[ir, ic] * dmin:.1f} µm from the edge)")


def se_eds_plan(ph: SEPhases, grid: Grid, *, prefix: str, eds_resolution_um: float = 0.9,
                cluster_um: float = 5.0, cluster_min: int = 3, max_map_um: float = 20.0,
                map_box_um: float = 10.0, objects: bool = True, clean: bool = True, eds_maps: dict | None = None,
                eds_area: np.ndarray | None = None) -> dict[str, list[Feature]]:
    """EDS recommendations from an SE phase map with the composition rules.

    Returns ``{"phases": [...], "objects": [...]}``: phase regions (one EDS map across each boundary
    between touching phases, one point spectrum per phase) and, for the watershed method, its
    objects grouped into maps (5 µm grouping, ≤ 20 µm maps). With ``clean``, phase islands smaller than a
    quarter of the map box are merged into their surroundings before the boundary maps are placed (the
    phase map itself is unchanged); each phase's point spectrum then goes to the pixel of that phase
    farthest from any other phase in the uncleaned map. ``eds_maps`` / ``eds_area``: evidence only.
    """
    out = {"phases": [], "objects": []}
    if ph.n_phases >= 2:
        side_px = map_box_um / min(abs(grid.pitch_um[0]), abs(grid.pitch_um[1]))
        labels = clean_small_regions(ph.labels, int(0.25 * side_px ** 2)) if clean else ph.labels
        out["phases"] = _relabel(phase_features(labels, ph.brightness, grid, prefix=f"{prefix}-{ph.method}",
                                                n_phases=ph.n_phases, separation_D=ph.separation_D,
                                                map_box_um=map_box_um, eds_maps=eds_maps, eds_area=eds_area), ph.method)
        if clean:
            _points_on_raw_phases(out["phases"], ph.labels, grid)
    if objects and ph.objects is not None and ph.objects.max() > 0:
        valid = ph.labels >= 0
        ob = _object_table(ph.objects, ph.brightness, valid)
        out["objects"] = _relabel(object_features(ob, grid, prefix=f"{prefix}-{ph.method}", eds_resolution_um=eds_resolution_um,
                                                  cluster_um=cluster_um, cluster_min=cluster_min, max_map_um=max_map_um,
                                                  s_thresh=1.0, eds_maps=eds_maps), ph.method)
    return out


def plot_se_only(img: np.ndarray, ph: SEPhases, feats: list[Feature], grid: Grid, title: str, out) -> None:
    """SE image, SE phase map with boundaries, and the EDS plan (maps = boxes, points = +) on the SE."""
    import matplotlib.pyplot as plt
    ext = [grid.origin_um[0] - grid.pitch_um[1] / 2, grid.origin_um[0] + (grid.shape[1] - 0.5) * grid.pitch_um[1],
           grid.origin_um[1] + (grid.shape[0] - 0.5) * grid.pitch_um[0], grid.origin_um[1] - grid.pitch_um[0] / 2]
    lo, hi = np.nanpercentile(img, [1, 99])
    fig, ax = plt.subplots(1, 3, figsize=(20, 7))
    for a in (ax[0], ax[2]):
        a.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=ext)
    ax[0].set_title("SE (the only input)", fontsize=10)
    ax[1].imshow(np.ma.masked_less(ph.labels, 0), cmap="Set2", vmin=0, vmax=7, extent=ext, interpolation="nearest")
    ax[1].set_title(f"{ph.method}: {ph.n_phases} SE phases (0 = darkest), D = {ph.separation_D:.1f}", fontsize=10)
    n_map = n_pt = 0
    for f in feats:
        for r in f.recommendations:
            if r["action"] == "EDS map":
                n_map += 1
                x0, y0, w, h = r["scan_box_um"]
                for a in (ax[1], ax[2]):
                    a.add_patch(plt.Rectangle((x0, y0), w, h, fill=False, ec="yellow" if a is ax[2] else "k", lw=2, ls="--"))
                ax[2].text(x0, y0, f"map {w:.0f} µm", color="yellow", fontsize=7, va="bottom")
            elif r["action"] == "EDS point spectrum":
                n_pt += 1
                x, y = r["position_um"]
                for a in (ax[1], ax[2]):
                    a.plot(x, y, "+", color="cyan" if a is ax[2] else "k", ms=14, mew=2.5)
                if f.kind == "phase":
                    ax[2].text(x, y, f" phase {f.properties['phase_index'] + 1}", color="cyan", fontsize=7)
    ax[2].set_title(f"EDS plan: {n_map} maps (dashed), {n_pt} point spectra (+)", fontsize=10)
    for a in ax:
        a.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=70)
    plt.close(fig)
