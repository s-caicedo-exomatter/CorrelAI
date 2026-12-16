"""Composition pipeline: EDS, BSD vs EDS, BSD contrast type, relief classifier and phase maps.

Run for all samples with ``python scripts/run_composition.py`` (writes ``report/composition``).
The stages, per field:

1. **EDS** (fields with a spectral cube): cube consistency, peaks, element maps with Poisson σ.
2. **BSD vs EDS** (brass): EDS phases (Otsu on the Cu count fraction), the BSD step between the
   phases, and the pixel correlation registered vs at the stage position.
3. **Particles vs matrix** (polymer fine): EDS averaged over BSD-bright/dark particles vs matrix.
4. **Contrast** (fields with 4 BSD quadrants): sum and opposite-detector differences, gradient
   crosstalk removal, object classes (compositional / topographic / weak), AFM check per object.
5. **Relief classifier** (per sample, fields with AFM): spatial CV per field, then one model
   trained on all fields of the sample; P(flat/raised/pit) and contrast-type maps.
6. **Phases**: number of BSD brightness phases chosen automatically, with and without the relief
   mask; scored against EDS where EDS phases exist (brass).
7. **Features**: compositional objects and phase regions as ``corrai.features`` ``Feature``
   records (:mod:`corrai.composition.features`), with evidence and recommendations, so ranking,
   queries and the measurement plan work on composition and topography together.
8. **Wire**: exported EDS maps only (no cube, no BSD quadrants).
9. **SE only** (samples with no BSD image in any field, i.e. the wire): phases from the SE image alone
   (:mod:`corrai.composition.se_only`, method ``cfg.se_only_method``, default ``texture+split``)
   and the EDS plan from them, as ``Feature`` records like step 7.

Research comparisons (feature sets, transfer between fields and materials, the brass crop, mask
variants for phase maps) are in ``scripts/experiments/composition_studies.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ..loaders import Field, load_sample
from ..registration.transforms import frame_groups, load_results, warp_to_reference
from . import bsd_classifier as K
from .bsd_contrast import BSDContrast, analyse_bsd_contrast, bsd_contrast, classify_objects, object_heights
from .data import CompositionField, load_composition
from .features import grid_of, object_features, phase_features, validate_features
from .maps import element_maps_from_cube, find_peaks, sum_spectrum
from .phases import choose_n_phases, phase_map_by_contrast, relief_mask
from .se_features import se_features, stack_features
from .se_only import SE_ONLY_METHODS, se_eds_plan, se_phases

BSD_MODALITIES = ("BSD_Q", "BSD_COMP", "BSD_HEIGHT")   # any of these: the sample has BSD, no SE-only stage
EDS_ELEMENTS = {"brass": ("Cu", "Zn"), "polymer": ("C", "O", "Si", "Sn")}


@dataclass
class CompositionConfig:
    smooth_px: float = 3.0                 # smoothing of the difference maps
    relief_p: float = 0.5                  # P(raised) + P(pit) above which a pixel is relief
    relief_dilate_um: float = 0.15
    phase_smooth_um: float = 0.6           # smoothing for the phase map
    phase_scales_um: tuple = (0.2, 0.4, 0.6, 1.0)   # scales at which the phase count is reported
    k_max: int = 5
    near_relief_um: float = 1.0            # "near relief" band for phase scores
    seed: int = 0
    relief_features: str = "bsd"           # relief classifier input: "bsd", "se" or "bsd+se" (see RELIEF_FEATURE_SETS)
    eds_resolution_um: float = 0.9         # EDS spatial resolution (instrument setting) for the recommendations
    eds_cluster_um: float = 5.0            # objects closer than this share one EDS map
    eds_boundary_box_um: float = 10.0      # EDS map across a phase boundary
    eds_cluster_min: int = 3
    eds_max_map_um: float = 20.0           # maximum side of an EDS map over a group of objects
    se_only_method: str = "texture+split"  # phases of fields without BSD (see se_only.SE_ONLY_METHODS)
    se_only_pitch_um: float = 0.06         # working pitch for SE-only phases (finer SE is area-averaged)


#: input feature sets of the relief classifier (``CompositionConfig.relief_features``):
#: BSD-only (default; best on the polymer and for transfer between fields), SE-only, and BSD+SE
#: (best within the brass field: SE adds slopes and scratches that BSD misses). See
#: ``scripts/experiments/relief_feature_sets.py`` for the comparison.
RELIEF_FEATURE_SETS = ("bsd", "se", "bsd+se")

#: relief classifier input chosen from the material type the user describes (the optional
#: ``--material`` of the scripts, types as in ``corrai.features.recommend.MATERIALS``).
#: metal → BSD+SE (brass: composition purity 0.73 → 0.82, relief leakage 0.19 → 0.13);
#: polymer → BSD-only (polymer fine is best with BSD; SE adds little on soft, rounded relief);
#: nanostructure → BSD-only (not tested on our data, so the default is kept).
RELIEF_FEATURES_BY_MATERIAL = {"metal": "bsd+se", "polymer": "bsd", "nanostructure": "bsd"}


def relief_features_for(material: str | None, explicit: str | None = None) -> str:
    """Relief feature set for a sample: ``explicit`` if given, else the one for ``material``,
    else BSD-only (the default when no material is described)."""
    if explicit is not None:
        if explicit not in RELIEF_FEATURE_SETS:
            raise ValueError(f"relief_features must be one of {RELIEF_FEATURE_SETS}, not {explicit!r}")
        return explicit
    if material is None:
        return "bsd"
    if material not in RELIEF_FEATURES_BY_MATERIAL:
        raise ValueError(f"unknown material {material!r}; use one of {sorted(RELIEF_FEATURES_BY_MATERIAL)} or None")
    return RELIEF_FEATURES_BY_MATERIAL[material]


def relief_features(bc: BSDContrast, se: np.ndarray | None, pitch: float, which: str = "bsd") -> tuple[np.ndarray, list[str]]:
    """Per-pixel input features of the relief classifier for one of :data:`RELIEF_FEATURE_SETS`."""
    if which not in RELIEF_FEATURE_SETS:
        raise ValueError(f"relief_features must be one of {RELIEF_FEATURE_SETS}, not {which!r}")
    if which != "bsd" and se is None:
        raise ValueError(f"relief_features={which!r} needs the SE image of the field")
    if which == "bsd":
        return K.bsd_features(bc, pitch)
    Fs = se_features(se.astype(np.float32), bc.valid, pitch)
    return Fs if which == "se" else stack_features(K.bsd_features(bc, pitch), Fs)


# ------------------------------------------------------------------ AFM on the BSD grid

@dataclass
class AFMOnGrid:
    trace_nm: np.ndarray
    retrace_nm: np.ndarray
    area: np.ndarray                       # where AFM covers the BSD grid
    keys: tuple[str, str]
    group: str
    status: str
    ncc_gradient: float

    @property
    def mean_nm(self) -> np.ndarray:
        return 0.5 * (self.trace_nm + self.retrace_nm)


def afm_pair(fld: Field) -> tuple[str, str] | None:
    """Trace and retrace AFM height keys with the same processing; non-FIRE and processed first."""
    chans = fld.by_modality("AFM_HEIGHT")
    for fire in (False, True):
        for proc in ("processed", None, "acquired"):
            c = [x for x in chans if (x.attrs.get("source") == "fire") == fire and x.attrs.get("processing") == proc]
            tr = sorted(x.key for x in c if x.attrs.get("direction") == "trace")
            re_ = sorted(x.key for x in c if x.attrs.get("direction") == "retrace")
            if tr and re_:
                return tr[0], re_[0]
    return None


def afm_on_grid(fld: Field, reg_all: dict, shape: tuple[int, int]) -> AFMOnGrid | None:
    """Warp the AFM trace/retrace pair onto the reference grid (nm). Unprocessed channels are
    line-levelled (row medians) first, as in the height pipeline."""
    pair = afm_pair(fld)
    if pair is None:
        return None
    group = next((g.name for g in frame_groups(fld) if pair[0] in g.keys), None)
    reg = reg_all.get(group)
    if reg is None or reg.T is None:
        return None
    zz, cov = [], None
    for k in pair:
        ch = fld.channels[k]
        a = ch.data.astype(float)
        ok = np.isfinite(a)
        if ch.attrs.get("processing") != "processed":
            a = a - np.nanmedian(a, axis=1, keepdims=True)
        zz.append(np.nan_to_num(warp_to_reference(np.where(ok, a, 0), reg.T, shape)) * 1000)
        c = np.nan_to_num(warp_to_reference(ok.astype(float), reg.T, shape)) > 0.999
        cov = c if cov is None else cov & c
    return AFMOnGrid(zz[0], zz[1], cov, pair, group, reg.status, float(reg.metrics["after"]["ncc_gradient"]))


def bsd_pitch(fld: Field) -> float:
    return abs(fld.by_modality("BSD_COMP")[0].pixel_size_um[1])


# ------------------------------------------------------------------ 1. EDS

def eds_stage(cf: CompositionField, elements) -> tuple[dict, dict]:
    """Cube consistency, peaks, and element maps (net counts/s with Poisson σ)."""
    m: dict = {}
    cube_sum = sum_spectrum(cf.cube)
    if "cumulative" in cf.spectra:
        m["cube_sum_over_cumulative"] = float(cube_sum.counts.sum() / cf.spectra["cumulative"].counts.sum())
    spectra = {"cube_sum": cube_sum, **cf.spectra}
    m["peaks"] = {}
    for name, sp in spectra.items():
        if name == "cube_sum" and "cumulative" in spectra:
            continue                                   # identical to the cumulative spectrum (ratio above)
        m["peaks"][name] = [{"energy_eV": round(float(p["energy_eV"])), "significance": round(float(p["significance"]), 1),
                             "candidates": [f"{e} {ln} ({d:+.0f} eV)" for e, ln, d in p["candidates"][:3]]}
                            for p in find_peaks(sp)[:10]]
    maps = element_maps_from_cube(cf.cube, list(elements))
    lt = cf.pixel_stats.get("live_time_s")
    m["element_maps"] = {}
    for el, em in maps.items():
        raw = em.net_counts + em.background
        m["element_maps"][el] = {
            "line": em.line, "energy_eV": round(float(em.energy_eV)),
            "window_eV": [round(float(x)) for x in em.window_eV],
            "raw_counts_per_px": round(float(raw.mean()), 2),
            "net_counts_per_px": round(float(em.net_counts.mean()), 2),
            "net_cps_mean": round(float(em.per_second.mean()), 2),
            "background_fraction": round(float(em.background.sum() / max(raw.sum(), 1e-9)), 3),
            "median_snr_per_px": round(float(np.median(em.snr)), 2)}
    if lt is not None:
        m["live_time_s_per_px"] = round(float(np.median(lt)), 3)
        m["dead_time_median"] = round(float(np.median(cf.pixel_stats["dead_time"])), 3)
    return m, {"spectra": spectra, "maps": maps}


# ------------------------------------------------------------------ 2. BSD vs EDS (brass)

def bsd_vs_eds_stage(cf: CompositionField, reg_eds, maps: dict, bsd_shape: tuple[int, int],
                     bsd_valid: np.ndarray) -> tuple[dict, dict]:
    """EDS phases from the Cu count fraction, BSD step between them, and registered vs nominal
    correlation. BSD is averaged down to the EDS grid (never the other way)."""
    from skimage.filters import threshold_otsu
    cu, zn = maps["Cu"].per_second, maps["Zn"].per_second
    cu_frac = cu / (cu + zn)
    lt = cf.pixel_stats["live_time_s"]
    s_cu, s_zn = maps["Cu"].sigma / lt, maps["Zn"].sigma / lt
    s_frac = np.sqrt((zn * s_cu) ** 2 + (cu * s_zn) ** 2) / (cu + zn) ** 2
    bsd = cf.bsd_composition[0]
    eds_pitch = abs(cf.eds_maps["Cu"].pixel_size_um[1])
    box = max(int(round(eds_pitch / abs(cf.reference.pixel_size_um[1]))), 1)
    valid = np.isfinite(bsd.data)
    bsd_avg = ndi.uniform_filter(np.where(valid, bsd.data, 0), box) / np.maximum(ndi.uniform_filter(valid.astype(float), box), 1e-9)

    def on_eds(T):
        Ti = np.linalg.inv(np.asarray(T))
        return (warp_to_reference(bsd_avg, Ti, cf.cube.shape),
                warp_to_reference(valid.astype(float), Ti, cf.cube.shape) > 0.99)

    bsd_on_eds, inside = on_eds(reg_eds.T)
    cu_s = ndi.gaussian_filter(cu_frac, 1.0)
    phase = (cu_s > threshold_otsu(cu_s[inside])).astype(int)          # 1 = Cu-rich
    med = np.median(bsd_on_eds[inside])
    mad = 1.4826 * np.median(np.abs(bsd_on_eds[inside] - med))
    clean = inside & (np.abs(bsd_on_eds - med) < 4 * mad)
    rows = {}
    for k, name in ((1, "Cu-rich"), (0, "Zn-rich")):
        sel = clean & (phase == k)
        rows[name] = {"n_eds_px": int(sel.sum()), "cu_fraction": float(cu_frac[sel].mean()),
                      "cu_fraction_sd": float(cu_frac[sel].std()), "bsd_mean": float(bsd_on_eds[sel].mean()),
                      "bsd_sem": float(bsd_on_eds[sel].std() / np.sqrt(sel.sum()))}
    d_bsd = rows["Cu-rich"]["bsd_mean"] - rows["Zn-rich"]["bsd_mean"]
    s_bsd = float(np.hypot(rows["Cu-rich"]["bsd_sem"], rows["Zn-rich"]["bsd_sem"]))
    r_reg = float(np.corrcoef(bsd_on_eds[clean], cu_frac[clean])[0, 1])
    bsd_nom, ins_nom = on_eds(reg_eds.T_metadata)
    cl_nom = ins_nom & (np.abs(bsd_nom - med) < 4 * mad)
    r_nom = float(np.corrcoef(bsd_nom[cl_nom], cu_frac[cl_nom])[0, 1])
    # EDS phases on the BSD grid (for scoring BSD phase maps)
    cu_frac_bsd = warp_to_reference(ndi.gaussian_filter(cu_frac, 1.0), reg_eds.T, bsd_shape)
    eds_valid = bsd_valid & np.isfinite(cu_frac_bsd)
    cu_rich_bsd = cu_frac_bsd > threshold_otsu(cu_frac_bsd[eds_valid])
    m = {"registration": reg_eds.status, "cu_fraction_median": float(np.median(cu_frac)),
         "cu_fraction_sigma_median": float(np.median(s_frac)), "bsd_outliers_excluded": int(inside.sum() - clean.sum()),
         "phases": rows, "delta_bsd_cu_minus_zn": float(d_bsd), "delta_bsd_sigma": s_bsd,
         "delta_bsd_significance": float(abs(d_bsd) / s_bsd),
         "delta_cu_fraction": rows["Cu-rich"]["cu_fraction"] - rows["Zn-rich"]["cu_fraction"],
         "pixel_r_registered": r_reg, "pixel_r_stage_position": r_nom}
    arrays = {"cu_frac": cu_frac, "cu_frac_sigma": s_frac, "phase_eds": phase, "inside": inside, "clean": clean,
              "bsd_on_eds": bsd_on_eds, "cu_rich_bsd": cu_rich_bsd, "eds_valid_bsd": eds_valid,
              "cu_frac_bsd": np.where(eds_valid, cu_frac_bsd, np.nan).astype(np.float32)}
    return m, arrays


# ------------------------------------------------------------------ 3. particles vs matrix (polymer)

def particles_vs_matrix_stage(cf: CompositionField, reg_eds, maps: dict, z_thresh: float = 4.0) -> dict:
    """EDS raw-window rates summed over BSD-bright / BSD-dark particles vs the matrix."""
    bsd = cf.bsd_composition[0].data
    ok = np.isfinite(bsd)
    bs = ndi.gaussian_filter(np.where(ok, bsd, np.nanmedian(bsd)), 2)
    med = np.median(bs[ok])
    z = (bs - med) / (1.4826 * np.median(np.abs(bs[ok] - med)))
    masks = {"bright particles": z > z_thresh, "dark particles": z < -z_thresh}
    Ti = np.linalg.inv(reg_eds.T)
    el0 = next(iter(cf.eds_maps.values()))
    box = max(int(round(abs(el0.pixel_size_um[1]) / abs(cf.reference.pixel_size_um[1]))), 1)
    cover = {k: warp_to_reference(ndi.uniform_filter(v.astype(float), box), Ti, cf.cube.shape) for k, v in masks.items()}
    near_any = ndi.binary_dilation(masks["bright particles"] | masks["dark particles"], iterations=2 * box)
    any_cover = warp_to_reference(ndi.uniform_filter(near_any.astype(float), box), Ti, cf.cube.shape)
    inside = warp_to_reference(ok.astype(float), Ti, cf.cube.shape) > 0.99
    regions = {k: inside & (c > 0.3) for k, c in cover.items()}
    regions["matrix"] = inside & (any_cover < 0.01)
    lt = cf.pixel_stats["live_time_s"]

    def rate(em, mask):
        raw = (em.net_counts + em.background)[mask].sum()
        return raw / lt[mask].sum(), np.sqrt(raw) / lt[mask].sum()

    out = {"registration": reg_eds.status, "area_fraction_se": {k: float(v.mean()) for k, v in masks.items()},
           "eds_pixels": {k: int(v.sum()) for k, v in regions.items()}, "elements": {}}
    for el, em in maps.items():
        if regions["matrix"].sum() == 0:
            break
        b, sb = rate(em, regions["matrix"])
        row = {"matrix_cps": float(b), "matrix_sigma": float(sb)}
        for rk in ("bright particles", "dark particles"):
            if regions[rk].sum():
                a, sa = rate(em, regions[rk])
                row[rk] = {"cps": float(a), "diff_percent": float(100 * (a - b) / b),
                           "diff_sigma": float((a - b) / np.hypot(sa, sb))}
        out["elements"][f"{el} {em.line}"] = row
    return out


# ------------------------------------------------------------------ 4. contrast classes

def _afm_object_summary(rows: list[dict]) -> dict:
    out = {}
    for c in ("compositional", "topographic", "weak"):
        for sg, nm in ((1, "bright"), (-1, "dark")):
            r_ = [x for x in rows if x["class"] == c and np.sign(x["S_rel"]) == sg]
            if not r_:
                continue
            sig = [abs(x["h_mean"]) > 3 * x["h_sigma"] for x in r_]
            out[f"{c} {nm}"] = {
                "n": len(r_), "h_mean_median_nm": float(np.median([x["h_mean"] for x in r_])),
                "h_extreme_median_nm": float(np.median([x["h_extreme"] for x in r_])),
                "significant_up": int(sum(s and x["h_mean"] > 0 for s, x in zip(sig, r_))),
                "significant_down": int(sum(s and x["h_mean"] < 0 for s, x in zip(sig, r_))),
                "bsd_relief_bump_like": int(sum(x["relief"] > 0 for x in r_)),
                "bsd_relief_pit_like": int(sum(x["relief"] < 0 for x in r_))}
    both = [x for x in rows if x["relief_detected"] and abs(x["h_mean"]) > 3 * x["h_sigma"]]
    out["relief_sign_agreement"] = [int(sum((x["relief"] > 0) == (x["h_mean"] > 0) for x in both)), len(both)]
    return out


def contrast_stage(fld: Field, afm: AFMOnGrid | None, cfg: CompositionConfig) -> tuple[dict, dict]:
    """Sum/difference maps, crosstalk removal, object classes and the AFM check per object."""
    bc_raw = bsd_contrast(fld, cfg.smooth_px)
    bc, ob = analyse_bsd_contrast(fld, cfg.smooth_px)
    ob_raw = classify_objects(bc_raw)
    v = bc_raw.valid
    m: dict = {"notes": bc.notes}
    if bc_raw.composition is not None:
        ok = v & np.isfinite(bc_raw.composition)
        m["max_abs_quadrant_mean_minus_composition"] = float(np.abs(bc_raw.total_raw - bc_raw.composition)[ok].max())
    m["crosstalk_coefficients"] = None if bc.crosstalk is None else {
        k: dict(zip(("a_x", "a_y", "offset", "r2"), c)) for k, c in bc.crosstalk.items()}
    m["objects_before_crosstalk_removal"] = ob_raw.counts()
    m["objects"] = ob.counts()
    pop = {}
    for c in ("compositional", "topographic", "weak"):
        for sg, nm in ((1, "bright"), (-1, "dark")):
            rr = [r for r in ob.table if r["class"] == c and np.sign(r["S_rel"]) == sg]
            if rr:
                pop[f"{c} {nm}"] = {"n": len(rr), "S_rel_median": float(np.median([r["S_rel"] for r in rr])),
                                    "d_peak_median": float(np.median([r["d_peak"] for r in rr])),
                                    "relief_detected": int(sum(r["relief_detected"] for r in rr))}
    m["populations"] = pop
    arrays = {"bc_raw": bc_raw, "bc": bc, "objects": ob, "afm_rows": None}
    if afm is not None:
        z = afm.mean_nm
        m["afm"] = {"keys": list(afm.keys), "group": afm.group, "registration": afm.status,
                    "ncc_gradient": afm.ncc_gradient,
                    "trace_retrace_rms_nm": float(np.std((afm.trace_nm - afm.retrace_nm)[afm.area]))}
        rows_raw = object_heights(ob_raw, z, afm.area)
        rows = object_heights(ob, z, afm.area)
        m["afm"]["objects_without_crosstalk_removal"] = _afm_object_summary(rows_raw)
        m["afm"]["objects"] = _afm_object_summary(rows)
        topo = [x for x in rows if x["class"] == "topographic"]
        m["afm"]["topographic_raised_over_15nm"] = [int(sum(x["h_extreme"] > 15 for x in topo)), len(topo)]
        arrays["afm_rows"] = rows
    return m, arrays


# ------------------------------------------------------------------ 5. relief classifier (per sample)

def _auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < y.size else float("nan")


def relief_stage(fields: dict, cfg: CompositionConfig) -> dict:
    """``fields``: name → dict(bc=BSDContrast (raw), pitch, afm=AFMOnGrid|None, objects=BSDObjects,
    se=SE image on the same grid). The classifier's input features follow ``cfg.relief_features``.

    Per field with AFM: labels, spatial CV (out-of-fold P), baselines. Then one model trained on
    all labelled fields of the sample, applied to every field. Returns name → dict(metrics, ...).
    """
    out = {}
    for name, d in fields.items():
        F, names = relief_features(d["bc"], d.get("se"), d["pitch"], cfg.relief_features)
        out[name] = {"F": F, "names": names}
        if d["afm"] is None:
            continue
        rl = K.afm_relief_labels(d["afm"].trace_nm, d["afm"].retrace_nm, d["afm"].area & d["bc"].valid, d["pitch"])
        cv = K.spatial_cv(F, rl, pitch_um=d["pitch"], seed=cfg.seed)
        bc = d["bc"]
        v = bc.valid
        dmag = np.hypot(bc.d1 - np.median(bc.d1[v]), bc.d2 - np.median(bc.d2[v]))
        sd = 1.4826 * np.median(np.abs(dmag[v] - np.median(dmag[v])))
        lab = rl.labels >= 0
        yt = rl.labels[lab] > 0
        S_s = bc.smoothed(bc.total)
        baseline = {}
        for thr in (3, 5):
            yp = (dmag > thr * 2 * sd)[lab]
            baseline[f"|d| > {thr}x(2 sigma)"] = {"relief_found": float(np.mean(yp[yt])), "flat_kept": float(np.mean(~yp[~yt]))}
        m = {"features": cfg.relief_features, "labels": rl.info, "cv": K.relief_scores(cv.oof_proba, rl), "cv_confusion": cv.confusion.tolist(),
             "baseline_fixed_d": baseline,
             "roc_auc_relief_vs_flat": {
                 "|d|": _auc(yt, dmag[lab]),
                 "|S - median|": _auc(yt, np.abs(S_s - np.median(S_s[v]))[lab]),
                 "model (out-of-fold)": _auc(yt, np.nan_to_num(cv.oof_proba[..., 1:].sum(-1))[lab])}}
        # object level: model (out-of-fold) vs the d_peak rule, against AFM extreme height
        if d.get("objects") is not None:
            rows = object_heights(d["objects"], rl.relief_nm, rl.area)
            conf = {"model": {}, "d_peak rule": {}}
            for x in rows:
                t = "raised" if x["h_extreme"] > 15 else "pit" if x["h_extreme"] < -15 else "flat" if abs(x["h_extreme"]) < 8 else None
                if t is None:
                    continue
                P = np.nanmean(cv.oof_proba[ndi.binary_dilation(d["objects"].labels == x["label"], iterations=2)], 0)
                pm = ("raised", "pit")[int(P[2] > P[1])] if P[1] + P[2] > 0.35 else "flat"
                pr = "raised" if x["class"] == "topographic" else "flat"
                for k, pz in (("model", pm), ("d_peak rule", pr)):
                    conf[k][f"{t}->{pz}"] = conf[k].get(f"{t}->{pz}", 0) + 1
            m["objects"] = {k: {"correct": sum(v_ for kk, v_ in c.items() if kk.split("->")[0] == kk.split("->")[1]),
                                "total": sum(c.values()), "confusion": c} for k, c in conf.items()}
        out[name].update(rl=rl, cv=cv, metrics=m)
    labelled = [n for n in out if "rl" in out[n]]
    if not labelled:
        return out
    model = K.train([out[n]["F"] for n in labelled], [out[n]["rl"] for n in labelled], seed=cfg.seed)
    for name, d in fields.items():
        P = K.predict_proba_map(model, out[name]["F"])
        out[name]["P"] = P
        out[name]["contrast_map"] = K.contrast_map(d["bc"], P)
        n_c = np.bincount(out[name]["contrast_map"].ravel(), minlength=4)
        out[name].setdefault("metrics", {})["contrast_pixels"] = {
            "compositional": int(n_c[1]), "raised": int(n_c[2]), "pit": int(n_c[3]), "trained_on": labelled}
    return out


# ------------------------------------------------------------------ 6. phases

def _choice_table(ch) -> dict:
    keep = ("k", "bic", "min_D", "max_dip", "min_area_um2", "min_coherence", "passes", "failing", "means", "weights")
    return {"n_phases": ch.n_phases, "n_bic": ch.n_bic, "n_eff": ch.n_eff,
            "table": [{k: r[k] for k in keep} for r in ch.table]}


def phase_stage(bc: BSDContrast, pitch: float, relief_P: np.ndarray | None, cfg: CompositionConfig,
                truth: np.ndarray | None = None, afm_area: np.ndarray | None = None,
                afm_relief: np.ndarray | None = None) -> tuple[dict, dict]:
    """Automatic phase count and phase map, without and with the relief mask.

    ``truth`` (optional): reference phases on the BSD grid, 1 = darker phase (brass: Cu-rich),
    0 = brighter, −1 = ignore (e.g. near EDS boundaries). Scores are balanced accuracies, for the
    whole EDS area and, if ``afm_area``/``afm_relief`` are given, near and far from AFM relief.
    """
    v = bc.valid
    variants = {"no mask": None}
    if relief_P is not None:
        variants["relief model"] = relief_mask(np.nan_to_num(relief_P), cfg.relief_p, v, pitch, cfg.relief_dilate_um)
    areas = {}
    if truth is not None:
        lab = truth >= 0
        areas["EDS area"] = lab
        if afm_area is not None:
            a = afm_area & lab
            areas["AFM area"] = a
            if afm_relief is not None:
                near = ndi.binary_dilation(afm_relief, iterations=max(int(cfg.near_relief_um / pitch), 1)) & a
                areas["AFM area, near relief"] = near
                areas["AFM area, far from relief"] = a & ~near

    def bacc(pred, msk):
        t, q = truth[msk], pred[msk]
        return float(np.mean([np.mean(q[t == c] == c) for c in (0, 1)]))

    m, arrays = {}, {}
    for nm, mk in variants.items():
        pm = phase_map_by_contrast(bc.total, v, pitch, relief=mk, smooth_um=cfg.phase_smooth_um, n_phases="auto",
                                   k_max=cfg.k_max, seed=cfg.seed)
        ch = pm.info["n_phases_choice"]
        row = {"smooth_um": cfg.phase_smooth_um, "masked_fraction": pm.info["masked_fraction"],
               "coverage": pm.coverage, "thresholds": pm.thresholds, **_choice_table(ch)}
        row["n_phases_by_scale"] = {}
        for s in cfg.phase_scales_um:
            c2 = ch if s == cfg.phase_smooth_um else choose_n_phases(bc.total, v, pitch, relief=mk, smooth_um=s,
                                                                    k_max=cfg.k_max, seed=cfg.seed)
            row["n_phases_by_scale"][str(s)] = [c2.n_phases, c2.n_bic]
        k = ch.n_phases
        if truth is not None and k >= 2:
            pred = np.where(pm.labels == k - 1, 0, np.where(pm.labels == k - 2, 1, -1))   # brightest, next darker
            row["scores_vs_reference"] = {a: bacc(pred, msk) for a, msk in areas.items() if msk.any()}
        m[nm] = row
        arrays[nm] = pm
    return m, arrays


# ------------------------------------------------------------------ 7. wire

def wire_stage(cf: CompositionField) -> tuple[dict, dict]:
    els = [e for e in ("Nb", "Sn", "Cu", "Ta") if e in cf.eds_maps] or sorted(cf.eds_maps)
    sm = {e: ndi.gaussian_filter(cf.eds_maps[e].data.astype(float), 2) for e in els}
    C = np.corrcoef(np.stack([sm[e].ravel() for e in els]))
    m = {"elements": els, "exported_map_range": {e: [float(np.nanmin(cf.eds_maps[e].data)), float(np.nanmax(cf.eds_maps[e].data))] for e in els},
         "pixel_correlation_smoothed_2px": {a: {b: round(float(C[i, j]), 3) for j, b in enumerate(els)} for i, a in enumerate(els)}}
    return m, {"smoothed": sm}


# ------------------------------------------------------------------ 7. features

def features_stage(sample: str, fname: str, fld: Field, r: "FieldResult", rel: dict, reg_dir,
                   cfg: CompositionConfig | None = None) -> tuple[list, dict]:
    """Compositional objects and phase regions as ``Feature`` records (see :mod:`.features`).

    Detection and recommendations use only BSD-derived inputs: object table, phase map and the
    relief classifier's prediction (out-of-fold inside the AFM area, so no pixel is predicted by a
    model trained on its own AFM label). AFM and EDS are attached as evidence and summarised in
    the validation dict; they do not change any recommendation.
    """
    cfg = cfg or CompositionConfig()
    reg_path = Path(reg_dir) / f"{sample}_{fname}.json"
    reg_all = load_results(reg_path) if reg_path.exists() else {}
    grid = grid_of(fld[fld.reference], name=f"{sample}-{fname}")
    prefix = f"{sample}-{fname}"
    P = rel.get("P")
    if P is not None and "cv" in rel:
        oof = rel["cv"].oof_proba
        P = np.where(np.isfinite(oof).all(-1, keepdims=True), oof, P)
    c = r.arrays["contrast"]
    afm_area = rel["rl"].area if "rl" in rel else None
    eds_ok = "EDS" in reg_all and reg_all["EDS"].status == "registered" and "bsd_vs_eds" in r.arrays
    eds_maps = {"eds_Cu_fraction_net": r.arrays["bsd_vs_eds"]["cu_frac_bsd"]} if eds_ok else None
    eds_area = r.arrays["bsd_vs_eds"]["eds_valid_bsd"] if eds_ok else None
    feats = object_features(c["objects"], grid, prefix=prefix, p_relief=P, eds_resolution_um=cfg.eds_resolution_um,
                            cluster_um=cfg.eds_cluster_um, cluster_min=cfg.eds_cluster_min, max_map_um=cfg.eds_max_map_um,
                            afm_area=afm_area, afm_rows=c["afm_rows"], eds_maps=eds_maps)
    m = r.metrics["phases"]["no mask"]
    pm = r.arrays["phases"]["no mask"]
    k = m["n_phases"]
    feats += phase_features(pm.labels, pm.smoothed, grid, prefix=prefix, n_phases=k,
                            separation_D=m["table"][k - 1]["min_D"] if k >= 2 else 0.0,
                            map_box_um=cfg.eds_boundary_box_um, eds_maps=eds_maps, eds_area=eds_area)
    val = validate_features(feats, afm_rows=c["afm_rows"], afm_area=afm_area, object_labels=c["objects"].labels,
                            eds_maps=eds_maps, phase_labels=pm.labels if k >= 2 else None)
    return feats, val


def se_only_stage(sample: str, fname: str, fld: Field, cfg: CompositionConfig | None = None) -> tuple[dict, dict]:
    """Fields without BSD quadrants: phases from the SE image alone and the EDS plan from them.

    The SE image is area-averaged to ``cfg.se_only_pitch_um`` (if finer) and analysed with
    ``cfg.se_only_method``; recommendations follow the same rules as the BSD path (one map across
    each phase boundary, one point per phase). AFM and EDS are not used.
    """
    from ..features.objects import downsample_to
    from ..features.schema import Grid
    cfg = cfg or CompositionConfig()
    if cfg.se_only_method not in SE_ONLY_METHODS:
        raise ValueError(f"se_only_method must be one of {SE_ONLY_METHODS}, not {cfg.se_only_method!r}")
    se = fld[fld.reference]
    pw = max(cfg.se_only_pitch_um, *(abs(v) for v in se.pixel_size_um))
    img = downsample_to(se.data, se.pixel_size_um, pw)
    M = se.pixel_to_world_matrix()
    x0 = M[0, 2] - 0.5 * abs(se.pixel_size_um[1]) + 0.5 * pw
    y0 = M[1, 2] - 0.5 * abs(se.pixel_size_um[0]) + 0.5 * pw
    grid = Grid(img.shape, (pw, pw), (x0, y0), f"{sample}-{fname}-se", "registered")
    valid = np.isfinite(img)
    ph = se_phases(cfg.se_only_method, img, valid, grid)
    plan = se_eds_plan(ph, grid, prefix=f"{sample}-{fname}", eds_resolution_um=cfg.eds_resolution_um,
                       cluster_um=cfg.eds_cluster_um, cluster_min=cfg.eds_cluster_min, max_map_um=cfg.eds_max_map_um,
                       map_box_um=cfg.eds_boundary_box_um)
    feats = sorted(plan["phases"] + plan["objects"], key=lambda f: -f.score)
    lab = ph.labels
    m = {"method": ph.method, "se_channel": se.key, "working_pitch_um": pw, "n_phases": ph.n_phases,
         "separation_D": ph.separation_D,
         "phase_fractions": (np.bincount(lab[lab >= 0], minlength=max(ph.n_phases, 1)) / max((lab >= 0).sum(), 1)).tolist(),
         "mean_se_by_phase": [float(np.mean(ph.brightness[lab == j])) for j in range(ph.n_phases)],
         "split_tree": ph.info.get("tree")}
    return m, {"image": img, "grid": grid, "phases": ph, "features": feats}


# ------------------------------------------------------------------ orchestration

@dataclass
class FieldResult:
    sample: str
    field: str
    metrics: dict = field(default_factory=dict)
    arrays: dict = field(default_factory=dict)


def run_sample(data_root: str | Path, sample: str, reg_dir: str | Path = "report/registration",
               cfg: CompositionConfig | None = None) -> dict[str, FieldResult]:
    """All stages for one sample; returns field name → FieldResult (metrics are JSON-ready)."""
    cfg = cfg or CompositionConfig()
    smp = load_sample(data_root, sample)
    comp = load_composition(data_root, sample, sample_obj=smp)
    res: dict[str, FieldResult] = {}
    bsd_fields = {}
    # SE-only phases only for samples without any BSD image: a sample with BSD (brass, polymer)
    # keeps the BSD path, and its SE-only fields (e.g. the brass survey) are not analysed
    sample_has_bsd = any(f.by_modality(mod) for f in smp.fields.values() for mod in BSD_MODALITIES)
    for fname, fld in smp.fields.items():
        cf = comp.get(fname)
        has_q = len(fld.by_modality("BSD_Q")) >= 4
        has_eds = cf is not None and (cf.cube is not None or cf.eds_maps)
        se_only = (not sample_has_bsd and fld.reference in fld.channels
                   and fld[fld.reference].modality == "SE")
        if not (has_q or has_eds or se_only):
            continue
        r = res[fname] = FieldResult(sample, fname)
        r.arrays["composition_field"] = cf
        reg_path = Path(reg_dir) / f"{sample}_{fname}.json"
        reg_all = load_results(reg_path) if reg_path.exists() else {}
        if cf is not None and cf.cube is not None:
            r.metrics["eds"], r.arrays["eds"] = eds_stage(cf, EDS_ELEMENTS.get(sample, ()))
        elif cf is not None and cf.eds_maps:
            r.metrics["wire"], r.arrays["wire"] = wire_stage(cf)
        if not has_q:
            if se_only:
                r.metrics["se_only"], r.arrays["se_only"] = se_only_stage(sample, fname, fld, cfg)
                feats = r.arrays["features"] = r.arrays["se_only"]["features"]
                r.metrics["features"] = {"n": len(feats),
                                         "by_kind": {k: sum(f.kind == k for f in feats) for k in sorted({f.kind for f in feats})},
                                         "recommendations": {a: sum(x["action"] == a for f in feats for x in f.recommendations)
                                                             for a in ("EDS map", "EDS point spectrum")}}
            continue
        shape = fld[fld.reference].shape
        afm = afm_on_grid(fld, reg_all, shape)
        r.metrics["contrast"], r.arrays["contrast"] = contrast_stage(fld, afm, cfg)
        valid = r.arrays["contrast"]["bc_raw"].valid
        if cf is not None and cf.cube is not None and "EDS" in reg_all:
            maps = r.arrays["eds"]["maps"]
            if sample == "brass":
                r.metrics["bsd_vs_eds"], r.arrays["bsd_vs_eds"] = bsd_vs_eds_stage(cf, reg_all["EDS"], maps, shape, valid)
            else:
                r.metrics["particles_vs_matrix"] = particles_vs_matrix_stage(cf, reg_all["EDS"], maps)
        r.arrays["pitch"] = bsd_pitch(fld)
        bsd_fields[fname] = {"bc": r.arrays["contrast"]["bc_raw"], "pitch": r.arrays["pitch"], "afm": afm,
                             "objects": r.arrays["contrast"]["objects"], "se": fld[fld.reference].data}
    if bsd_fields:
        rel = relief_stage(bsd_fields, cfg)
        for fname, d in bsd_fields.items():
            r = res[fname]
            rr = rel[fname]
            r.metrics["relief"] = rr.get("metrics", {})
            r.arrays["relief"] = {k: rr[k] for k in ("P", "contrast_map", "rl", "cv") if k in rr}
            # relief score for masking: out-of-fold inside the AFM area (honest), full model elsewhere
            P = rr["P"][..., 1:].sum(-1)
            if "cv" in rr:
                oof = rr["cv"].oof_proba[..., 1:].sum(-1)
                P = np.where(np.isfinite(oof), oof, P)
            truth = afm_area = afm_relief = None
            if "bsd_vs_eds" in r.arrays:
                b = r.arrays["bsd_vs_eds"]
                truth = K.phase_labels(np.where(b["cu_rich_bsd"], 1, 0), b["eds_valid_bsd"], d["pitch"], boundary_um=1.0).labels
                if "rl" in rr:
                    afm_area, afm_relief = rr["rl"].area, rr["rl"].labels > 0
            r.metrics["phases"], r.arrays["phases"] = phase_stage(d["bc"], d["pitch"], P, cfg, truth, afm_area, afm_relief)
            if truth is not None:
                r.arrays["phases"]["truth"] = truth
            r.arrays["features"], val = features_stage(sample, fname, smp.fields[fname], r, rr, reg_dir, cfg)
            r.metrics["features"] = {"n": len(r.arrays["features"]),
                                     "by_kind": {k: sum(f.kind == k for f in r.arrays["features"])
                                                 for k in sorted({f.kind for f in r.arrays["features"]})},
                                     "recommendations": {a: sum(x["action"] == a for f in r.arrays["features"] for x in f.recommendations)
                                                         for a in ("EDS map", "EDS point spectrum")},
                                     "validation": val}
    return res
