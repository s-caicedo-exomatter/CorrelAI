"""Validate survey features (found from SE/BSD only) against slower measurements.

Survey mode detects features from the fast channels only. AFM and EDS/FIRE are
then used *after* detection, as evidence and as ground truth:

* :func:`attach_map_evidence` adds, for every feature, the contrast of any map
  on the same grid (EDS fraction, FIRE stiffness, AFM height...) inside the
  feature versus a surrounding ring, and its position within the field;
* :func:`validate_relief` compares survey relief features with AFM where AFM
  exists: **precision** = fraction of survey features (inside AFM) that AFM
  confirms with the same sign; **recall** = fraction of the AFM's own relief
  features (above the same robust threshold) that the survey also found.

Nothing here changes which features were detected: validation only annotates.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.measure import label, regionprops

from .schema import Feature, Grid
from .topography import contrast_zscore, level_percentile, relief_map


def _region(labels: np.ndarray, f: Feature, index: int) -> np.ndarray:
    r0, c0, r1, c1 = f.bbox_px
    m = np.zeros(labels.shape, bool)
    m[r0:r1, c0:c1] = labels[r0:r1, c0:c1] == index
    return m


def attach_map_evidence(features: list[Feature], labels: np.ndarray, maps: dict[str, np.ndarray],
                        z_thr: float = 2.0) -> None:
    """Add local (vs ring) and field-level contrast of each map to every feature (in place).

    ``labels`` is the detector's label map where feature ``i`` (1-based, in
    ranking order) has value ``i``.
    """
    for i, f in enumerate(features, 1):
        reg = _region(labels, f, i)
        if not reg.any():
            continue
        for name, emap in maps.items():
            cov = float(np.isfinite(emap[reg]).mean())
            if cov < 0.5:
                f.evidence[name] = {"verdict": f"not covered ({cov:.0%} of feature)"}
                continue
            zc = contrast_zscore(emap, reg)
            pl = level_percentile(emap, reg)
            f.evidence[name] = {
                "zscore_vs_ring": zc, "level_percentile_in_field": pl,
                "verdict": ("locally higher" if zc > z_thr else "locally lower" if zc < -z_thr
                            else "no local contrast")
                + (f", sits above {pl:.0%} of the field" if pl >= 0.6 else
                   f", sits below {1 - pl:.0%} of the field" if pl <= 0.4 else "")}


def validate_relief(features: list[Feature], labels: np.ndarray, z_ref: np.ndarray, grid: Grid,
                    scale_um: float = 3.0, k: float = 3.0, min_area_um2: float = 0.05,
                    min_coverage: float = 0.8, name: str = "afm") -> dict:
    """Compare survey relief features with a reference height map (AFM) on the same grid.

    Returns ``{"precision", "recall", "n_survey_in_ref", "n_ref_features", ...}``
    and adds ``evidence[name]`` + a ``validated`` property to every feature.
    """
    pitch = float(np.sqrt(abs(grid.pitch_um[0] * grid.pitch_um[1])))
    valid = np.isfinite(z_ref)
    if valid.sum() < 100:
        return {"status": "no reference data"}
    ref = relief_map(np.where(valid, z_ref, 0), valid, pitch, scale_um)
    f_ok = np.isfinite(ref)
    s_ref = float(1.4826 * np.median(np.abs(ref[f_ok] - np.median(ref[f_ok]))))

    # ---- precision: survey features inside the reference field
    n_in, n_ok = 0, 0
    for i, f in enumerate(features, 1):
        reg = _region(labels, f, i)
        cov = float(f_ok[reg].mean()) if reg.any() else 0.0
        f.properties[f"{name}_coverage"] = cov
        if cov < min_coverage:
            f.evidence[name] = {"verdict": f"not covered ({cov:.0%} of feature)"}
            f.properties["validated"] = None
            continue
        sign = -1 if f.kind in ("pit", "groove") else 1
        vals = ref[reg & f_ok]
        mean = float(np.mean(vals))
        n_eff = max(reg.sum() / 25.0, 1.0)  # neighbouring pixels are correlated
        ok = bool(np.sign(mean) == sign and abs(mean) > 2 * s_ref / np.sqrt(n_eff))
        f.evidence[name] = {"relief_nm": mean * 1e3, "verdict": "confirms" if ok else "does not confirm"}
        f.properties["validated"] = ok
        n_in += 1
        n_ok += ok

    # ---- recall: the reference's own features, are they found by the survey?
    survey_sign = np.zeros(labels.shape, np.int8)
    for i, f in enumerate(features, 1):
        survey_sign[labels == i] = -1 if f.kind in ("pit", "groove") else 1
    rs = cv2.GaussianBlur(np.where(f_ok, ref, 0).astype(np.float32), (0, 0), 1.0)
    interior = cv2.erode(f_ok.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    min_px = max(int(np.ceil(min_area_um2 / pitch ** 2)), 4)
    n_ref, n_found = 0, 0
    for sign in (-1, 1):
        m = interior & (sign * rs > k * s_ref)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        for rp in regionprops(label(m, connectivity=2)):
            if rp.area < min_px:
                continue
            n_ref += 1
            rr, cc = rp.coords[:, 0], rp.coords[:, 1]
            n_found += bool(np.any(survey_sign[rr, cc] == sign))
    return {"precision": n_ok / n_in if n_in else None, "n_survey_in_ref": n_in, "n_confirmed": n_ok,
            "recall": n_found / n_ref if n_ref else None, "n_ref_features": n_ref, "n_ref_found": n_found,
            "ref_noise_sigma_nm": s_ref * 1e3, "threshold_k": k, "min_area_um2": min_area_um2,
            "note": "precision: survey features inside the reference field confirmed with the same sign; "
                    "recall: reference relief features (same robust threshold) overlapped by a same-sign "
                    "survey feature."}


def validate_objects(features: list[Feature], labels: np.ndarray, maps: dict[str, np.ndarray],
                     expected: dict[str, int], min_coverage: float = 0.8) -> dict:
    """Agreement of survey objects (e.g. SE watershed filaments) with physical expectations.

    ``expected`` maps an evidence name to the expected sign of its contrast
    inside objects versus the surrounding ring (e.g. ``{"afm_height": +1,
    "eds_Nb": +1, "eds_Cu": -1}``). Returns, per map, the fraction of covered
    objects whose contrast has the expected sign.
    """
    out = {}
    for name, sign in expected.items():
        emap = maps.get(name)
        if emap is None:
            continue
        n, ok = 0, 0
        for i, f in enumerate(features, 1):
            reg = _region(labels, f, i)
            if not reg.any() or np.isfinite(emap[reg]).mean() < min_coverage:
                continue
            z = contrast_zscore(emap, reg)
            if not np.isfinite(z):
                continue
            n += 1
            ok += bool(np.sign(z) == sign)
        out[name] = {"expected_sign": sign, "n_objects": n, "fraction_expected": ok / n if n else None}
    return out
