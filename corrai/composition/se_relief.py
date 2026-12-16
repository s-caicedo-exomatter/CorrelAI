"""AFM recommendations for fields without BSD (the wire): what to scan, from the SE image alone.

Without BSD there is no shape-from-shading height, so the relief features of the BSD path do not
exist. Two kinds of AFM topography scan are recommended from the SE phases (:mod:`.se_only`):

1. **SE relief candidates** (:func:`se_relief_candidates`): small spots whose SE brightness departs
   from what their phase shows nearby (phase-wise smooth background, ``background_um``), by more than
   ``k`` robust σ of that phase, away from the phase boundaries (where SE edge contrast dominates).
   SE contrast does not give the sign of the relief reliably, so the kind only says what SE shows
   (``se_dark_spot`` / ``se_bright_spot``); the AFM check is unsigned.
2. **Height step across each phase boundary** (:func:`boundary_step_scans`): one scan per pair of
   touching SE phases, placed like the EDS boundary map (same box, same cleaning), so both
   instruments measure the same area: polishing leaves the harder phase higher.

On wire10 (checked against the registered 20 µm AFM): the SE-dark candidates were 50–150 nm
depressions, the SE-bright ones 15–43 nm bumps, against a median of 14 nm for random spots.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from ..features.schema import Feature, Grid
from .features import _bbox, _boundary_box, _box_um
from .phases import masked_smooth
from .se_only import clean_small_regions


def _phase_band(labels: np.ndarray, band_px: int) -> np.ndarray:
    """Pixels within ``band_px`` of a boundary between two phases (or of unassigned pixels)."""
    edge = np.zeros(labels.shape, bool)
    for j in np.unique(labels):
        m = labels == j
        edge |= ndi.binary_dilation(m) & ~m
    return ndi.binary_dilation(edge, iterations=max(band_px, 1)) if band_px > 0 else edge


def se_residual_z(img: np.ndarray, labels: np.ndarray, pitch_um: float, *, smooth_um: float = 0.15,
                  background_um: float = 1.5, band_um: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    """SE brightness minus the phase's local background, in robust σ of that phase.

    Returns ``(z, band)``: ``z`` is 0 on unassigned pixels; ``band`` marks the boundary band whose
    pixels do not enter the σ and are not used for candidates.
    """
    E = img / np.nanmedian(img[labels >= 0])
    E = np.where(np.isfinite(E), E, 1.0)
    bg = np.ones_like(E)
    for j in range(int(labels.max()) + 1):
        m = labels == j
        if m.any():
            s, _ = masked_smooth(E, m, background_um / pitch_um, 0.1)
            bg[m] = np.nan_to_num(s[m], nan=1.0)
    R = ndi.gaussian_filter(E, smooth_um / pitch_um) - bg
    band = _phase_band(labels, int(round(band_um / pitch_um)))
    z = np.zeros_like(R)
    for j in range(int(labels.max()) + 1):
        m = labels == j
        sel = m & ~band
        if sel.sum() < 50:
            continue
        med = np.median(R[sel])
        sd = 1.4826 * np.median(np.abs(R[sel] - med)) or 1e-9
        z[m] = (R[m] - med) / sd
    return z, band


def se_relief_candidates(img: np.ndarray, labels: np.ndarray, grid: Grid, *, prefix: str, smooth_um: float = 0.15,
                         k: float = 4.0, min_area_um2: float = 0.2, background_um: float = 1.5, band_um: float = 0.4,
                         top_n: int = 15, min_box_um: float = 6.0) -> tuple[list[Feature], np.ndarray]:
    """SE spots that stand out from their phase → AFM topography scan recommendations.

    ``labels``: SE phase map on ``grid`` (−1 = unassigned). Returns the ``top_n`` candidates ranked by
    |z|·√area and a label map numbering them 1..n (0 elsewhere) on ``grid``. Scans are at least
    ``min_box_um`` wide: enough texture around the spot for the AFM check, and enough to register.
    """
    pw = float(min(abs(grid.pitch_um[0]), abs(grid.pitch_um[1])))
    z, band = se_residual_z(img, labels, pw, smooth_um=smooth_um, background_um=background_um, band_um=band_um)
    cand = (np.abs(z) > k) & ~band & (labels >= 0)
    cl, n = ndi.label(cand)
    px_area = abs(grid.pitch_um[0] * grid.pitch_um[1])
    rows = []
    for i, sl in enumerate(ndi.find_objects(cl), 1):
        region = cl[sl] == i
        area = float(region.sum() * px_area)
        if area < min_area_um2:
            continue
        zz = float(z[sl][region].mean())
        rows.append((abs(zz) * np.sqrt(area), i, zz, area))
    rows.sort(reverse=True)
    rows = rows[:top_n]
    out_lab = np.zeros(labels.shape, np.int32)
    feats = []
    for j, (score, i, zz, area) in enumerate(rows, 1):
        region = cl == i
        out_lab[region] = j
        rr, cc = np.nonzero(region)
        cr, cc_ = float(rr.mean()), float(cc.mean())
        ph = int(np.bincount(labels[region]).argmax())
        cov = np.cov(np.c_[rr, cc].T) if rr.size > 2 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(cov))
        ecc = float(np.sqrt(1 - ev[0] / ev[1])) if ev[1] > 0 else 0.0
        dark = zz < 0
        f = Feature(id=f"{prefix}-SR{j:02d}", kind="se_dark_spot" if dark else "se_bright_spot", source="se_relief",
                    centroid_px=(cr, cc_), centroid_um=grid.to_world(cr, cc_), bbox_px=_bbox(region), area_um2=area,
                    properties={"se_zscore": zz, "phase_index": ph, "eccentricity": ecc,
                                "eq_diameter_um": float(np.sqrt(4 * area / np.pi)),
                                "height_hypothesis": "lower" if dark else "higher", "afm_coverage": 0.0},
                    evidence={"se_residual": {"zscore": zz, "verdict": f"{'darker' if dark else 'brighter'} than SE phase "
                                                                       f"{ph + 1} around it by {abs(zz):.1f} σ"}},
                    confidence=float(1 - np.exp(-abs(zz) / k)), score=float(score))
        r0, c0, r1, c1 = f.bbox_px
        width = max(r1 - r0, c1 - c0) * pw
        f.recommendations.append({
            "action": "AFM topography scan", "priority": f.score,
            "scan_box_um": _box_um(f.bbox_px, f.centroid_um, grid, min_um=min_box_um),
            "suggested_pixel_um": float(np.clip(width / 20, 0.01, 0.05)),
            "why": f"SE spot {'darker' if dark else 'brighter'} than its phase by {abs(zz):.1f} σ "
                   f"({area:.2f} µm², eccentricity {ecc:.2f}), away from phase boundaries: measure its relief "
                   f"(SE suggests {'a depression' if dark else 'a bump'})"})
        feats.append(f)
    return feats, out_lab


def boundary_step_scans(labels: np.ndarray, grid: Grid, *, prefix: str, box_um: float = 10.0, min_share: float = 0.3,
                        clean: bool = True, pixel_um: float = 0.05) -> list[Feature]:
    """One AFM topography scan across the boundary of each pair of touching SE phases.

    Same placement as the EDS boundary map of :func:`.se_only.se_eds_plan` (islands smaller than a
    quarter of the box merged first, then the box where both phases fill the most of it).
    """
    pw = float(min(abs(grid.pitch_um[0]), abs(grid.pitch_um[1])))
    side_px = max(1, int(round(box_um / pw)))
    lab = clean_small_regions(labels, int(0.25 * side_px ** 2)) if clean else labels
    n = int(lab.max()) + 1
    feats = []
    for pa in range(n):
        for pb in range(pa + 1, n):
            if not (ndi.binary_dilation(lab == pa, iterations=2) & (lab == pb)).any():
                continue
            hit = _boundary_box(lab, pa, pb, side_px, min_share)
            if hit is None:
                continue
            (r0, c0, r1, c1), fa, fb = hit
            cy, cx = (r0 + r1) / 2, (c0 + c1) / 2
            x, y = grid.to_world(cy, cx)
            side = (c1 - c0) * pw
            f = Feature(id="", kind="phase_boundary", source="se_relief", centroid_px=(cy, cx), centroid_um=(x, y),
                        bbox_px=(r0, c0, r1, c1), area_um2=side * side,
                        properties={"phase_a": pa, "phase_b": pb, "share_a": fa, "share_b": fb, "n_phases": n,
                                    "afm_coverage": 0.0},
                        confidence=1.0, score=float(min(fa, fb) * (fa + fb)))
            f.recommendations.append({
                "action": "AFM topography scan", "priority": f.score, "scan_box_um": [x - side / 2, y - side / 2, side, side],
                "suggested_pixel_um": pixel_um,
                "why": f"height step between SE phases {pa + 1} and {pb + 1} of {n} (the box holds {fa:.0%} / {fb:.0%} "
                       f"of them; same box as their EDS map): polishing leaves the harder phase higher"})
            feats.append(f)
    feats.sort(key=lambda f: -f.score)
    for i, f in enumerate(feats, 1):
        f.id = f"{prefix}-SB{i:02d}"
    return feats
