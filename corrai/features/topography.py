"""Detect topographic features (pits, protrusions, grooves, ridges) in a height map.

Unsupervised and transparent:

1. *relief* = height − wide Gaussian background (``scale_um``), so features are
   measured relative to their surroundings, independently of tilt/bow;
2. robust noise level ``s`` = 1.4826·MAD(relief); pixels beyond ``k·s`` form
   candidate pit / protrusion regions (light smoothing + opening first);
3. regions are classified by shape (elongated → groove / ridge);
4. each region gets properties, per-channel evidence (height + its σ, AFM
   where it overlaps, BSD composition contrast, any extra evidence maps) and
   a confidence in [0, 1].
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.measure import label, regionprops

from ..registration.proxies import wide_blur
from .schema import Feature, Grid


def relief_map(z: np.ndarray, valid: np.ndarray, pitch_um: float, scale_um: float = 3.0,
               k: float = 3.0, iterations: int = 2) -> np.ndarray:
    """Height minus a robust, mask-aware Gaussian background (NaN outside ``valid``).

    The background is re-estimated ``iterations`` times with pixels whose
    relief exceeds ``k``·σ excluded, so a deep pit does not drag the
    background down and create a fake "raised halo" around itself.
    """
    sig = scale_um / pitch_um
    # remove the global plane first: blurring a tilted surface with reflected
    # borders bends it near the edges and creates fake grooves/ridges there
    yy, xx = np.nonzero(valid)
    A = np.c_[np.ones(len(yy)), xx, yy]
    c = np.linalg.lstsq(A, z[valid].astype(np.float64), rcond=None)[0]
    Y, X = np.indices(z.shape)
    z = (z - (c[0] + c[1] * X + c[2] * Y)).astype(np.float32)
    use = valid.copy()
    rel = None
    for _ in range(iterations + 1):
        zf = np.where(use, z, 0).astype(np.float32)
        w = wide_blur(use.astype(np.float32), sig)
        bg = wide_blur(zf, sig) / np.maximum(w, 1e-6)
        rel = np.where(valid, z - bg, np.nan).astype(np.float32)
        f = np.isfinite(rel)
        s = 1.4826 * np.median(np.abs(rel[f] - np.median(rel[f])))
        use = valid & (np.abs(np.nan_to_num(rel)) <= k * s)
    return rel


def local_roughness(relief: np.ndarray, pitch_um: float, window_um: float = 1.0) -> np.ndarray:
    """Local RMS roughness Rq of the relief in a ``window_um`` box (same units as relief)."""
    v = np.isfinite(relief)
    r = np.where(v, relief, 0).astype(np.float32)
    k = max(int(round(window_um / pitch_um)), 3)
    n = cv2.boxFilter(v.astype(np.float32), -1, (k, k), normalize=True)
    m1 = cv2.boxFilter(r, -1, (k, k), normalize=True) / np.maximum(n, 1e-6)
    m2 = cv2.boxFilter(r * r, -1, (k, k), normalize=True) / np.maximum(n, 1e-6)
    return np.where(v, np.sqrt(np.clip(m2 - m1 * m1, 0, None)), np.nan).astype(np.float32)


def level_zscore(img: np.ndarray, region: np.ndarray) -> float:
    """(median inside − field median) / robust field std: where the feature sits on the map."""
    f = img[np.isfinite(img)]
    a = img[region]
    a = a[np.isfinite(a)]
    if a.size < 3 or f.size < 10:
        return float("nan")
    mad = 1.4826 * np.median(np.abs(f - np.median(f)))
    return float((np.median(a) - np.median(f)) / (mad + 1e-12))


def level_percentile(img: np.ndarray, region: np.ndarray) -> float:
    """Fraction of the field's pixels below the feature's median value (0..1).

    Robust for bimodal maps (two phases), where a z-score against the field
    median saturates: 0.8 means "sits higher than 80 % of the field".
    """
    f = img[np.isfinite(img)]
    a = img[region]
    a = a[np.isfinite(a)]
    if a.size < 3 or f.size < 10:
        return float("nan")
    m = np.median(a)
    return float(np.mean(f < m) + 0.5 * np.mean(f == m))  # mid-rank handles ties


def contrast_zscore(img: np.ndarray, region: np.ndarray, ring_px: int = 6) -> float:
    """(mean inside − mean of a surrounding ring) / std of the ring."""
    ring = cv2.dilate(region.astype(np.uint8), np.ones((2 * ring_px + 1,) * 2, np.uint8)).astype(bool) & ~region
    a, b = img[region], img[ring]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 3 or b.size < 10:
        return float("nan")
    return float((a.mean() - b.mean()) / (b.std() + 1e-12))


def detect_relief_features(z: np.ndarray, valid: np.ndarray, grid: Grid, *,
                           sigma: np.ndarray | None = None,
                           z_afm: np.ndarray | None = None,
                           composition: np.ndarray | None = None,
                           edge_mask: np.ndarray | None = None,
                           extra_evidence: dict[str, np.ndarray] | None = None,
                           height_label: str = "height", relative_scale: bool = False,
                           scale_um: float = 3.0, k: float = 3.0, min_area_um2: float = 0.02,
                           elongation: float = 4.0, min_length_um: float = 2.0,
                           ) -> tuple[list[Feature], dict[str, np.ndarray], dict]:
    """Find relief features in ``z`` (µm) on ``grid``.

    Parameters
    ----------
    sigma:
        Per-pixel height uncertainty (µm), e.g. ``sigma_predicted``.
    z_afm:
        AFM height on the same grid (NaN outside its field) for confirmation.
    composition, extra_evidence:
        Maps on the same grid; each feature gets an inside-vs-ring z-score.
    relative_scale:
        True when the height's absolute scale is unreliable (polymer):
        relief values are then reported but flagged as relative.

    Returns ``(features, maps, stats)`` with maps ``relief``, ``roughness``, ``labels``.
    """
    dy, dx = (abs(v) for v in grid.pitch_um)
    pitch = float(np.sqrt(dx * dy))
    px_area = dx * dy
    rel = relief_map(z, valid, pitch, scale_um)
    finite = np.isfinite(rel)
    s = float(1.4826 * np.median(np.abs(rel[finite] - np.median(rel[finite]))))
    rs = cv2.GaussianBlur(np.where(finite, rel, 0).astype(np.float32), (0, 0), 1.0)
    rough = local_roughness(rel, pitch)
    rel_afm = None
    s_afm = None
    if z_afm is not None and np.isfinite(z_afm).any():
        va = np.isfinite(z_afm)
        rel_afm = relief_map(np.where(va, z_afm, 0), va, pitch, scale_um)
        fa = np.isfinite(rel_afm)
        s_afm = float(1.4826 * np.median(np.abs(rel_afm[fa] - np.median(rel_afm[fa]))))

    kernel = np.ones((3, 3), np.uint8)
    labels_all = np.zeros(z.shape, np.int32)
    feats: list[Feature] = []
    min_px = max(int(np.ceil(min_area_um2 / px_area)), 4)
    for sign, base_kind in ((-1, "pit"), (1, "protrusion")):
        m = finite & (sign * rs > k * s)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)
        lab = label(m, connectivity=2)
        for rp in regionprops(lab):
            if rp.area < min_px:
                continue
            region = lab == rp.label
            r0, c0, r1, c1 = rp.bbox
            vals = rel[region]
            major = rp.axis_major_length * pitch
            minor = max(rp.axis_minor_length * pitch, pitch)
            kind = base_kind
            if major / minor >= elongation and major >= min_length_um:
                kind = "groove" if sign < 0 else "ridge"
            mean_nm = float(np.nanmean(vals) * 1e3)
            ext_nm = float((np.nanmin(vals) if sign < 0 else np.nanmax(vals)) * 1e3)
            props = {"mean_relief_nm": mean_nm, "extreme_relief_nm": ext_nm,
                     "volume_um3": float(np.nansum(vals) * px_area),
                     "length_um": float(major), "width_um": float(minor),
                     "eq_diameter_um": float(rp.equivalent_diameter_area * pitch),
                     "orientation_deg": float(np.degrees(rp.orientation)),
                     "rq_inside_nm": float(np.nanstd(vals) * 1e3),
                     "rq_surroundings_nm": float(np.nanmedian(rough[cv2.dilate(region.astype(np.uint8),
                                                 np.ones((15, 15), np.uint8)).astype(bool) & ~region]) * 1e3),
                     "relief_scale": "relative" if relative_scale else "absolute (AFM-calibrated)"}
            det_snr = abs(np.nanmean(vals)) / max(s, 1e-12)
            ev = {height_label: {"relief_nm": mean_nm, "detection_snr": float(det_snr),
                                 "verdict": kind}}
            flags = []
            conf = float(1 - np.exp(-det_snr / k))   # 0.63 at the threshold, → 1 for strong features
            if sigma is not None:
                sig_nm = float(np.nanmean(sigma[region]) * 1e3)
                snr = abs(mean_nm) / max(sig_nm, 1e-9)
                ev[height_label].update({"sigma_nm": sig_nm, "snr_vs_sigma": float(snr)})
                conf *= float(np.clip(snr / 2.0, 0.2, 1.0))
            if edge_mask is not None and edge_mask[region].mean() > 0.3:
                flags.append("on composition edge: BSD height least reliable here")
            afm_cov = 0.0
            if rel_afm is not None:
                inside_afm = np.isfinite(rel_afm[region])
                afm_cov = float(inside_afm.mean())
                if afm_cov > 0.8:
                    a_nm = float(np.nanmean(rel_afm[region]) * 1e3)
                    agree = np.sign(a_nm) == sign and abs(a_nm) > 2 * s_afm * 1e3 / np.sqrt(max(region.sum() / 25, 1))
                    ev["afm"] = {"relief_nm": a_nm, "verdict": "confirms" if agree else "does not confirm"}
                    props["rq_afm_inside_nm"] = float(np.nanstd(rel_afm[region]) * 1e3)
                    conf = max(conf, 0.9) if agree else conf * 0.3
                    if not agree:
                        flags.append("not confirmed by AFM")
                else:
                    ev["afm"] = {"verdict": f"not covered ({afm_cov:.0%} of feature)"}
            props["afm_coverage"] = afm_cov
            if composition is not None:
                zc = contrast_zscore(composition, region)
                ev["bsd_composition"] = {"zscore_vs_ring": zc,
                                         "verdict": "brighter (higher Z)" if zc > 2 else "darker (lower Z)" if zc < -2
                                         else "no clear contrast"}
            for name, emap in (extra_evidence or {}).items():
                zc = contrast_zscore(emap, region)
                zl = level_zscore(emap, region)
                pl = level_percentile(emap, region)
                ev[name] = {"zscore_vs_ring": zc, "level_zscore_in_field": zl, "level_percentile_in_field": pl,
                            "verdict": ("locally enriched" if zc > 2 else "locally depleted" if zc < -2
                                        else "no local contrast")
                            + (f", sits above {pl:.0%} of the field" if pl >= 0.6 else
                               f", sits below {1 - pl:.0%} of the field" if pl <= 0.4 else "")}
            if grid.registration_status != "registered":
                conf *= 0.7
                flags.append("positions rely on stage coordinates (nominal registration)")
            cr, cc = rp.centroid
            area = float(rp.area * px_area)
            f = Feature(id="", kind=kind, source="topography", centroid_px=(float(cr), float(cc)),
                        centroid_um=grid.to_world(cr, cc), bbox_px=(int(r0), int(c0), int(r1), int(c1)),
                        area_um2=area, properties=props, evidence=ev, confidence=float(np.clip(conf, 0, 1)),
                        flags=flags)
            f.score = abs(mean_nm) * np.sqrt(area) * f.confidence
            feats.append(f)
            labels_all[region] = len(feats)
    order = sorted(range(len(feats)), key=lambda i: -feats[i].score)
    ranked = []
    relabel = np.zeros(len(feats) + 1, np.int32)
    for rank, i in enumerate(order, 1):
        feats[i].id = f"{grid.name}-T{rank:03d}"
        relabel[i + 1] = rank
        ranked.append(feats[i])
    labels_ranked = relabel[labels_all]
    stats = {"relief_noise_sigma_nm": s * 1e3, "threshold_nm": k * s * 1e3, "scale_um": scale_um,
             "n_features": len(ranked), "counts": {kd: sum(f.kind == kd for f in ranked)
                                                    for kd in ("pit", "protrusion", "groove", "ridge")},
             "median_roughness_nm": float(np.nanmedian(rough) * 1e3)}
    return ranked, {"relief": rel, "roughness": rough, "labels": labels_ranked}, stats
