"""Reading a simulated AFM scan for the SE-only recommendations (:mod:`corrai.composition.se_relief`).

Both checks work on a height map ``z`` already on the survey grid (NaN outside the scan) and the
SE phase labels on that grid, at the place the scan actually landed:

* :func:`fit_phase_plane`: plane plus one offset per SE phase, fitted by least squares. The offsets
  are the phase heights; the residual is the texture.
* :func:`phase_step`: height of phase b minus phase a, with a standard error from the residual
  texture and the number of independent patches (``corr_um``). Measured when both phases fill at
  least ``min_share`` of the scan; confirmed when |step| > 3 standard errors.
* :func:`relief_vs_texture`: mean residual inside a candidate minus its ring, compared with the
  same quantity for the candidate's shape moved over the scan on a grid of half its size (outside
  all candidates; at least ``min_random`` placements). Confirmed when it beats ``quantile`` of
  them. Unsigned: SE does not give the sign; whether the sign matches the SE hypothesis
  (dark = lower) is reported.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def fit_phase_plane(z: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, dict[int, float]]:
    """Residual of z after a plane + per-phase offsets (NaN outside the scan); offsets by phase."""
    fin = np.isfinite(z) & (labels >= 0)
    rr, cc = np.nonzero(fin)
    ph = labels[fin]
    phases = [int(p) for p in np.unique(ph)]
    s = float(max(z.shape))
    A = np.c_[cc / s, rr / s, *[(ph == p).astype(float) for p in phases]]
    coef = np.linalg.lstsq(A, z[fin].astype(np.float64), rcond=None)[0]
    res = np.full(z.shape, np.nan, np.float32)
    res[fin] = z[fin] - A @ coef
    return res, {p: float(coef[2 + i]) for i, p in enumerate(phases)}


def phase_step(z: np.ndarray, labels: np.ndarray, pa: int, pb: int, pitch_um: float, *, min_share: float = 0.2,
               corr_um: float = 0.3) -> dict:
    """Height of SE phase ``pb`` minus ``pa`` inside the scan (z in µm; result in nm)."""
    fin = np.isfinite(z) & (labels >= 0)
    if fin.sum() < 200:
        return {"measured": False, "note": "scan too small"}
    share = {p: float((labels[fin] == p).mean()) for p in (pa, pb)}
    out = {"share_a": round(share[pa], 3), "share_b": round(share[pb], 3)}
    if min(share.values()) < min_share:
        return {**out, "measured": False, "note": f"the scan holds {share[pa]:.0%} / {share[pb]:.0%} of the two phases "
                                                  f"(< {min_share:.0%})"}
    res, off = fit_phase_plane(z, labels)
    sigma = float(1.4826 * np.nanmedian(np.abs(res[fin] - np.nanmedian(res[fin]))))
    per = (corr_um / pitch_um) ** 2
    na, nb = (max((labels[fin] == p).sum() / per, 1.0) for p in (pa, pb))
    step = off[pb] - off[pa]
    se = sigma * np.sqrt(1 / na + 1 / nb)
    return {**out, "measured": True, "step_nm": round(step * 1e3, 1), "stderr_nm": round(se * 1e3, 2),
            "texture_nm": round(sigma * 1e3, 1), "significant": bool(abs(step) > 3 * se),
            "phase_heights_nm": {int(p): round(v * 1e3, 1) for p, v in off.items()}}


def _ring(region: np.ndarray, width_px: int) -> np.ndarray:
    return ndi.binary_dilation(region, iterations=max(width_px, 1)) & ~region


def relief_vs_texture(res: np.ndarray, region: np.ndarray, pitch_um: float, *, exclude: np.ndarray | None = None,
                      ring_um: float = 0.5, min_random: int = 30, quantile: float = 0.95) -> dict:
    """Relief of ``region`` (mean minus ring median, nm) vs the same shape placed elsewhere in the scan."""
    fin = np.isfinite(res)
    w = int(round(ring_um / pitch_um))
    ring = _ring(region, w) & fin

    def rel(reg, rg):
        if reg.sum() == 0 or rg.sum() < 10:
            return np.nan
        return float(np.nanmean(res[reg]) - np.nanmedian(res[rg]))

    d = rel(region & fin, ring)
    rr, cc = np.nonzero(region)
    shape = region[rr.min():rr.max() + 1, cc.min():cc.max() + 1]
    pad = w + 1
    reg_p = np.pad(shape, pad)                       # the shape and its ring in a local window
    ring_p = _ring(reg_p, w)
    h, wd = reg_p.shape
    H, W = res.shape
    banned = (exclude if exclude is not None else region) | ~fin
    step_r, step_c = max(1, shape.shape[0] // 2), max(1, shape.shape[1] // 2)    # grid of placements
    base = []
    for r in range(0, H - h + 1, step_r):
        for c in range(0, W - wd + 1, step_c):
            if (banned[r:r + h, c:c + wd] & (reg_p | ring_p)).any():
                continue
            win = res[r:r + h, c:c + wd]
            base.append(abs(float(np.mean(win[reg_p]) - np.median(win[ring_p]))))
    if not np.isfinite(d) or len(base) < min_random:
        return {"measured": False, "relief_nm": None if not np.isfinite(d) else round(d * 1e3, 1),
                "note": "not enough scan around the candidate to compare"}
    thr = float(np.quantile(base, quantile))
    return {"measured": True, "relief_nm": round(d * 1e3, 1), "random_q_nm": round(thr * 1e3, 1),
            "random_median_nm": round(float(np.median(base)) * 1e3, 1), "n_random": len(base),
            "confirmed": bool(abs(d) > thr)}
