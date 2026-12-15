"""Registration quality metrics and drift (spatially varying residual) analysis."""
from __future__ import annotations

import numpy as np
from skimage.registration import phase_cross_correlation


def ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Pearson correlation of two images over finite (and masked) pixels."""
    m = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        m &= mask
    if m.sum() < 10:
        return float("nan")
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


def normalized_mi(a: np.ndarray, b: np.ndarray, bins: int = 32, mask: np.ndarray | None = None) -> float:
    """Normalised mutual information (H(A)+H(B))/H(A,B), in [1, 2]."""
    m = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        m &= mask
    if m.sum() < 10:
        return float("nan")
    h, _, _ = np.histogram2d(a[m], b[m], bins=bins)
    p = h / h.sum()
    px, py = p.sum(1), p.sum(0)

    def H(q):
        q = q[q > 0]
        return -(q * np.log(q)).sum()
    return float((H(px) + H(py)) / H(p.ravel()))


def tile_residuals(ref: np.ndarray, mov: np.ndarray, n_tiles: int = 4, min_valid: float = 0.9,
                   min_std: float = 1e-3, upsample: int = 10) -> list[dict]:
    """Phase-correlation shift between ``ref`` and ``mov`` in a grid of tiles.

    Both images must already be on the same grid (moving warped to reference).
    Each entry gives the tile centre, residual shift (row, col) in pixels that
    would move ``mov`` onto ``ref``, the tile NCC after correcting that shift,
    and a ``reliable`` flag (enough valid pixels, texture and correlation).
    """
    valid = np.isfinite(ref) & np.isfinite(mov)
    if not valid.any():
        return []
    rows, cols = np.where(valid)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    out = []
    re = np.linspace(r0, r1, n_tiles + 1).astype(int)
    ce = np.linspace(c0, c1, n_tiles + 1).astype(int)
    for i in range(n_tiles):
        for j in range(n_tiles):
            sl = (slice(re[i], re[i + 1]), slice(ce[j], ce[j + 1]))
            v = valid[sl]
            if v.size < 64 or v.mean() < min_valid:
                continue
            a = np.where(v, ref[sl], 0.0)
            b = np.where(v, mov[sl], 0.0)
            a = (a - a[v].mean()) * v
            b = (b - b[v].mean()) * v
            if a[v].std() < min_std or b[v].std() < min_std:
                continue
            try:
                shift, _, _ = phase_cross_correlation(a, b, upsample_factor=upsample, normalization=None)
            except Exception:  # pragma: no cover - degenerate tile
                continue
            c_raw = ncc(a, b, v)
            out.append({"center_rc": [float((re[i] + re[i + 1]) / 2), float((ce[j] + ce[j + 1]) / 2)],
                        "shift_rc": [float(shift[0]), float(shift[1])],
                        "ncc": c_raw,
                        "reliable": bool(abs(c_raw) > 0.15 and np.hypot(*shift) < 0.25 * min(a.shape))})
    return out


def drift_summary(tiles: list[dict], pitch_um: float) -> dict:
    """Summarise tile residuals: median/max magnitude and a linear drift fit.

    The fit ``shift = a + B·(r, c)`` captures scan drift / scale error; its
    implied change in shift across the overlap is reported in µm.
    """
    rel = [t for t in tiles if t["reliable"]]
    res = {"n_tiles": len(tiles), "n_reliable": len(rel)}
    if not rel:
        return {**res, "status": "no reliable tiles"}
    s = np.array([t["shift_rc"] for t in rel])
    p = np.array([t["center_rc"] for t in rel])
    mag = np.hypot(s[:, 0], s[:, 1])
    res.update({"median_residual_px": float(np.median(mag)), "max_residual_px": float(mag.max()),
                "median_residual_um": float(np.median(mag) * pitch_um),
                "max_residual_um": float(mag.max() * pitch_um),
                "mean_shift_rc_px": s.mean(0).tolist()})
    if len(rel) >= 4:
        X = np.c_[np.ones(len(p)), p]
        coef, *_ = np.linalg.lstsq(X, s, rcond=None)
        span = p.max(0) - p.min(0)
        change = np.abs(coef[1:] * span[:, None]).sum(0)  # per output axis
        res["linear_drift_across_overlap_px_rc"] = change.tolist()
        res["linear_drift_across_overlap_um"] = float(np.hypot(*change) * pitch_um)
        res["fit_rms_px"] = float(np.sqrt(((X @ coef - s) ** 2).sum(1).mean()))
    return res
