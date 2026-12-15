"""Global translation search with masked normalised cross-correlation (NCC).

Masked NCC (Padfield, IEEE TIP 2012) normalises every shift by the actual
overlap, so it is well-defined for partially overlapping fields of different
sizes; plain phase correlation is not. We return the whole NCC surface inside
the search window so the peak can be judged (peak-to-sidelobe ratio) rather
than just trusted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve


def masked_ncc(fixed: np.ndarray, moving: np.ndarray, fixed_mask: np.ndarray | None = None,
               moving_mask: np.ndarray | None = None, min_overlap: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Full masked-NCC surface between ``fixed`` and ``moving``.

    Returns ``(ncc, overlap)``, both of shape ``(H+h-1, W+w-1)``. Entry
    ``[i, j]`` corresponds to the moving image's pixel (0, 0) lying on fixed
    pixel ``(i - (h-1), j - (w-1))``. Shifts whose overlap is below
    ``min_overlap`` × (area of the smaller image) are set to 0.
    """
    f = np.nan_to_num(np.asarray(fixed, np.float64))
    m = np.nan_to_num(np.asarray(moving, np.float64))
    mf = np.ones_like(f) if fixed_mask is None else fixed_mask.astype(np.float64)
    mm = np.ones_like(m) if moving_mask is None else moving_mask.astype(np.float64)
    f = f * mf
    m = m * mm
    mr, mmr = m[::-1, ::-1], mm[::-1, ::-1]

    def conv(a, b):
        return fftconvolve(a, b, mode="full")

    overlap = np.round(conv(mf, mmr))
    ov = np.maximum(overlap, 1.0)
    f1 = conv(f, mmr)
    m1 = conv(mf, mr)
    num = conv(f, mr) - f1 * m1 / ov
    f2 = conv(f * f, mmr) - f1 * f1 / ov
    m2 = conv(mf, mr * mr) - m1 * m1 / ov
    den = np.sqrt(np.clip(f2, 0, None) * np.clip(m2, 0, None))
    ncc = np.where(den > 1e-9 * max(den.max(), 1e-30), num / np.maximum(den, 1e-30), 0.0)
    smaller = min(mf.sum(), mm.sum())
    ncc[overlap < min_overlap * smaller] = 0.0
    return np.clip(ncc, -1, 1), overlap


@dataclass
class Peak:
    """Best translation found by :func:`search_translation`."""

    offset_rc: tuple[float, float]  # moving origin in fixed px (row, col), sub-pixel
    ncc: float
    psr: float                      # peak-to-sidelobe ratio inside the window
    polarity: int                   # +1 or -1 (contrast inversion)
    overlap_px: float


def _subpixel(s: np.ndarray, i: int, j: int) -> tuple[float, float]:
    def para(a, b, c):
        d = a - 2 * b + c
        return 0.0 if abs(d) < 1e-12 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
    di = para(s[i - 1, j], s[i, j], s[i + 1, j]) if 0 < i < s.shape[0] - 1 else 0.0
    dj = para(s[i, j - 1], s[i, j], s[i, j + 1]) if 0 < j < s.shape[1] - 1 else 0.0
    return i + di, j + dj


def search_translation(fixed: np.ndarray, moving: np.ndarray, predicted_rc: tuple[float, float],
                       radius_px: float, fixed_mask=None, moving_mask=None, allow_inversion: bool = True,
                       min_overlap: float = 0.3, exclusion_px: int = 3) -> Peak:
    """Find the moving-origin position (in fixed px) maximising masked NCC.

    Only offsets within ``radius_px`` of ``predicted_rc`` (the metadata
    prediction) are considered. With ``allow_inversion`` the most negative
    NCC is also a candidate (contrast inversion between modalities).
    """
    ncc, overlap = masked_ncc(fixed, moving, fixed_mask, moving_mask, min_overlap)
    h, w = moving.shape
    rr, cc = np.mgrid[0:ncc.shape[0], 0:ncc.shape[1]]
    off_r, off_c = rr - (h - 1), cc - (w - 1)
    win = np.hypot(off_r - predicted_rc[0], off_c - predicted_rc[1]) <= radius_px
    win &= overlap > 0
    best = None
    for pol in ((1, -1) if allow_inversion else (1,)):
        s = np.where(win, pol * ncc, -np.inf)
        i, j = np.unravel_index(int(np.argmax(s)), s.shape)
        if not np.isfinite(s[i, j]):
            continue
        side = win.copy()
        side[max(i - exclusion_px, 0):i + exclusion_px + 1, max(j - exclusion_px, 0):j + exclusion_px + 1] = False
        vals = (pol * ncc)[side]
        psr = float((s[i, j] - vals.mean()) / (vals.std() + 1e-9)) if vals.size > 10 else 0.0
        si, sj = _subpixel(np.where(win, pol * ncc, np.nanmin(pol * ncc)), i, j)
        pk = Peak((si - (h - 1), sj - (w - 1)), float(s[i, j]), psr, pol, float(overlap[i, j]))
        if best is None or pk.psr > best.psr:
            best = pk
    if best is None:
        raise RuntimeError("no valid overlap inside the search window")
    return best
