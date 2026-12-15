"""Unsupervised, per-image noise estimation.

We use Immerkær's fast noise estimator (CVIU 1996): convolve with a mask that
cancels locally linear signal (and is thus mostly blind to texture) and take
the mean absolute response. Binning that response by local signal level gives
a signal-dependent noise model σ(S), which captures shot-noise behaviour of
electron detectors without any training data.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_MASK = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
_K = np.sqrt(np.pi / 2.0) / 6.0  # converts mean |I*N| to σ for white Gaussian noise


def immerkaer_sigma(img: np.ndarray) -> float:
    """Global noise standard deviation of ``img`` (NaN-aware)."""
    a = np.asarray(img, np.float32)
    f = np.isfinite(a)
    a = np.where(f, a, np.nanmedian(a))
    r = np.abs(cv2.filter2D(a, -1, _MASK, borderType=cv2.BORDER_REFLECT))
    valid = cv2.erode(f.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    valid[[0, -1], :] = False
    valid[:, [0, -1]] = False
    return float(_K * r[valid].mean())


@dataclass
class NoiseModel:
    """Signal-dependent noise σ(S) from binned Immerkær responses."""

    levels: np.ndarray
    sigmas: np.ndarray
    global_sigma: float

    def __call__(self, signal: np.ndarray) -> np.ndarray:
        """σ evaluated at each pixel's signal level (linear interpolation)."""
        return np.interp(signal, self.levels, self.sigmas).astype(np.float32)


def fit_noise_model(img: np.ndarray, n_bins: int = 16, smooth_px: float = 3.0,
                    texture_quantile: float = 0.8) -> NoiseModel:
    """Fit σ(S) for one image.

    Pixels in the top ``1 - texture_quantile`` of local gradient energy are
    excluded so that edges do not inflate the noise estimate.
    """
    a = np.asarray(img, np.float32)
    f = np.isfinite(a)
    a = np.where(f, a, np.nanmedian(a))
    r = np.abs(cv2.filter2D(a, -1, _MASK, borderType=cv2.BORDER_REFLECT)) * _K
    level = cv2.GaussianBlur(a, (0, 0), smooth_px)
    gx = cv2.Sobel(level, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(level, cv2.CV_32F, 0, 1)
    tex = np.hypot(gx, gy)
    valid = cv2.erode(f.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    valid &= tex <= np.quantile(tex[valid], texture_quantile)
    lv, rv = level[valid], r[valid]
    edges = np.quantile(lv, np.linspace(0, 1, n_bins + 1))
    centers, sig = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (lv >= lo) & (lv <= hi)
        if m.sum() > 200:
            centers.append(float(np.median(lv[m])))
            sig.append(float(rv[m].mean()))
    gs = float(rv.mean())
    if len(centers) < 2:
        centers, sig = [float(lv.min()), float(lv.max())], [gs, gs]
    return NoiseModel(np.array(centers), np.array(sig), gs)
