"""Turn channels into comparable "proxy" images for cross-modal registration.

Different modalities share *structure* (edges, inclusions, domains) but not
intensity, so we compare normalised and high-passed images, or their gradient
magnitude. All functions are pure and NaN-aware.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..loaders.channel import Channel, Field


def fill_nan(img: np.ndarray, value: float | None = None) -> np.ndarray:
    """Replace NaNs by ``value`` (default: median of finite pixels)."""
    out = np.array(img, dtype=np.float32, copy=True)
    m = ~np.isfinite(out)
    if m.any():
        out[m] = np.nanmedian(out) if value is None else value
    return out


def level_lines(img: np.ndarray) -> np.ndarray:
    """Subtract each row's median (removes AFM line-to-line offsets/streaks)."""
    return img - np.nanmedian(img, axis=1, keepdims=True)


def robust_normalise(img: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """Clip to the [lo, hi] percentiles and scale to zero mean / unit std."""
    a = fill_nan(img)
    p0, p1 = np.percentile(a, [lo, hi])
    a = np.clip(a, p0, p1)
    s = a.std()
    return ((a - a.mean()) / (s if s > 0 else 1.0)).astype(np.float32)


def wide_blur(a: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian blur that stays fast for very large σ.

    For σ > 8 px the blur is computed on a copy downsampled by ``k = σ/4``
    (σ = 4 px there) and resized back; for a smooth background estimate this
    is equivalent to the full-resolution blur at a fraction of the cost.
    """
    a = np.asarray(a, np.float32)
    if sigma_px <= 8:
        return cv2.GaussianBlur(a, (0, 0), sigma_px)
    k = sigma_px / 4.0
    small = cv2.resize(a, (max(int(a.shape[1] / k), 2), max(int(a.shape[0] / k), 2)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 4.0)
    return cv2.resize(small, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)


def highpass(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Remove slow background (tilt, bow, shading) with a Gaussian high-pass."""
    a = fill_nan(img)
    return (a - wide_blur(a, sigma_px)).astype(np.float32)


def grad_mag(img: np.ndarray, sigma_px: float = 1.0) -> np.ndarray:
    """Gradient magnitude after light smoothing (polarity-invariant edges)."""
    a = cv2.GaussianBlur(fill_nan(img), (0, 0), max(sigma_px, 0.3))
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def resample_to_pitch(img: np.ndarray, pitch_in: tuple[float, float],
                      pitch_out: float) -> np.ndarray:
    """Resize so that pixels have pitch ``pitch_out`` µm (area-averaging)."""
    dy, dx = abs(pitch_in[0]), abs(pitch_in[1])
    ny, nx = img.shape
    out_shape = (max(int(round(nx * dx / pitch_out)), 4), max(int(round(ny * dy / pitch_out)), 4))
    a = fill_nan(img)
    interp = cv2.INTER_AREA if pitch_out > min(dx, dy) else cv2.INTER_LINEAR
    return cv2.resize(a, out_shape, interpolation=interp)


def base_image(ch: Channel) -> np.ndarray:
    """Modality-specific clean-up before any proxy transform."""
    a = np.asarray(ch.data, dtype=np.float32)
    if ch.modality in ("AFM_HEIGHT", "AFM_PHASE", "FIRE_STIFFNESS", "FIRE_ADHESION"):
        a = level_lines(a)
    if ch.modality in ("FIRE_STIFFNESS", "FIRE_ADHESION"):
        a = np.log(np.clip(a - np.nanmin(a) + 1e-6, 1e-6, None))
    return a


def make_proxy(img: np.ndarray, kind: str, pitch_um: float, feature_um: float = 0.3) -> np.ndarray:
    """Build a proxy of ``kind`` from an image already at working pitch.

    ``kind`` is ``"intensity"`` (high-passed, normalised), ``"gradient"``
    (gradient magnitude, normalised), or a watershed-segmentation proxy
    ``"ws_mask"`` / ``"ws_boundary"`` (see :mod:`corrai.registration.segment`).
    ``feature_um`` sets the smoothing scale.
    """
    if kind.startswith("ws_"):
        from .segment import segmentation_proxy  # local import: segment imports this module
        return segmentation_proxy(img, kind, pitch_um, feature_um)
    sigma = max(feature_um / pitch_um, 0.5)
    hp = highpass(img, sigma_px=max(30 * sigma, 8.0))
    if kind == "intensity":
        return robust_normalise(cv2.GaussianBlur(hp, (0, 0), sigma * 0.5))
    if kind == "gradient":
        return robust_normalise(grad_mag(hp, sigma))
    raise ValueError(kind)


def eds_total_or_sum(field: Field, keys: list[str]) -> np.ndarray | None:
    """Sum of robust-normalised EDS maps (a "total signal" proxy)."""
    if not keys:
        return None
    acc = sum(robust_normalise(field[k].data) for k in keys)
    return acc / len(keys)
