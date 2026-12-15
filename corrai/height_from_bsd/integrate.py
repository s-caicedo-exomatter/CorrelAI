"""Integrate a gradient field (p = ∂z/∂x, q = ∂z/∂y) into a height map.

Frankot–Chellappa least-squares integration (IEEE PAMI 1988) projects the
(generally non-integrable) measured gradients onto the closest integrable
field in the Fourier domain. We mirror-extend the gradients first (z even,
so p is odd in x and q odd in y), which imposes Neumann boundary conditions
and avoids the wrap-around artefacts of a plain periodic FFT.

The operator is linear, which the uncertainty Monte Carlo relies on.
"""
from __future__ import annotations

import numpy as np


def _extend(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirror-extend gradients to 2H×2W consistently with an even height."""
    p_top = np.concatenate([p, -p[:, ::-1]], axis=1)
    p_ext = np.concatenate([p_top, p_top[::-1, :]], axis=0)
    q_top = np.concatenate([q, q[:, ::-1]], axis=1)
    q_ext = np.concatenate([q_top, -q_top[::-1, :]], axis=0)
    return p_ext, q_ext


def frankot_chellappa(p: np.ndarray, q: np.ndarray, dx: float = 1.0, dy: float = 1.0,
                      mirror: bool = True) -> np.ndarray:
    """Least-squares height from gradients; mean height is set to 0.

    Parameters
    ----------
    p, q:
        Gradients along columns (x) and rows (y), same shape, no NaNs.
    dx, dy:
        Pixel pitch (same length unit as the returned height per unit slope).
    mirror:
        Use symmetric extension (recommended).
    """
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    if not (np.isfinite(p).all() and np.isfinite(q).all()):
        raise ValueError("gradients must be finite; fill NaNs first")
    H, W = p.shape
    if mirror:
        p, q = _extend(p, q)
    h, w = p.shape
    wx = 2 * np.pi * np.fft.fftfreq(w, d=dx)
    wy = 2 * np.pi * np.fft.fftfreq(h, d=dy)
    WX, WY = np.meshgrid(wx, wy)
    # discrete-derivative-consistent frequencies (central differences)
    sx = np.sin(WX * dx) / dx
    sy = np.sin(WY * dy) / dy
    P, Q = np.fft.fft2(p), np.fft.fft2(q)
    den = sx ** 2 + sy ** 2
    # DC and Nyquist (sin(π)≈1e-16) are undetermined by central differences:
    # set them to 0 explicitly instead of dividing by ~0.
    bad = den < 1e-9 * den.max()
    den[bad] = 1.0
    Z = (-1j * sx * P - 1j * sy * Q) / den
    Z[bad] = 0.0
    z = np.real(np.fft.ifft2(Z))[:H, :W]
    return (z - z.mean()).astype(np.float32)


def remove_plane(z: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Subtract the least-squares plane fitted on ``mask`` (default: finite)."""
    z = np.asarray(z, np.float64)
    m = np.isfinite(z) if mask is None else (mask & np.isfinite(z))
    yy, xx = np.indices(z.shape)
    A = np.c_[np.ones(m.sum()), xx[m], yy[m]]
    c, *_ = np.linalg.lstsq(A, z[m], rcond=None)
    return (z - (c[0] + c[1] * xx + c[2] * yy)).astype(np.float32)
