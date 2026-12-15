"""Calibrate BSD difference signals to physical slopes using AFM.

Model (6 parameters, fitted in the AFM overlap only):

    [∂z/∂x, ∂z/∂y]ᵀ = G · [Dx, Dy]ᵀ + c

Fitting is robust (Huber IRLS) and its uncertainty comes from a spatial
block bootstrap, because neighbouring pixels are strongly correlated and a
naive least-squares covariance would be far too optimistic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class SlopeCalibration:
    """Fitted gain matrix ``G`` (2×2), offset ``c`` (2,) and bootstrap draws."""

    G: np.ndarray
    c: np.ndarray
    boot_G: np.ndarray            # (B, 2, 2)
    boot_c: np.ndarray            # (B, 2)
    n_pixels: int
    r2: tuple[float, float]       # explained variance of AFM slopes (x, y)
    info: dict = field(default_factory=dict)

    def apply(self, dx: np.ndarray, dy: np.ndarray, G: np.ndarray | None = None,
              c: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Calibrated slopes ``(p, q)`` from difference signals."""
        G = self.G if G is None else G
        c = self.c if c is None else c
        return (G[0, 0] * dx + G[0, 1] * dy + c[0]).astype(np.float32), \
               (G[1, 0] * dx + G[1, 1] * dy + c[1]).astype(np.float32)

    def to_dict(self) -> dict:
        return {"G": self.G.tolist(), "c": self.c.tolist(),
                "G_std_boot": self.boot_G.std(0).tolist(), "c_std_boot": self.boot_c.std(0).tolist(),
                "n_pixels": self.n_pixels, "r2_xy": list(self.r2), **self.info}


def smooth(a: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian smoothing (no-op for sigma ≤ 0)."""
    return a if sigma_px <= 0 else cv2.GaussianBlur(np.asarray(a, np.float32), (0, 0), sigma_px)


def afm_slopes(z: np.ndarray, dx_um: float, dy_um: float, sigma_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Gradients (µm/µm) of an AFM height map on the reference grid."""
    zf = np.where(np.isfinite(z), z, np.nanmedian(z)).astype(np.float32)
    zs = smooth(zf, sigma_px)
    gy, gx = np.gradient(zs, dy_um, dx_um)
    return gx.astype(np.float32), gy.astype(np.float32)


def _huber_lstsq(X: np.ndarray, y: np.ndarray, k: float = 1.345, iters: int = 20) -> np.ndarray:
    w = np.ones(len(y))
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iters):
        r = y - X @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        u = np.abs(r) / (k * s)
        w = np.where(u <= 1, 1.0, 1.0 / u)
        sw = np.sqrt(w)
        nb = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        if np.allclose(nb, beta, rtol=1e-6, atol=1e-9):
            beta = nb
            break
        beta = nb
    return beta


def fit_slope_calibration(dx: np.ndarray, dy: np.ndarray, gx: np.ndarray, gy: np.ndarray,
                          mask: np.ndarray, n_boot: int = 200, block_px: int = 64, seed: int = 0,
                          max_pixels: int = 200_000) -> SlopeCalibration:
    """Fit ``[gx, gy] = G·[dx, dy] + c`` on ``mask`` with block-bootstrap errors."""
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(mask.ravel())
    if idx.size < 500:
        raise ValueError(f"only {idx.size} overlap pixels: cannot calibrate")
    if idx.size > max_pixels:
        idx = np.sort(rng.choice(idx, max_pixels, replace=False))
    X = np.c_[dx.ravel()[idx], dy.ravel()[idx], np.ones(idx.size)]
    Yx, Yy = gx.ravel()[idx], gy.ravel()[idx]
    bx, by = _huber_lstsq(X, Yx), _huber_lstsq(X, Yy)
    G = np.array([[bx[0], bx[1]], [by[0], by[1]]])
    c = np.array([bx[2], by[2]])

    def r2(y, yhat):
        return float(1 - np.var(y - yhat) / max(np.var(y), 1e-30))

    # block bootstrap: resample spatial blocks with replacement
    rows, cols = np.unravel_index(idx, mask.shape)
    blk = (rows // block_px) * (mask.shape[1] // block_px + 1) + cols // block_px
    ub, inv = np.unique(blk, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ub))]
    bG, bc = [], []
    for _ in range(n_boot):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(ub), len(ub))])
        Xb = X[pick]
        sx = np.linalg.lstsq(Xb, Yx[pick], rcond=None)[0]
        sy = np.linalg.lstsq(Xb, Yy[pick], rcond=None)[0]
        bG.append([[sx[0], sx[1]], [sy[0], sy[1]]])
        bc.append([sx[2], sy[2]])
    return SlopeCalibration(G, c, np.array(bG), np.array(bc), int(idx.size),
                            (r2(Yx, X @ bx), r2(Yy, X @ by)),
                            {"n_blocks": int(len(ub)), "block_px": block_px})


def fit_height_calibration(basis: list[np.ndarray], z_ref: np.ndarray, mask: np.ndarray,
                           n_boot: int = 200, block_px: int = 64, seed: int = 0,
                           max_pixels: int = 200_000) -> SlopeCalibration:
    """Fit ``G`` in the *height* domain ("integrate, then calibrate").

    Because integration is linear, the height produced by slopes
    ``p = G00·Dx + G01·Dy``, ``q = G10·Dx + G11·Dy`` is
    ``z = G00·B0 + G01·B1 + G10·B2 + G11·B3`` with basis heights
    ``B0 = I(Dx, 0)``, ``B1 = I(Dy, 0)``, ``B2 = I(0, Dx)``, ``B3 = I(0, Dy)``.
    We fit those four gains plus a plane (slope offsets ``c`` integrate to a
    plane) against the reference height. Integration averages detector noise,
    so this avoids the regression dilution (gain shrinkage) of fitting noisy
    per-pixel slopes. Uncertainty: spatial block bootstrap.
    """
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero((mask & np.isfinite(z_ref)).ravel())
    if idx.size < 500:
        raise ValueError(f"only {idx.size} overlap pixels: cannot calibrate")
    if idx.size > max_pixels:
        idx = np.sort(rng.choice(idx, max_pixels, replace=False))
    rows, cols = np.unravel_index(idx, mask.shape)
    X = np.c_[tuple(b.ravel()[idx] for b in basis) + (np.ones(idx.size), cols / mask.shape[1], rows / mask.shape[0])]
    y = z_ref.ravel()[idx]
    beta = _huber_lstsq(X, y)
    G = beta[:4].reshape(2, 2)
    blk = (rows // block_px) * (mask.shape[1] // block_px + 1) + cols // block_px
    ub, inv = np.unique(blk, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ub))]
    bG = []
    for _ in range(n_boot):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(ub), len(ub))])
        bG.append(np.linalg.lstsq(X[pick], y[pick], rcond=None)[0][:4].reshape(2, 2))
    r2 = float(1 - np.var(y - X @ beta) / max(np.var(y), 1e-30))
    return SlopeCalibration(G, np.zeros(2), np.array(bG), np.zeros((n_boot, 2)), int(idx.size), (r2, r2),
                            {"domain": "height", "n_blocks": int(len(ub)), "block_px": block_px,
                             "plane_coef": beta[4:].tolist()})
