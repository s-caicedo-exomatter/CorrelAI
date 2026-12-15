"""Composition and slope signals from four BSD quadrants.

Physics (first order): the backscattered-electron yield sets the *total*
signal (composition, Z contrast), while surface tilt redistributes the
emission between opposite detector segments. Normalising the difference by
the sum cancels the composition dependence to first order:

    Dx = ((NE + SE) - (NW + SW)) / S,   Dy = ((NE + NW) - (SE + SW)) / S,
    S  = NE + NW + SE + SW

``tan(slope) ≈ G · D`` for small slopes. The 2×2 gain matrix ``G`` (absorbing
detector gains, sign and any rotation between detector axes and scan axes)
is not known a priori and is calibrated against AFM in the overlap.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..loaders.channel import Field

QUADS = ("NE", "NW", "SE", "SW")


@dataclass
class QuadrantSignals:
    """Quadrant images and the derived composition / difference signals."""

    quads: dict[str, np.ndarray]
    total: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    valid: np.ndarray
    keys: dict[str, str]


def _fill(a: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid pixels by nearest valid row/column propagation."""
    out = a.copy()
    if valid.all():
        return out
    rows = np.where(valid.any(1))[0]
    for r in range(a.shape[0]):
        if not valid[r].any():
            src = rows[np.argmin(np.abs(rows - r))]
            out[r] = out[src]
    bad = ~np.isfinite(out)
    if bad.any():
        out[bad] = np.nanmedian(out)
    return out


def quadrant_signals(fld: Field) -> QuadrantSignals:
    """Collect NE/NW/SE/SW from a field and compute S, Dx, Dy.

    Invalid pixels (NaN rows at the top of the frame) are filled for the
    numerics and reported in ``valid``.
    """
    chans = {c.attrs["quadrant"]: c for c in fld.by_modality("BSD_Q")}
    missing = [q for q in QUADS if q not in chans]
    if missing:
        raise ValueError(f"{fld.sample}/{fld.name}: missing BSD quadrants {missing}")
    raw = {q: np.asarray(chans[q].data, np.float32) for q in QUADS}
    valid = np.logical_and.reduce([np.isfinite(raw[q]) for q in QUADS])
    quads = {q: _fill(raw[q], valid) for q in QUADS}
    S = sum(quads[q] for q in QUADS)
    dx = ((quads["NE"] + quads["SE"]) - (quads["NW"] + quads["SW"])) / S
    dy = ((quads["NE"] + quads["NW"]) - (quads["SE"] + quads["SW"])) / S
    return QuadrantSignals(quads, S, dx.astype(np.float32), dy.astype(np.float32), valid,
                           {q: chans[q].key for q in QUADS})
