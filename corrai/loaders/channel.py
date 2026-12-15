"""Core data structures shared by every CorrAI module.

A :class:`Channel` is one 2-D image (SE, a BSD quadrant, AFM height, an EDS
element map, ...) together with the geometry needed to place it in the stage
("world") coordinate system. A :class:`Field` groups the channels acquired in
one scan region / experiment and names the reference channel (SE) used for
registration. A :class:`Sample` groups the fields of one specimen.

Geometry convention: ``extent_um = (x0, x1, y0, y1)`` are the *edges* of the
scanned field in stage ("world") µm, as stored in the sidecars
(``xStart..xEnd`` equals the region width). With ``n`` pixels the pitch is
``(x1 - x0) / n`` and pixel ``i`` is centred at ``x0 + (i + 0.5) * pitch``.
This reproduces the provider's stated EDS pitch (40 µm / 90 px = 0.444 µm);
the provider's own masks use a first/last-centre convention, which differs by
< 0.5 px. Rows increase with world y; registration verifies the result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Canonical modality names. Keep this list short and stable: other modules
# branch on these strings.
MODALITIES = (
    "SE",          # secondary-electron image
    "BSD_Q",       # one backscattered-electron quadrant (attr `quadrant`)
    "BSD_COMP",    # instrument BSD composition reconstruction (quadrant sum)
    "BSD_HEIGHT",  # instrument BSD shape-from-shading height
    "AFM_HEIGHT",  # AFM topography (also FIRE-mode topography, see `source`)
    "AFM_PHASE",   # AFM phase
    "FIRE_STIFFNESS",
    "FIRE_ADHESION",
    "FIRE_ERROR",
    "EDS_MAP",     # element map (attr `element`)
)


@dataclass
class Channel:
    """One 2-D image plus its units and stage geometry.

    Attributes
    ----------
    key:
        Unique name inside its field (the file stem, e.g. ``"bsd_NE"``).
    sample, field:
        Names of the owning sample and field.
    modality:
        One of :data:`MODALITIES`.
    data:
        ``float32`` array of shape ``(ny, nx)``, row 0 at the top (UL origin),
        values exactly as stored (no rescaling). NaN marks invalid pixels.
    units:
        Normalised unit string (``"um"``, ``"nN"``, ``"a.u."``, ...).
    extent_um:
        ``(x0, x1, y0, y1)``: world µm of the field edges (see module doc).
    path:
        Source file of the array.
    meta:
        The full, unmodified JSON sidecar.
    attrs:
        Small normalised extras: ``quadrant``, ``element``, ``direction``
        (trace/retrace), ``processing`` (raw/processed/acquired), ``kV``,
        ``source`` (e.g. ``"fire"``).
    notes:
        Human-readable warnings attached by the loader (known issues,
        overrides). Always surface these in reports.
    """

    key: str
    sample: str
    field: str
    modality: str
    data: np.ndarray
    units: str
    extent_um: tuple[float, float, float, float]
    path: Path
    meta: dict[str, Any] = field(default_factory=dict, repr=False)
    attrs: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ geometry
    @property
    def shape(self) -> tuple[int, int]:
        """Array shape ``(ny, nx)``."""
        return tuple(self.data.shape)  # type: ignore[return-value]

    @property
    def pixel_size_um(self) -> tuple[float, float]:
        """Pixel pitch ``(dy, dx)`` in µm (signed: negative if axis is flipped)."""
        x0, x1, y0, y1 = self.extent_um
        ny, nx = self.shape
        return ((y1 - y0) / ny, (x1 - x0) / nx)

    @property
    def size_um(self) -> tuple[float, float]:
        """Physical field size ``(height, width)`` in µm."""
        x0, x1, y0, y1 = self.extent_um
        return (abs(y1 - y0), abs(x1 - x0))

    def pixel_to_world_matrix(self) -> np.ndarray:
        """3×3 matrix ``M`` with ``[x, y, 1]ᵀ = M @ [col, row, 1]ᵀ`` (µm)."""
        x0, _, y0, _ = self.extent_um
        dy, dx = self.pixel_size_um
        # pixel centre convention: col 0 -> x0 + dx/2
        return np.array([[dx, 0.0, x0 + 0.5 * dx], [0.0, dy, y0 + 0.5 * dy], [0.0, 0.0, 1.0]])

    def world_to_pixel_matrix(self) -> np.ndarray:
        """Inverse of :meth:`pixel_to_world_matrix`."""
        return np.linalg.inv(self.pixel_to_world_matrix())

    def world_to_pixel(self, x: np.ndarray | float, y: np.ndarray | float):
        """Convert world µm to fractional ``(col, row)``."""
        m = self.world_to_pixel_matrix()
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        return m[0, 0] * x + m[0, 2], m[1, 1] * y + m[1, 2]

    def valid_mask(self) -> np.ndarray:
        """Boolean mask of finite pixels."""
        return np.isfinite(self.data)

    def summary(self) -> dict[str, Any]:
        """Compact JSON-serialisable description (for reports and logs)."""
        d = np.asarray(self.data, dtype=np.float64)
        finite = np.isfinite(d)
        dy, dx = self.pixel_size_um
        return {
            "key": self.key,
            "modality": self.modality,
            "shape_yx": list(self.shape),
            "units": self.units,
            "pixel_size_um_yx": [round(dy, 6), round(dx, 6)],
            "size_um_yx": [round(v, 4) for v in self.size_um],
            "extent_um": [round(v, 4) for v in self.extent_um],
            "nan_fraction": round(1.0 - finite.mean(), 6),
            "min": float(np.nanmin(d)) if finite.any() else None,
            "max": float(np.nanmax(d)) if finite.any() else None,
            "attrs": self.attrs,
            "notes": self.notes,
        }


@dataclass
class SpectralCube:
    """EDS spectrum image: counts per pixel per energy bin.

    ``counts`` has shape ``(ny, nx, n_energy)`` and is memory-mapped, so
    loading is cheap; slice it rather than calling ``np.asarray`` on it whole.
    """

    key: str
    counts: np.ndarray
    energy_eV: np.ndarray
    extent_um: tuple[float, float, float, float]
    live_time_s: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict, repr=False)
    notes: list[str] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        """Spatial shape ``(ny, nx)``."""
        return tuple(self.counts.shape[:2])  # type: ignore[return-value]

    def window_map(self, lo_eV: float, hi_eV: float, background: bool = True) -> np.ndarray:
        """Integrated counts in ``[lo_eV, hi_eV]`` per pixel.

        With ``background=True`` a linear continuum estimated from two side
        windows of equal width is subtracted (simple, transparent, and good
        enough for well-separated K lines such as Cu Kα / Zn Kα).
        """
        e = self.energy_eV
        w = hi_eV - lo_eV
        sel = (e >= lo_eV) & (e <= hi_eV)
        peak = np.asarray(self.counts[:, :, sel], dtype=np.float64).sum(-1)
        if not background:
            return peak
        left = (e >= lo_eV - w) & (e < lo_eV)
        right = (e > hi_eV) & (e <= hi_eV + w)
        bl = np.asarray(self.counts[:, :, left], dtype=np.float64).mean(-1)
        br = np.asarray(self.counts[:, :, right], dtype=np.float64).mean(-1)
        return peak - 0.5 * (bl + br) * sel.sum()

    def total_counts(self) -> np.ndarray:
        """Total counts per pixel (useful as a registration proxy)."""
        return np.asarray(self.counts, dtype=np.float64).sum(-1)


@dataclass
class Field:
    """Channels sharing one scan region (one experiment) of a sample."""

    name: str
    sample: str
    reference: str | None
    channels: dict[str, Channel] = field(default_factory=dict)
    cubes: dict[str, SpectralCube] = field(default_factory=dict)
    derived: dict[str, Path] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def by_modality(self, modality: str) -> list[Channel]:
        """All channels of the given modality, in key order."""
        return [c for k, c in sorted(self.channels.items()) if c.modality == modality]

    def __getitem__(self, key: str) -> Channel:
        return self.channels[key]

    def __contains__(self, key: str) -> bool:
        return key in self.channels


@dataclass
class Sample:
    """All fields of one specimen."""

    name: str
    root: Path
    fields: dict[str, Field] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict, repr=False)
    notes: list[str] = field(default_factory=list)

    def __getitem__(self, name: str) -> Field:
        return self.fields[name]

    def channels(self):
        """Iterate over every channel of every field."""
        for f in self.fields.values():
            yield from f.channels.values()
