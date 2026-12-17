"""The instrument interface the measurement loop talks to.

The loop (``run_pipeline.py`` → :func:`corrai.workflow.simulate.simulate_step`) never touches
data files directly: it asks an :class:`Instrument` to scan a box in **stage** coordinates and
gets back :class:`~corrai.loaders.channel.Channel` objects with their stage extent, exactly what an
automated microscope returns. Registration, aiming with the learned stage offset and validation
then run on whatever came back.

* :class:`ReplayInstrument` replays an existing map: it cuts the box out of the raw map at the
  stage position (the hackathon data stand in for new measurements);
* a real automated instrument (e.g. a Python-controlled AFM, SEM/EDS or STEM) only needs a class
  with the same ``name`` / ``pixel_um`` / ``acquire`` members that drives the instrument and wraps
  the returned image(s) as Channels. See "Beyond the hackathon" in the README.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..loaders.channel import Channel, Field

MIN_CROP_PX = 24          # fewer pixels than this cannot be registered reliably
MIN_INSIDE = 0.5          # fraction of the box that must lie inside the existing scan (the rest is reported)
MIN_FINITE = 0.9          # fraction of finite pixels in the crop


class NotAvailable(Exception):
    """The instrument cannot do this acquisition (``category`` is a short reason for summaries)."""

    def __init__(self, category: str, reason: str):
        super().__init__(reason)
        self.category, self.reason = category, reason


@dataclass
class Acquisition:
    """What an instrument returns: channels with their stage extents, plus optional details."""
    channels: dict[str, Channel]
    meta: dict = field(default_factory=dict)        # e.g. the replay window (ground truth), timings


class Instrument(Protocol):
    """Minimal interface of an instrument the loop can drive."""
    name: str                                        # frame group / instrument name: "AFM", "FIRE", "EDS"

    @property
    def pixel_um(self) -> float:                     # finest pixel the instrument offers
        ...

    def acquire(self, box_um: list[float], pixel_um: float | None = None) -> Acquisition:
        """Scan ``box_um = [x0, y0, w, h]`` (stage µm); raise :class:`NotAvailable` if it can't."""
        ...


def crop_window(mov: Channel, box_um: list[float]) -> tuple[tuple[int, int, int, int], float]:
    """Pixel window ``(r0, r1, c0, c1)`` of a stage-µm box ``[x0, y0, w, h]`` in ``mov``'s own
    stage coordinates, clipped to the map, and the fraction of the box inside the map."""
    x0, y0, w, h = box_um
    cs, rs = mov.world_to_pixel(np.array([x0, x0 + w]), np.array([y0, y0 + h]))
    c_lo, c_hi = sorted(cs + 0.5)          # pixel edges (centres are at integer + 0.5 edges)
    r_lo, r_hi = sorted(rs + 0.5)
    ny, nx = mov.shape
    full = max(c_hi - c_lo, 1e-9) * max(r_hi - r_lo, 1e-9)
    c0, c1 = int(round(max(c_lo, 0))), int(round(min(c_hi, nx)))
    r0, r1 = int(round(max(r_lo, 0))), int(round(min(r_hi, ny)))
    inside = max(c1 - c0, 0) * max(r1 - r0, 0) / full
    return (r0, r1, c0, c1), float(inside)


def crop_channel(ch: Channel, win: tuple[int, int, int, int]) -> Channel:
    """A new Channel holding ``ch`` cut to ``win``, with the matching stage extent."""
    from dataclasses import replace
    r0, r1, c0, c1 = win
    x0, _, y0, _ = ch.extent_um
    dy, dx = ch.pixel_size_um
    ext = (x0 + c0 * dx, x0 + c1 * dx, y0 + r0 * dy, y0 + r1 * dy)
    return replace(ch, data=np.ascontiguousarray(ch.data[r0:r1, c0:c1]), extent_um=ext,
                   notes=ch.notes + [f"simulated measurement: crop rows {r0}:{r1}, cols {c0}:{c1}"])


class ReplayInstrument:
    """Replays an existing map of a field: an acquisition is the map cut to the box at the stage position."""

    def __init__(self, fld: Field, group: str):
        from ..registration.transforms import frame_groups
        g = next(x for x in frame_groups(fld) if x.name == group)
        self.name, self.keys = group, list(g.keys)
        self._fld = fld
        self._mov = fld[self.keys[0]]

    @property
    def pixel_um(self) -> float:
        return float(abs(self._mov.pixel_size_um[1]))

    def acquire(self, box_um: list[float], pixel_um: float | None = None) -> Acquisition:
        if pixel_um and pixel_um < self.pixel_um * 0.999:
            raise NotAvailable("needs finer pixels", f"needs {pixel_um*1e3:.0f} nm pixels; the existing scan "
                                                     f"has {self.pixel_um*1e3:.0f} nm")
        win, inside = crop_window(self._mov, box_um)
        r0, r1, c0, c1 = win
        if inside < MIN_INSIDE:
            raise NotAvailable("outside the existing scan",
                               f"only {inside:.0%} of the box lies inside the existing {self.name} scan")
        if min(r1 - r0, c1 - c0) < MIN_CROP_PX:
            raise NotAvailable("too few pixels to register",
                               f"crop of {r1 - r0}x{c1 - c0} px is too small to register (< {MIN_CROP_PX} px)")
        crops = {k: crop_channel(self._fld[k], win) for k in self.keys}
        if np.isfinite(crops[self.keys[0]].data).mean() < MIN_FINITE:
            raise NotAvailable("invalid pixels", "crop is mostly invalid pixels")
        return Acquisition(crops, {"window_px": win, "box_fraction": inside})
