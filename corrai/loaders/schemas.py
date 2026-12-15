"""Parse the three JSON sidecar schemas shipped with the FusionScope exports.

The three sample packages use different sidecar layouts:

* **brass** – ``frame_info`` / ``frame_attributes.FRAME_INFO`` with
  ``xStart/xEnd/yStart/yEnd`` and a ``region_info`` block;
* **polymer** – ``source_frame_info`` / ``source_region_info`` with the same
  frame keys;
* **wire** – a flat schema with ``region_origin_x_um``, ``scan_width_um`` ...

Every parser returns a :class:`Geometry` so the rest of the code never needs to
know which schema a file used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Geometry:
    """Normalised scan geometry and acquisition info from one sidecar."""

    extent_um: tuple[float, float, float, float]  # x_first, x_last, y_first, y_last
    shape_yx: tuple[int, int] | None
    units: str
    kV: float | None
    rotation_deg: float
    correlated_flag: bool | None
    region_name: str | None
    schema: str


def normalise_units(u: Any) -> str:
    """Map the many unit spellings found in the sidecars to short tokens.

    >>> normalise_units("µm"), normalise_units("um"), normalise_units("")
    ('um', 'um', 'a.u.')
    """
    if u is None:
        return "a.u."
    s = str(u).strip()
    low = s.lower()
    if low in ("", "none", "a.u.") or low.startswith("instrument signal") or low.startswith("a.u."):
        return "a.u."
    if low in ("um", "µm", "μm"):
        return "um"
    if low.startswith("%"):
        return "% (stored, uncalibrated)"
    if low.startswith("inherited"):
        return "inherited"
    return s.replace("µ", "u").replace("μ", "u")


def _frame_geometry(fi: dict, ri: dict | None, units: Any, schema: str) -> Geometry:
    raw = fi.get("meta_data_raw_0") or {}
    nx = fi.get("samplesPerLine")
    ny = fi.get("num_lines")
    shape = (int(ny), int(nx)) if isinstance(nx, int) and nx > 0 and isinstance(ny, int) and ny > 0 else None
    if units in (None, "") and raw.get("datachannel_units"):
        units = raw.get("datachannel_units")
    return Geometry(
        extent_um=(float(fi["xStart"]), float(fi["xEnd"]), float(fi["yStart"]), float(fi["yEnd"])),
        shape_yx=shape,
        units=normalise_units(units),
        kV=(float(raw["beamVoltage"]) / 1000.0) if raw.get("beamVoltage") else None,
        rotation_deg=float((ri or {}).get("rotationAngle", fi.get("rotation", 0.0)) or 0.0),
        correlated_flag=(ri or {}).get("regionIsCorrelated"),
        region_name=(ri or {}).get("regionName"),
        schema=schema,
    )


def parse_geometry(meta: dict) -> Geometry | None:
    """Return the :class:`Geometry` encoded in a sidecar, or ``None``.

    ``None`` means the sidecar describes a derived product (resampled map,
    overlap mask) that carries no scan frame of its own.
    """
    # brass schema
    fi = meta.get("frame_info") or (meta.get("frame_attributes") or {}).get("FRAME_INFO")
    if isinstance(fi, dict) and "xStart" in fi:
        return _frame_geometry(fi, meta.get("region_info"), meta.get("units"), "brass")
    # polymer schema
    fi = meta.get("source_frame_info")
    if isinstance(fi, dict) and "xStart" in fi:
        return _frame_geometry(fi, meta.get("source_region_info"), meta.get("units"), "polymer")
    # wire schema
    if "scan_width_um" in meta and "region_origin_x_um" in meta:
        x0 = float(meta["region_origin_x_um"])
        y0 = float(meta["region_origin_y_um"])
        w = float(meta["scan_width_um"])
        h = float(meta["scan_height_um"])
        return Geometry(
            extent_um=(x0, x0 + w, y0, y0 + h),
            shape_yx=tuple(meta["shape_yx_pixels"]),  # type: ignore[arg-type]
            units=normalise_units(meta.get("signal_units")),
            kV=None,
            rotation_deg=float(meta.get("region_rotation_angle") or 0.0),
            correlated_flag=meta.get("region_is_correlated_flag"),
            region_name=meta.get("region_name"),
            schema="wire",
        )
    return None
