"""Pixel-space transforms, frame grouping, warping and (de)serialisation.

Convention: every transform is a 3×3 homogeneous matrix ``T`` mapping
*moving* pixel coordinates ``(col, row, 1)`` to *reference* pixel coordinates.
Warping a moving channel onto the reference grid uses ``T⁻¹``.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..loaders.channel import Channel, Field


@dataclass
class FrameGroup:
    """Channels recorded in the same scan frame (identical extent and shape)."""

    name: str
    keys: list[str]
    extent_um: tuple[float, float, float, float]
    shape: tuple[int, int]
    modalities: list[str]


def frame_groups(fld: Field, tol_um: float = 1e-3) -> list[FrameGroup]:
    """Group a field's channels by stored scan frame.

    The group containing the field's reference channel is returned first.
    Group names are built from the modalities they contain (e.g. ``AFM``).
    """
    groups: list[FrameGroup] = []
    for k in sorted(fld.channels):
        c = fld.channels[k]
        for g in groups:
            if g.shape == c.shape and np.allclose(g.extent_um, c.extent_um, atol=tol_um):
                g.keys.append(k)
                if c.modality not in g.modalities:
                    g.modalities.append(c.modality)
                break
        else:
            groups.append(FrameGroup("", [k], tuple(c.extent_um), c.shape, [c.modality]))
    for g in groups:
        m = g.modalities
        if fld.reference in g.keys:
            g.name = "REF"
        elif "EDS_MAP" in m:
            g.name = "EDS"
        elif any(x.startswith("FIRE") for x in m) or any(fld[k].attrs.get("source") == "fire" for k in g.keys):
            g.name = "FIRE"
        elif "AFM_HEIGHT" in m or "AFM_PHASE" in m:
            g.name = "AFM"
        else:
            g.name = "+".join(sorted(m))
    # disambiguate duplicates (e.g. two SE frames at different kV)
    seen: dict[str, int] = {}
    for g in groups:
        if g.name in seen:
            seen[g.name] += 1
            g.name = f"{g.name}_{seen[g.name]}"
        else:
            seen[g.name] = 0
    groups.sort(key=lambda g: g.name != "REF")
    return groups


def metadata_transform(moving: Channel, reference: Channel) -> np.ndarray:
    """Moving-pixel → reference-pixel transform implied by stage coordinates."""
    return reference.world_to_pixel_matrix() @ moving.pixel_to_world_matrix()


def scale_matrix(sx: float, sy: float | None = None) -> np.ndarray:
    """Homogeneous scaling about the pixel-grid origin (pixel centres)."""
    sy = sx if sy is None else sy
    # pixel centres: x_out + 0.5 = (x_in + 0.5) * s
    return np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1.0]])


def warp_to_reference(img: np.ndarray, T: np.ndarray, out_shape: tuple[int, int],
                      order: int = 1) -> np.ndarray:
    """Resample a moving image onto the reference grid using ``T`` (mov→ref).

    Pixels outside the moving field are NaN. ``order`` 0 = nearest, 1 = linear.
    """
    a = np.asarray(img, dtype=np.float32)
    nan = ~np.isfinite(a)
    src = np.where(nan, 0, a).astype(np.float32)
    Tinv = np.linalg.inv(T)[:2]
    interp = cv2.INTER_NEAREST if order == 0 else cv2.INTER_LINEAR
    flags = interp | cv2.WARP_INVERSE_MAP
    h, w = out_shape
    # warpAffine with WARP_INVERSE_MAP expects dst->src, which is Tinv
    out = cv2.warpAffine(src, Tinv.astype(np.float64), (w, h), flags=flags,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    valid = cv2.warpAffine((~nan).astype(np.float32), Tinv.astype(np.float64), (w, h), flags=flags,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out[valid < 0.999] = np.nan
    return out


def decompose(T: np.ndarray) -> dict[str, float]:
    """Translation, rotation (deg), scales and shear of a 2-D affine matrix."""
    A = T[:2, :2]
    sx = float(np.hypot(A[0, 0], A[1, 0]))
    rot = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
    shear = float((A[0, 0] * A[0, 1] + A[1, 0] * A[1, 1]) / max(sx, 1e-12))
    sy = float(np.linalg.det(A) / max(sx, 1e-12))
    return {"tx": float(T[0, 2]), "ty": float(T[1, 2]), "rotation_deg": rot,
            "scale_x": sx, "scale_y": sy, "shear": shear}


@dataclass
class PairResult:
    """Registration result for one moving frame group against the reference."""

    sample: str
    field: str
    group: str
    moving_keys: list[str]
    reference_key: str
    T_metadata: list[list[float]]
    T_final: list[list[float]]
    method: str
    status: str = "registered"  # or "nominal" (stage coordinates only)
    proxies: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    drift: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def T(self) -> np.ndarray:
        """Final moving→reference pixel transform as a 3×3 array."""
        return np.asarray(self.T_final, dtype=np.float64)


def save_results(results: list[PairResult], path: str | Path, extra: dict | None = None) -> Path:
    """Write registration results to JSON (the shareable, deterministic record)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"convention": "T maps moving pixel (col,row,1) to reference pixel (col,row,1); "
                             "pixel centres at integer coordinates; row 0 = top.",
               **(extra or {}),
               "pairs": [asdict(r) for r in results]}
    path.write_text(json.dumps(payload, indent=2, default=float))
    return path


def load_results(path: str | Path) -> dict[str, PairResult]:
    """Read a file written by :func:`save_results`, keyed by group name."""
    d = json.loads(Path(path).read_text())
    return {p["group"]: PairResult(**p) for p in d["pairs"]}
