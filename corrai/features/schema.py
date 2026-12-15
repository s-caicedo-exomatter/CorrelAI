"""Common feature record shared by the topography and composition modules.

Every detector (relief here, composition on Sebastian's side) returns
:class:`Feature` objects on a known grid, so ranking, querying and
measurement planning work on both. Keep fields JSON-serialisable.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class Grid:
    """Pixel grid of a feature map: shape, pitch and stage origin (µm)."""

    shape: tuple[int, int]
    pitch_um: tuple[float, float]            # (dy, dx)
    origin_um: tuple[float, float]           # world (x, y) of the centre of pixel (0, 0)
    name: str = ""
    registration_status: str = "registered"  # or "nominal" when positions rely on stage coords only

    def to_world(self, row: float, col: float) -> tuple[float, float]:
        """Pixel ``(row, col)`` → world ``(x, y)`` in µm."""
        return (self.origin_um[0] + col * self.pitch_um[1], self.origin_um[1] + row * self.pitch_um[0])


@dataclass
class Feature:
    """One detected feature.

    ``evidence`` maps a channel name to what that channel says about the
    feature (value + short verdict), e.g.
    ``{"height_sfs": {"relief_nm": -180, "snr": 6.2, "verdict": "pit"}}``.
    """

    id: str
    kind: str                                  # pit | protrusion | groove | ridge | phase | ...
    source: str                                # "topography" | "composition" | ...
    centroid_px: tuple[float, float]           # (row, col) on the grid
    centroid_um: tuple[float, float]           # world (x, y)
    bbox_px: tuple[int, int, int, int]         # (row0, col0, row1, col1), exclusive end
    area_um2: float
    properties: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    confidence: float = 0.0                    # 0..1, how sure we are the feature is real
    score: float = 0.0                         # ranking score (salience × confidence)
    recommendations: list[dict[str, Any]] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        def clean(v):
            if isinstance(v, (np.floating, np.integer)):
                return v.item()
            if isinstance(v, dict):
                return {k: clean(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [clean(x) for x in v]
            return v
        return clean(asdict(self))
