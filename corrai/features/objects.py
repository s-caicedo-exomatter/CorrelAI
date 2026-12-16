"""Object features from a single survey image (e.g. SE only), via watershed segmentation.

Used when no BSD quadrants exist (the Nb3Sn wire): the SE image is segmented
into objects (filament bundles) and background (matrix) with
:func:`corrai.registration.segment.watershed_segment`, and each object becomes a
:class:`~corrai.features.schema.Feature` of kind ``"object"``. Slower channels
(AFM, EDS) are attached afterwards as evidence only.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.measure import regionprops

from ..registration.segment import watershed_segment
from .schema import Feature, Grid


def detect_objects(img: np.ndarray, grid: Grid, feature_um: float = 1.0, background_um: float = 8.0,
                   min_area_um2: float = 0.5, invert: bool = False, source_label: str = "se") -> tuple[
                       list[Feature], np.ndarray, dict]:
    """Segment ``img`` (on ``grid``) into objects and return ranked features.

    Ranking = area × a crude contrast score; confidence = how clearly the object
    stands out from the Otsu threshold (mean normalised distance above it).
    Returns ``(features, labels_ranked, stats)``; ``labels_ranked`` uses the
    ranking order (feature ``i`` has label ``i``).
    """
    dy, dx = (abs(v) for v in grid.pitch_um)
    pitch = float(np.sqrt(dx * dy))
    seg = watershed_segment(img, pitch, feature_um, background_um, invert=invert)
    px_area = dx * dy
    sm = seg.smoothed
    spread = float(np.std(sm[np.isfinite(sm)])) or 1.0
    feats: list[Feature] = []
    regions = []
    for rp in regionprops(seg.labels):
        area = rp.area * px_area
        if area < min_area_um2:
            continue
        r0, c0, r1, c1 = rp.bbox
        vals = sm[rp.coords[:, 0], rp.coords[:, 1]]
        margin = float((np.mean(vals) - seg.threshold) / spread)
        conf = float(np.clip(1 - np.exp(-max(margin, 0) / 0.5), 0, 1))
        cr, cc = rp.centroid
        f = Feature(id="", kind="object", source=f"survey:{source_label}", centroid_px=(float(cr), float(cc)),
                    centroid_um=grid.to_world(cr, cc), bbox_px=(int(r0), int(c0), int(r1), int(c1)),
                    area_um2=float(area),
                    properties={"eq_diameter_um": float(rp.equivalent_diameter_area * pitch),
                                "eccentricity": float(rp.eccentricity),
                                "solidity": float(rp.solidity), "threshold_margin": margin},
                    evidence={source_label: {"verdict": "segmented object (watershed)",
                                             "threshold_margin": margin}},
                    confidence=conf)
        f.score = area * conf
        feats.append(f)
        regions.append(rp.label)
    order = sorted(range(len(feats)), key=lambda i: -feats[i].score)
    remap = np.zeros(seg.labels.max() + 1, np.int32)
    ranked = []
    for rank, i in enumerate(order, 1):
        feats[i].id = f"{grid.name}-O{rank:03d}"
        remap[regions[i]] = rank
        ranked.append(feats[i])
    labels_ranked = remap[seg.labels]
    stats = {"n_objects": len(ranked), "foreground_fraction": float(seg.foreground.mean()),
             "feature_um": feature_um, "median_eq_diameter_um": float(np.median(
                 [f.properties["eq_diameter_um"] for f in ranked])) if ranked else None}
    return ranked, labels_ranked, stats


def downsample_to(img: np.ndarray, pitch_in: tuple[float, float], pitch_out: float) -> np.ndarray:
    """Area-average an image to a coarser pitch (µm) for segmentation speed."""
    dy, dx = (abs(v) for v in pitch_in)
    shape = (max(int(round(img.shape[1] * dx / pitch_out)), 4), max(int(round(img.shape[0] * dy / pitch_out)), 4))
    a = np.where(np.isfinite(img), img, np.nanmedian(img)).astype(np.float32)
    return cv2.resize(a, shape, interpolation=cv2.INTER_AREA)
