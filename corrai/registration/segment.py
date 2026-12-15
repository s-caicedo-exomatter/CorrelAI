"""Watershed segmentation as a modality-independent registration proxy.

SE and AFM record the same microstructure with unrelated contrast (electron
yield vs height), so their raw intensities correlate poorly. Segmenting each
image into objects (filaments, grains, domains) and their background, and then
correlating the *segmentations*, compares only where things are, not how
bright they are.

Pipeline (:func:`watershed_segment`), all scales in µm so both modalities are
treated alike:

1. high-pass (removes tilt, bow and shading) and robust normalisation;
2. Gaussian smoothing at the feature scale;
3. Otsu threshold -> foreground (objects) vs background (matrix);
4. distance transform of the foreground; its local maxima (at least one
   feature size apart) are the markers;
5. marker-controlled watershed on the inverted distance map, restricted to the
   foreground, which splits touching objects.

:func:`segmentation_proxy` turns the result into a float image for masked NCC:

* ``"ws_mask"`` – smoothed foreground mask. Robust; sign may differ between
  modalities, so search with contrast inversion allowed.
* ``"ws_boundary"`` – smoothed object boundaries (including the watershed
  lines between touching objects). Polarity-free, but sensitive to how many
  objects each modality splits, so usually weaker than ``"ws_mask"``.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.segmentation import find_boundaries, watershed

from . import proxies as P

SEGMENTATION_KINDS = ("ws_mask", "ws_boundary")


@dataclass
class Segmentation:
    """Output of :func:`watershed_segment` (all arrays have the input shape)."""

    smoothed: np.ndarray     # high-passed, normalised, smoothed image that was thresholded
    foreground: np.ndarray   # bool: objects (above the Otsu threshold)
    labels: np.ndarray       # int: 0 = background, 1..n = watershed objects
    threshold: float

    @property
    def n_objects(self) -> int:
        return int(self.labels.max())

    def boundaries(self) -> np.ndarray:
        """Bool map of object outlines, including lines between touching objects."""
        return find_boundaries(self.labels, mode="inner")


def watershed_segment(img: np.ndarray, pitch_um: float, feature_um: float = 0.5,
                      background_um: float = 6.0, invert: bool = False,
                      valid: np.ndarray | None = None) -> Segmentation:
    """Segment an image into objects with a distance-transform watershed.

    Parameters
    ----------
    img:
        2-D image (NaN allowed), ideally already at the working pitch.
    pitch_um:
        Pixel pitch of ``img`` in µm.
    feature_um:
        Smallest feature to keep (smoothing σ = feature/2; markers are at least
        one feature apart). About the radius of the objects to separate.
    background_um:
        σ of the Gaussian high-pass that removes slow background.
    invert:
        Segment dark objects instead of bright ones.
    valid:
        Optional bool mask of usable pixels; invalid pixels are never foreground.
    """
    s = max(feature_um / pitch_um, 1.0)
    a = P.highpass(img, max(background_um / pitch_um, 4.0 * s))
    a = cv2.GaussianBlur(P.robust_normalise(a), (0, 0), 0.5 * s)
    if invert:
        a = -a
    ok = np.isfinite(np.asarray(img, np.float32)) if valid is None else valid & np.isfinite(img)
    thr = float(threshold_otsu(a[ok])) if ok.any() else 0.0
    fg = (a > thr) & ok
    fg = ndi.binary_opening(fg, iterations=1)
    dist = ndi.distance_transform_edt(fg)
    peaks = peak_local_max(dist, min_distance=int(max(2 * s, 3)), labels=ndi.label(fg)[0],
                           exclude_border=False)
    markers = np.zeros(a.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = watershed(-dist, markers, mask=fg)
    return Segmentation(smoothed=a, foreground=fg, labels=labels, threshold=thr)


def segmentation_proxy(img: np.ndarray, kind: str, pitch_um: float, feature_um: float = 0.5,
                       blur_px: float = 1.5) -> np.ndarray:
    """Float proxy image (zero mean, unit std) from a watershed segmentation.

    ``kind`` is ``"ws_mask"`` or ``"ws_boundary"`` (see module docstring).
    """
    seg = watershed_segment(img, pitch_um, feature_um)
    if kind == "ws_mask":
        b = seg.foreground
    elif kind == "ws_boundary":
        b = seg.boundaries()
    else:
        raise ValueError(f"unknown segmentation proxy kind {kind!r}; use one of {SEGMENTATION_KINDS}")
    return P.robust_normalise(cv2.GaussianBlur(b.astype(np.float32), (0, 0), blur_px))
