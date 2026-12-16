"""One-call relief map from the survey channels only (BSD), for reuse by other modules.

Typical use (composition side): mask topography before segmenting the BSD sum::

    from corrai.loaders.catalog import load_sample
    from corrai.features.survey import survey_relief

    fld = load_sample("Data", "brass").fields["main"]
    r = survey_relief(fld)
    comp = fld.by_modality("BSD_COMP")[0].data
    comp_flat = np.where(r.topo_mask, np.nan, comp)   # composition with relief features masked

No AFM or EDS is used: the height is the instrument's shape-from-shading (raw,
relative units), so ``relief`` is relative too. Use ``relief_sigma`` (robust
noise) to set thresholds rather than absolute nm values.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..height_from_bsd.integrate import remove_plane
from .topography import relief_map


@dataclass
class SurveyRelief:
    """Relief from BSD only, on the field's reference grid (same shape as the BSD channels)."""
    height: np.ndarray        # plane-removed SfS height (relative units, NaN outside data)
    relief: np.ndarray        # height minus robust local background (relative units)
    relief_sigma: float       # robust (MAD) noise of ``relief``
    topo_mask: np.ndarray     # True where |relief| > k·sigma (dilated by ``dilate_px``)
    pitch_um: float
    scale_um: float
    k: float


def survey_relief(fld, scale_um: float = 3.0, k: float = 3.0, dilate_px: int = 2,
                  height_key: str | None = None) -> SurveyRelief:
    """Compute relief and a topography mask from the field's BSD shape-from-shading height.

    Steps: (1) take the instrument SfS height (``BSD_HEIGHT``), (2) remove the
    best-fit plane, (3) subtract a Gaussian background of width ``scale_um``
    estimated iteratively with outliers (|relief| > k·σ) excluded, so deep pits
    do not create fake halos, (4) σ = 1.4826·MAD of the relief, mask = |relief| > k·σ.
    """
    ch = fld[height_key] if height_key else fld.by_modality("BSD_HEIGHT")[0]
    valid = np.isfinite(ch.data)
    pitch = float(np.sqrt(abs(ch.pixel_size_um[0] * ch.pixel_size_um[1])))
    z = remove_plane(np.where(valid, ch.data, 0), valid)
    z = np.where(valid, z, np.nan).astype(np.float32)
    rel = relief_map(np.nan_to_num(z), valid, pitch, scale_um, k)
    f = np.isfinite(rel)
    s = float(1.4826 * np.median(np.abs(rel[f] - np.median(rel[f]))))
    m = f & (np.abs(np.nan_to_num(rel)) > k * s)
    if dilate_px > 0:
        ker = np.ones((2 * dilate_px + 1,) * 2, np.uint8)
        m = cv2.dilate(m.astype(np.uint8), ker).astype(bool)
    return SurveyRelief(z, rel, s, m, pitch, scale_um, k)
