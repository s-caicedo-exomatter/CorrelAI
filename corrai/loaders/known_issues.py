"""Data-package issues found during inspection, applied explicitly by the loader.

Every entry is evidence-backed (see ``evidence``) and every applied action is
recorded in the channel's ``notes`` so it shows up in reports. Pass
``apply_known_issues=False`` to :func:`corrai.loaders.load_sample` to load the
files exactly as shipped.
"""
from __future__ import annotations

KNOWN_ISSUES: list[dict] = [
    {
        "sample": "brass",
        "files": ["composition_raw.tif", "height_shape_from_shading_raw.tif"],
        "action": "skip",
        "issue": "Array is entirely NaN in the export; only the *_processed versions carry data.",
        "evidence": "nan count = 1,000,000 of 1,000,000 pixels.",
    },
    {
        "sample": "wire",
        "files": ["afm_topography_retrace_60um_500px.tif"],
        "action": "override_extent",
        # Frame extent of the AFM source frame (Region 3, Frame 9) quoted in
        # SuperConductingWire10.fsexp: .../8_Region_8/ResultFrames/26_Frame_0_Channel_0/
        # CorrelationSources/Source_0 FRAME_INFO.
        "extent_um": (-10.568705505084736, 9.431294494915264, -29.73061585447637, -9.730615854476369),
        "issue": (
            "Labelled 60 µm, but it is the region-8 'Correlated AFM EDS 1' result frame whose AFM "
            "source is the 20 µm scan (Region 3, Frame 9). The 60 µm is the correlation container's "
            "extent, not the AFM's. Extent overridden to the 20 µm source frame."
        ),
        "evidence": (
            "NCC=0.89 at zero shift vs afm_topography_retrace_20um_500px; fsexp CorrelationSources/"
            "Source_0 retrace is byte-identical to Region 3 Frame 9 retrace; Source_0 xStart..xEnd = "
            "-10.57..9.43 µm."
        ),
    },
    {
        "sample": "brass",
        "files": ["afm_height_*"],
        "action": "note",
        "issue": (
            "Nominal AFM vs SEM stage coordinates disagree by ≈(8.4, -5.5) µm with the provider's "
            "feature anchor (cross_modal_registration.json). Do not trust coordinate-only overlap "
            "masks for AFM; registration must search a wide range."
        ),
        "evidence": "AFM px (280,70) maps nominally to SEM px (57.7,466.5); provider anchor is (360,270).",
    },
    {
        "sample": "wire",
        "files": ["afm_*_20um_500px.tif", "afm_topography_retrace_60um_500px.tif"],
        "action": "note",
        "issue": "Stage coordinates place the 20 µm AFM ≈19.5 µm away from its true position in the 60 µm SE "
                 "(centre shift (-5.1, -18.9) µm, rotation -2.5°). Registration uses a wide nested search (22 µm, "
                 "min_overlap 0.9, scripts/run_registration.py); the manual landmark (scratch at SE (25, 24) µm, "
                 "inactive example in config/landmarks.json) gives the same position within ~0.1 µm.",
        "evidence": "AFM height vs EDS Nb: r = -0.03 at the stage position, +0.63 after registration.",
    },
    {
        "sample": "*",
        "files": ["height_shape_from_shading_processed.tif", "bsd_height_shape_from_shading.tif",
                  "bsd_height_broad.tif"],
        "action": "note",
        "issue": "Instrument shape-from-shading height passed an 'Auto Adjust' step (alpha=-0.4) and is "
                 "offset to min=0: good shape, unreliable absolute scale. Use "
                 "corrai.height_from_bsd.sfs_calibration.calibrate_sfs to rescale it with AFM.",
        "evidence": "pipeline_string in the sidecar (Shape From Shading Height -> Auto Adjust); stored min = 0.",
    },
    {
        "sample": "*",
        "files": ["eds_*element_map*", "element_map_*", "eds_*um_1000px.tif"],
        "action": "note",
        "issue": "EDS element maps are stored instrument values, not concentrations (brass ~1e-5 '%', "
        "polymer ~1e-7, wire clipped to [0,1]). Prefer maps recomputed from the spectral cube where available.",
        "evidence": "value ranges in sidecars and arrays.",
    },
]


def issues_for(sample: str, filename: str) -> list[dict]:
    """Return the known-issue entries matching a sample and file name."""
    from fnmatch import fnmatch

    out = []
    for it in KNOWN_ISSUES:
        if it["sample"] not in (sample, "*"):
            continue
        if any(fnmatch(filename, pat) for pat in it["files"]):
            out.append(it)
    return out
