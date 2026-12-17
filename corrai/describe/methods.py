"""What each step of the measurement loop does, written once and filled with the parameters of a run.

Every method the loop can use has an entry: its stage (detection, planning, simulation, validation),
the channels it reads, the code that runs it, and a description with ``{placeholders}`` for the
parameters ``scripts/run_pipeline.py`` records. The descriptions say what the code does; they do not
depend on the sample, so a new sample is described with the same entries.
"""
from __future__ import annotations

from typing import Any

METHODS: dict[str, dict[str, Any]] = {
    # ------------------------------------------------------------------ detection (fast channels only)
    "detect.bsd_sfs_relief": {
        "stage": "detection", "inputs": ["BSD_HEIGHT", "BSD_COMP"],
        "code": "corrai.features.topography.detect_relief_features (scripts/run_pipeline.py: survey)",
        "description": "Relief features from the instrument's BSD shape-from-shading height: plane removed, a robust "
                       "{scale_um} µm Gaussian background subtracted, noise σ = 1.4826·MAD ({noise_sigma} height "
                       "units). Regions beyond {k}σ and ≥ {min_area_um2} µm² become pits / protrusions, or grooves / "
                       "ridges when elongated (≥ 4:1, ≥ 2 µm). Confidence = 1 − exp(−SNR/{k}). Each feature gets the "
                       "BSD composition contrast against a ring around it, and a flag when it lies on a composition "
                       "edge (BSD height least reliable there). Heights are in the SfS scale (relative).",
    },
    "detect.bsd_composition": {
        "stage": "detection", "inputs": ["BSD_Q", "BSD_COMP"],
        "code": "corrai.composition.features.build_composition_features (scripts/run_pipeline.py: survey)",
        "description": "Composition features from the BSD quadrants: their sum (composition) and opposite-detector "
                       "differences (relief shading). Objects with contrast in the sum beyond 4σ and no strong "
                       "shading peak (classified compositional by rule) and the regions of an automatic BSD phase "
                       "map (no relief mask, smoothing {phase_smooth_um} µm, up to {k_max} phases; {n_phases} "
                       "found, separation D = {separation_D}) become features. No relief classifier, no AFM or "
                       "EDS.",
    },
    "detect.se_phases": {
        "stage": "detection", "inputs": ["SE"],
        "code": "corrai.composition.features.build_composition_features (corrai.composition.pipeline.se_only_stage)",
        "description": "Used because no field of the sample has a BSD image. Phases from the SE image alone: SE "
                       "area-averaged to {pitch_um} µm, then method '{method}': {method_summary} Result: {n_phases} "
                       "phases (separation D = {separation_D}). Phase regions become features.",
    },
    "detect.se_relief": {
        "stage": "detection", "inputs": ["SE"],
        "code": "corrai.composition.se_relief.se_relief_candidates",
        "description": "SE relief candidates (no BSD height exists): SE brightness smoothed at {smooth_um} µm minus "
                       "the phase-wise local background ({background_um} µm), in robust σ of each phase; spots with "
                       "|z| > {k}, ≥ {min_area_um2} µm² and ≥ {band_um} µm from any phase boundary; the top {top_n} "
                       "by |z|·√area are kept. The kind only says what SE shows (se_dark_spot / se_bright_spot).",
    },
    "detect.se_boundary_steps": {
        "stage": "detection", "inputs": ["SE"],
        "code": "corrai.composition.se_relief.boundary_step_scans",
        "description": "One box per pair of touching SE phases, where both fill the most of a {box_um} µm square "
                       "(each ≥ {min_share:.0%}), after merging phase islands smaller than a quarter of the box.",
    },
    # ------------------------------------------------------------------ planning
    "plan.relief": {
        "stage": "planning", "inputs": [],
        "code": "corrai.features.recommend.recommend",
        "description": "Top {top} relief features: not covered by AFM and confidence ≥ 0.3 → AFM topography scan "
                       "(box around the feature, pixel = width/20 within 0.01–0.05 µm; priority × 1.5 on a "
                       "composition edge). BSD composition contrast |z| > {comp_z} → the confirming measurement for "
                       "the material ({material_rule}).",
    },
    "plan.composition": {
        "stage": "planning", "inputs": [],
        "code": "corrai.composition.features.object_features / phase_features / se_only.se_eds_plan",
        "description": "Composition features: objects within {cluster_um} µm of each other share one EDS map "
                       "(≤ {max_map_um} µm; groups of ≥ {cluster_min} objects or containing one ≥ the EDS resolution "
                       "{eds_resolution_um} µm); isolated small objects get an EDS point spectrum; each pair of "
                       "touching phases gets one EDS map across their boundary ({boundary_box_um} µm box); each "
                       "phase gets one EDS point spectrum at the deepest interior point of its largest region (SE "
                       "phases: the point farthest from any other phase).",
    },
    "plan.se_afm": {
        "stage": "planning", "inputs": [],
        "code": "corrai.composition.se_relief",
        "description": "Each SE relief candidate → AFM topography scan (box ≥ {min_box_um} µm, pixel = width/20 "
                       "within 0.01–0.05 µm). Each SE phase-boundary box → AFM topography scan ({box_um} µm, "
                       "{step_pixel_um} µm pixels) to measure the height step; same box as that pair's EDS map.",
    },
    "plan.combined": {
        "stage": "planning", "inputs": [],
        "code": "scripts/run_features.py: combined_plan; corrai.features.recommend.measurement_plan",
        "description": "Recommendations of all sources in one list: each source's priorities divided by its top "
                       "score; AFM requests merged into squares ≤ {max_scan_um} µm; EDS point spectra inside a "
                       "planned EDS map kept only as representatives of distinct contrast levels; sorted by "
                       "priority. Times: AFM {afm_line_hz} lines/s, EDS {eds_s_per_px} s/pixel.",
    },
    "plan.alignment_scan": {
        "stage": "planning", "inputs": [],
        "code": "corrai.workflow.simulate.alignment_steps",
        "description": "Before the planned scans, each scanning instrument (AFM, FIRE) does one coarse {side_um} µm "
                       "scan at {pixel_um} µm pixels at its current position (the centre of its last scan, in its own "
                       "stage coordinates), only to learn its stage offset: offsets can be larger than the planned "
                       "scans, so a small first scan can land off target with too little structure to register.",
    },
    # ------------------------------------------------------------------ simulation (existing data as new measurements)
    "simulate.crop_register": {
        "stage": "simulation", "inputs": [],
        "code": "corrai.workflow.simulate.simulate_step",
        "description": "The planned box is cut out of the existing map of that instrument at the stage position "
                       "(so the real stage offset is in the crop), then registered to the survey like a new "
                       "measurement. The first scan of each instrument is aimed with stage coordinates; once one is "
                       "registered with confidence (PSR ≥ the weak-peak limit), its stage offset is learned and "
                       "later scans are aimed with it and registered in a ±2 µm window. Ground truth: the "
                       "registration of the full map. A step is not simulable when the box lies outside the "
                       "existing scan, needs finer pixels than it has, or the crop is too small to register.",
    },
    "simulate.eds_point": {
        "stage": "simulation", "inputs": ["EDS_MAP"],
        "code": "corrai.workflow.eds_maps.simulate_point",
        "description": "EDS point spectrum simulated from the exported element maps: the beam goes to the stage "
                       "position (aimed with the learned EDS offset when there is one); the composition is read "
                       "within {radius_um} µm of where it really lands (full-map registration; for maps recorded with the "
                       "survey, exactly where it was aimed).",
    },
    # ------------------------------------------------------------------ validation (scoring a simulated step)
    "validate.afm_relief_sign": {
        "stage": "validation", "inputs": ["AFM_HEIGHT"],
        "code": "scripts/run_pipeline.py: score_afm",
        "description": "The scan's plane is removed (fitted outside the survey features); a member feature covered "
                       "≥ 80 % is confirmed when its mean height minus the rest of the scan has the survey's sign "
                       "(pit/groove down, protrusion/ridge up) and exceeds 2σ/√n_eff (n_eff = pixels/25).",
    },
    "validate.afm_se": {
        "stage": "validation", "inputs": ["AFM_HEIGHT"],
        "code": "scripts/run_pipeline.py: score_afm_se; corrai.workflow.afm_checks",
        "description": "The scan is read where it really landed, on the SE grid; a plane plus one height offset per "
                       "SE phase is fitted. SE spot (covered ≥ 80 %): its mean minus its 0.5 µm ring must beat 95 % "
                       "of the same shape placed elsewhere in the scan (unsigned; whether the sign matches 'SE-dark ="
                       " lower' is reported). Boundary scan: the step between the two planned phases is measured "
                       "when each fills ≥ 20 % of the scan, and counts when it exceeds 3 standard errors (texture σ, "
                       "independent 0.3 µm patches).",
    },
    "validate.map_contrast": {
        "stage": "validation", "inputs": ["FIRE_STIFFNESS", "EDS_MAP"],
        "code": "scripts/run_pipeline.py: score_map",
        "description": "The registered map ({map}) is warped onto the survey; for each member feature the contrast "
                       "inside vs a ring around it is computed in noise units; a step is confirmed when at least "
                       "one member has |z| > 2.",
    },
    "validate.eds_map_phases": {
        "stage": "validation", "inputs": ["EDS_MAP"],
        "code": "corrai.workflow.eds_maps.score_map_phases",
        "description": "The measured crop is split into the two EDS phases ({elements}: smoothed difference, "
                       "±margin); the map is confirmed when both phases fill ≥ 20 % of it.",
    },
    "validate.eds_map_reference": {
        "stage": "validation", "inputs": ["EDS_MAP"],
        "code": "corrai.workflow.eds_maps.kmeans_reference / score_map_reference",
        "description": "Reference EDS phases: {reference} ({phases}). The measured crop is confirmed when at least "
                       "two reference phases each fill ≥ 20 % of it.",
    },
    "validate.eds_point_phase": {
        "stage": "validation", "inputs": ["EDS_MAP"],
        "code": "corrai.workflow.eds_maps.simulate_point",
        "description": "Confirmed when the spot where the beam lands is pure (≥ 90 % one phase within the analysis "
                       "radius) and in the same phase as the planned spot.",
    },
    "validate.registered_only": {
        "stage": "validation", "inputs": [],
        "code": "scripts/run_pipeline.py: run_field",
        "description": "No scoring rule for this instrument and sample: the step is only registered and its "
                       "position error reported.",
    },
}

#: one-line summaries of the SE-only phase methods (corrai.composition.se_only)
SE_METHOD_SUMMARY = {
    "contrast": "the BSD brightness-threshold method applied to SE (number of phases chosen automatically).",
    "texture": "Gaussian mixture on SE brightness and its local standard deviation at the phase scale and twice "
               "it; number of phases by BIC with acceptance tests (separation, area, coherence).",
    "watershed": "watershed objects of the SE image (objects = one phase, background = the other).",
    "superpixel": "SLIC superpixels clustered on mean brightness and internal standard deviation.",
    "contrast+split": "the 'contrast' method, then again inside each phase; a phase that splits into accepted "
                      "sub-phases is replaced by them.",
    "texture+split": "the 'texture' method (Gaussian mixture on SE brightness and local standard deviation, number "
                     "of phases by BIC with acceptance tests), then again inside each phase; a phase that splits "
                     "into accepted sub-phases is replaced by them.",
}

OUTCOMES = {
    "confirmed": "the simulated measurement shows what the plan expected (rule of the step's validation method)",
    "not confirmed": "the measurement covered the target but did not show the expected signal",
    "registered": "the crop was registered (position known) but no target was covered or scored",
    "registration not confident": "weak match and no learned offset yet: on the instrument this is a landmark request",
    "not simulable": "the existing data cannot stand in for this measurement (reason given per step)",
    "no ground truth": "the full map of this instrument is not registered, so the position error is unknown",
}

#: rule that turns validation counts into a level (applied to counts, never assumed)
CONFIDENCE_RULE = {
    "high": "≥ 80 % of the tested targets confirmed, with at least 3 tested",
    "medium": "50–80 % confirmed with at least 3 tested, or all confirmed with 1–2 tested",
    "low": "< 50 % confirmed with at least 1 tested",
    "untested": "no target of this kind could be tested with the existing data",
}


def confidence_level(n_tested: int, n_confirmed: int) -> str:
    if n_tested == 0:
        return "untested"
    frac = n_confirmed / n_tested
    if n_tested >= 3:
        return "high" if frac >= 0.8 else "medium" if frac >= 0.5 else "low"
    return "medium" if frac == 1 else "low"


class _Missing(dict):
    def __missing__(self, k):
        return "{" + k + "}"


def describe_method(mid: str, params: dict | None = None) -> dict:
    """The registry entry of ``mid`` with its description filled from ``params``."""
    m = METHODS[mid]
    p = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in (params or {}).items()}
    try:
        text = m["description"].format_map(_Missing(p))
    except (ValueError, KeyError):          # a format spec on a missing value
        text = m["description"]
    return {"id": mid, "stage": m["stage"], "inputs": m["inputs"], "code": m["code"], "description": text,
            "params": params or {}}
