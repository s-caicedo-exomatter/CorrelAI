# CorrAI descriptions (corrai.descriptions/2, generated 2026-12-17)

Task: Apply feature detection and measurement planning to the datasets. Describe which signals support each conclusion and how confidence changes across channels and scan scales.

## Outcomes
- **confirmed**: the simulated measurement shows what the plan expected (rule of the step's validation method)
- **not confirmed**: the measurement covered the target but did not show the expected signal
- **registered**: the crop was registered (position known) but no target was covered or scored
- **registration not confident**: weak match and no learned offset yet: on the instrument this is a landmark request
- **not simulable**: the existing data cannot stand in for this measurement (reason given per step)
- **no ground truth**: the full map of this instrument is not registered, so the position error is unknown

## Confidence rule
- **high**: ≥ 80 % of the tested targets confirmed, with at least 3 tested
- **medium**: 50–80 % confirmed with at least 3 tested, or all confirmed with 1–2 tested
- **low**: < 50 % confirmed with at least 1 tested
- **untested**: no target of this kind could be tested with the existing data

## brass / main (material: metal)
### Data
Survey channels: bsd_NE (BSD_Q, 0.028 µm px, [27.9, 27.9] µm), bsd_NW (BSD_Q, 0.028 µm px, [27.9, 27.9] µm), bsd_SE (BSD_Q, 0.028 µm px, [27.9, 27.9] µm), bsd_SW (BSD_Q, 0.028 µm px, [27.9, 27.9] µm), composition_processed (BSD_COMP, 0.028 µm px, [27.9, 27.9] µm), height_shape_from_shading_processed (BSD_HEIGHT, 0.028 µm px, [27.9, 27.9] µm), sem_secondary_electron (SE, 0.028 µm px, [27.9, 27.9] µm)
Measurement channels: AFM: afm_height_retrace_acquired, afm_height_retrace_processed, afm_height_trace_acquired, afm_height_trace_processed; EDS: eds_Cu_element_map, eds_Zn_element_map; EDS_CUBE: eds_cube
Modalities used for detection: BSD_COMP, BSD_HEIGHT, BSD_Q
Full-map registration (ground truth of the simulation): AFM registered (PSR 9.799, correction vs stage [10.298, -6.399] µm); EDS registered (PSR 5.81, correction vs stage [4.402, 2.361] µm)
### Detection
Survey path: BSD (the field has BSD quadrants and the BSD SfS height). detect.bsd_sfs_relief: 35 features (27 pit, 8 protrusion); detect.bsd_composition: 33 features (28 compositional_dark, 5 phase).
- **detect.bsd_sfs_relief** (BSD_HEIGHT, BSD_COMP): Relief features from the instrument's BSD shape-from-shading height: plane removed, a robust 3.0 µm Gaussian background subtracted, noise σ = 1.4826·MAD (0.006 height units). Regions beyond 3.0σ and ≥ 0.02 µm² become pits / protrusions, or grooves / ridges when elongated (≥ 4:1, ≥ 2 µm). Confidence = 1 − exp(−SNR/3.0). Each feature gets the BSD composition contrast against a ring around it, and a flag when it lies on a composition edge (BSD height least reliable there). Heights are in the SfS scale (relative). Parameters: {"scale_um": 3.0, "k": 3.0, "min_area_um2": 0.02, "channel": "height_shape_from_shading_processed", "noise_sigma": 0.006, "n_features": 35}.
- **detect.bsd_composition** (BSD_Q, BSD_COMP): Composition features from the BSD quadrants: their sum (composition) and opposite-detector differences (relief shading). Objects with contrast in the sum beyond 4σ and no strong shading peak (classified compositional by rule) and the regions of an automatic BSD phase map (no relief mask, smoothing 0.6 µm, up to 5 phases; 2 found, separation D = 3.76) become features. No relief classifier, no AFM or EDS. Parameters: {"relief_mask": null, "phase_smooth_um": 0.6, "k_max": 5, "n_phases": 2, "separation_D": 3.76, "n_features": 33}.
### Planning
25 steps (10× AFM topography scan, 8× EDS point spectrum, 7× EDS map), 135.1 min, planned before any slow measurement.
- **plan.composition** (no image input): Composition features: objects within 5.0 µm of each other share one EDS map (≤ 20.0 µm; groups of ≥ 3 objects or containing one ≥ the EDS resolution 0.9 µm); isolated small objects get an EDS point spectrum; each pair of touching phases gets one EDS map across their boundary (10.0 µm box); each phase gets one EDS point spectrum at the deepest interior point of its largest region (SE phases: the point farthest from any other phase). Parameters: {"cluster_um": 5.0, "max_map_um": 20.0, "cluster_min": 3, "eds_resolution_um": 0.9, "boundary_box_um": 10.0}.
- **plan.relief** (no image input): Top 15 relief features: not covered by AFM and confidence ≥ 0.3 → AFM topography scan (box around the feature, pixel = width/20 within 0.01–0.05 µm; priority × 1.5 on a composition edge). BSD composition contrast |z| > 2.0 → the confirming measurement for the material (EDS map when the feature is > 4 µm², else an EDS point spectrum). Parameters: {"top": 15, "comp_z": 2.0, "material": "metal"}.
- **plan.combined** (no image input): Recommendations of all sources in one list: each source's priorities divided by its top score; AFM requests merged into squares ≤ 10.0 µm; EDS point spectra inside a planned EDS map kept only as representatives of distinct contrast levels; sorted by priority. Times: AFM 0.5 lines/s, EDS 0.5 s/pixel. Parameters: {"max_scan_um": 10.0, "afm_line_hz": 0.5, "eds_s_per_px": 0.5}.
- **plan.alignment_scan** (no image input): Before the planned scans, each scanning instrument (AFM, FIRE) does one coarse 20.0 µm scan at 0.08 µm pixels at its current position (the centre of its last scan, in its own stage coordinates), only to learn its stage offset: offsets can be larger than the planned scans, so a small first scan can land off target with too little structure to register. Parameters: {"side_um": 20.0, "pixel_um": 0.08}.
- step 0a: AFM topography scan — alignment: coarse 20 µm scan at the AFM instrument's current position, only to learn its stage offset before the small planned scans
- step 1: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T001 (pit, by detect.bsd_sfs_relief, conf 0.999: bsd_sfs_height_survey: pit, bsd_composition: darker (lower Z))
- step 2: EDS point spectrum — composition of BSD phase 1 of 2: deepest point of its largest region (5.0 µm from the edge) — targets: P01 (phase, by detect.bsd_composition, conf 0.847: bsd_phase: darkest phase)
- step 3: EDS map — boundary between BSD phases 1 and 2 of 2: the box holds 50% / 50% of them — targets: P01 (phase, by detect.bsd_composition, conf 0.847: bsd_phase: darkest phase)
- step 4: EDS point spectrum — composition of BSD phase 2 of 2: deepest point of its largest region (6.4 µm from the edge) — targets: P02 (phase, by detect.bsd_composition, conf 0.847: bsd_phase: brightest phase)
- step 5: EDS map — composition contrast: bsd_composition z=-3.9 — targets: T001 (pit, by detect.bsd_sfs_relief, conf 0.999: bsd_sfs_height_survey: pit, bsd_composition: darker (lower Z))
- step 6: EDS map — 9 compositional objects within 5 µm of each other: one map instead of 9 measurements — targets: C008 (compositional_dark, by detect.bsd_composition, conf 0.921: bsd_composition: darker (lower mean Z or density), bsd_shading: no relief dipole)
- step 7: AFM topography scan — relief estimated from BSD only; BSD relief 25 nm needs AFM confirmation — targets: T002 (protrusion, by detect.bsd_sfs_relief, conf 0.739: bsd_sfs_height_survey: protrusion, bsd_composition: no clear contrast); T005 (pit, by detect.bsd_sfs_relief, conf 0.762: bsd_sfs_height_survey: pit, bsd_composition: no clear contrast); T007 (pit, by detect.bsd_sfs_relief, conf 0.785: bsd_sfs_height_survey: pit, bsd_composition: no clear contrast); T008 (pit, by detect.bsd_sfs_relief, conf 0.786: bsd_sfs_height_survey: pit, bsd_composition: darker (lower Z)); T009 (protrusion, by detect.bsd_sfs_relief, conf 0.679: bsd_sfs_height_survey: protrusion, bsd_composition: no clear contrast)
- step 8: EDS map — 5 compositional objects within 5 µm of each other: one map instead of 5 measurements — targets: C007 (compositional_dark, by detect.bsd_composition, conf 0.705: bsd_composition: darker (lower mean Z or density), bsd_shading: no relief dipole)
- step 9: EDS map — 4 compositional objects within 5 µm of each other: one map instead of 4 measurements — targets: C019 (compositional_dark, by detect.bsd_composition, conf 0.744: bsd_composition: darker (lower mean Z or density), bsd_shading: no relief dipole)
- step 10: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T003 (pit, by detect.bsd_sfs_relief, conf 0.768: bsd_sfs_height_survey: pit, bsd_composition: no clear contrast)
- step 11: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T006 (pit, by detect.bsd_sfs_relief, conf 0.737: bsd_sfs_height_survey: pit, bsd_composition: no clear contrast); T013 (pit, by detect.bsd_sfs_relief, conf 0.713: bsd_sfs_height_survey: pit, bsd_composition: no clear contrast)
- step 12: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T004 (pit, by detect.bsd_sfs_relief, conf 0.84: bsd_sfs_height_survey: pit, bsd_composition: no clear contrast)
- step 13: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T010 (pit, by detect.bsd_sfs_relief, conf 0.751: bsd_sfs_height_survey: pit, bsd_composition: darker (lower Z)); T011 (pit, by detect.bsd_sfs_relief, conf 0.676: bsd_sfs_height_survey: pit, bsd_composition: no clear contrast)
- step 14: EDS point spectrum — object 0.36 µm < EDS resolution 0.9 µm, no other object within 5 µm; BSD contrast -3.2 % — targets: C026 (compositional_dark, by detect.bsd_composition, conf 0.857: bsd_composition: darker (lower mean Z or density), bsd_shading: no relief dipole)
- step 15: EDS map — 3 compositional objects within 5 µm of each other: one map instead of 3 measurements — targets: C024 (compositional_dark, by detect.bsd_composition, conf 0.573: bsd_composition: darker (lower mean Z or density), bsd_shading: no relief dipole)
- step 16: EDS map — 3 compositional objects within 5 µm of each other: one map instead of 3 measurements — targets: C021 (compositional_dark, by detect.bsd_composition, conf 0.605: bsd_composition: darker (lower mean Z or density), bsd_shading: no relief dipole)
- step 17: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T012 (pit, by detect.bsd_sfs_relief, conf 0.784: bsd_sfs_height_survey: pit, bsd_composition: darker (lower Z))
- step 18: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T014 (pit, by detect.bsd_sfs_relief, conf 0.746: bsd_sfs_height_survey: pit, bsd_composition: darker (lower Z))
- step 19: EDS point spectrum — object 0.29 µm < EDS resolution 0.9 µm, no other object within 5 µm; BSD contrast -2.2 % — targets: C028 (compositional_dark, by detect.bsd_composition, conf 0.573: bsd_composition: darker (lower mean Z or density), bsd_shading: no relief dipole)
- step 20: EDS point spectrum — composition contrast: bsd_composition z=-2.5 — targets: T012 (pit, by detect.bsd_sfs_relief, conf 0.784: bsd_sfs_height_survey: pit, bsd_composition: darker (lower Z))
- step 21: EDS point spectrum — object 0.23 µm < EDS resolution 0.9 µm, no other object within 5 µm; BSD contrast -2.2 % — targets: C022 (compositional_dark, by detect.bsd_composition, conf 0.585: bsd_composition: darker (lower mean Z or density), bsd_shading: no relief dipole)
- step 22: EDS point spectrum — composition contrast: bsd_composition z=-4.0 — targets: T014 (pit, by detect.bsd_sfs_relief, conf 0.746: bsd_sfs_height_survey: pit, bsd_composition: darker (lower Z))
- step 23: AFM topography scan — relief estimated from BSD only; BSD relief 20 nm needs AFM confirmation — targets: T015 (protrusion, by detect.bsd_sfs_relief, conf 0.653: bsd_sfs_height_survey: protrusion, bsd_composition: no clear contrast)
- step 24: EDS point spectrum — object 0.17 µm < EDS resolution 0.9 µm, no other object within 5 µm; BSD contrast -2.0 % — targets: C027 (compositional_dark, by detect.bsd_composition, conf 0.528: bsd_composition: darker (lower mean Z or density), bsd_shading: relief dipole detected)
### Validation (simulated with the existing data)
- **simulate.crop_register** (no image input): The planned box is cut out of the existing map of that instrument at the stage position (so the real stage offset is in the crop), then registered to the survey like a new measurement. The first scan of each instrument is aimed with stage coordinates; once one is registered with confidence (PSR ≥ the weak-peak limit), its stage offset is learned and later scans are aimed with it and registered in a ±2 µm window. Ground truth: the registration of the full map. A step is not simulable when the box lies outside the existing scan, needs finer pixels than it has, or the crop is too small to register. Parameters: {"local_radius_um": 2.0}.
- **validate.afm_relief_sign** (AFM_HEIGHT): The scan's plane is removed (fitted outside the survey features); a member feature covered ≥ 80 % is confirmed when its mean height minus the rest of the scan has the survey's sign (pit/groove down, protrusion/ridge up) and exceeds 2σ/√n_eff (n_eff = pixels/25).
- **validate.map_contrast** (FIRE_STIFFNESS, EDS_MAP): The registered map (Cu/(Cu+Zn)) is warped onto the survey; for each member feature the contrast inside vs a ring around it is computed in noise units; a step is confirmed when at least one member has |z| > 2. Parameters: {"map": "Cu/(Cu+Zn)"}.
- step 0a AFM topography scan: registered [validate.afm_relief_sign]; 416×416 px cut from afm_height_retrace_acquired, afm_height_retrace_processed, afm_height_trace_acquired, afm_height_trace_processed; lands 12.0 µm off target; registration error 0.025 µm; 
- step 1 AFM topography scan: confirmed [validate.afm_relief_sign]; 263×375 px cut from afm_height_retrace_acquired, afm_height_retrace_processed, afm_height_trace_acquired, afm_height_trace_processed; lands 2.69 µm off target (aimed with the learned offset); registration error 0.01 µm; T001: pit: AFM -88.6 nm vs rest of scan -> confirms
- step 2 EDS point spectrum: not simulable (EDS point spectrum: the loop has no exported element maps of this field to read a spot from, so it is not simulated)
- step 3 EDS map: not simulable (crop of 22x23 px is too small to register (< 24 px))
- step 4 EDS point spectrum: not simulable (EDS point spectrum: the loop has no exported element maps of this field to read a spot from, so it is not simulated)
- step 5 EDS map: registered [validate.map_contrast]; 32×33 px cut from eds_Cu_element_map, eds_Zn_element_map; lands 5.09 µm off target; registration error 1.187 µm; Cu/(Cu+Zn): contrast vs ring T001 z=-0.8
- step 6 EDS map: registered [validate.map_contrast]; 28×31 px cut from eds_Cu_element_map, eds_Zn_element_map; lands 1.46 µm off target (aimed with the learned offset); registration error 2.613 µm; Cu/(Cu+Zn): contrast vs ring C008 z=-0.5
- step 7 AFM topography scan: not simulable (only 46% of the box lies inside the existing AFM scan)
- step 8 EDS map: not simulable (crop of 18x18 px is too small to register (< 24 px))
- step 9 EDS map: not simulable (crop of 13x14 px is too small to register (< 24 px))
- step 10 AFM topography scan: confirmed [validate.afm_relief_sign]; 98×99 px cut from afm_height_retrace_acquired, afm_height_retrace_processed, afm_height_trace_acquired, afm_height_trace_processed; lands 0.01 µm off target (aimed with the learned offset); registration error 0.01 µm; T003: pit: AFM -10.3 nm vs rest of scan -> confirms
- step 11 AFM topography scan: confirmed [validate.afm_relief_sign]; 93×93 px cut from afm_height_retrace_acquired, afm_height_retrace_processed, afm_height_trace_acquired, afm_height_trace_processed; lands 0.03 µm off target (aimed with the learned offset); registration error 0.015 µm; T006: pit: AFM -12.6 nm vs rest of scan -> confirms; T013: pit: AFM -11.9 nm vs rest of scan -> confirms
- step 12 AFM topography scan: confirmed [validate.afm_relief_sign]; 62×63 px cut from afm_height_retrace_acquired, afm_height_retrace_processed, afm_height_trace_acquired, afm_height_trace_processed; lands 0.02 µm off target (aimed with the learned offset); registration error 0.034 µm; T004: pit: AFM -16.1 nm vs rest of scan -> confirms
- step 13 AFM topography scan: not confirmed [validate.afm_relief_sign]; 57×90 px cut from afm_height_retrace_acquired, afm_height_retrace_processed, afm_height_trace_acquired, afm_height_trace_processed; lands 0.77 µm off target (aimed with the learned offset); registration error 0.021 µm; T010: not covered (44%); T011: pit: AFM -1.5 nm vs rest of scan -> does not confirm
- step 14 EDS point spectrum: not simulable (EDS point spectrum: the loop has no exported element maps of this field to read a spot from, so it is not simulated)
- step 15 EDS map: not simulable (crop of 15x15 px is too small to register (< 24 px))
- step 16 EDS map: not simulable (crop of 12x12 px is too small to register (< 24 px))
- step 17 AFM topography scan: not confirmed [validate.afm_relief_sign]; 62×63 px cut from afm_height_retrace_acquired, afm_height_retrace_processed, afm_height_trace_acquired, afm_height_trace_processed; lands 0.02 µm off target (aimed with the learned offset); registration error 0.396 µm; T012: pit: AFM -2.3 nm vs rest of scan -> does not confirm
- step 18 AFM topography scan: confirmed [validate.afm_relief_sign]; 62×63 px cut from afm_height_retrace_acquired, afm_height_retrace_processed, afm_height_trace_acquired, afm_height_trace_processed; lands 0.04 µm off target (aimed with the learned offset); registration error 0.344 µm; T014: pit: AFM -9.3 nm vs rest of scan -> confirms
- step 19 EDS point spectrum: not simulable (EDS point spectrum: the loop has no exported element maps of this field to read a spot from, so it is not simulated)
- step 20 EDS point spectrum: not simulable (EDS point spectrum: the loop has no exported element maps of this field to read a spot from, so it is not simulated)
- step 21 EDS point spectrum: not simulable (EDS point spectrum: the loop has no exported element maps of this field to read a spot from, so it is not simulated)
- step 22 EDS point spectrum: not simulable (EDS point spectrum: the loop has no exported element maps of this field to read a spot from, so it is not simulated)
- step 23 AFM topography scan: not simulable (only 48% of the box lies inside the existing AFM scan)
- step 24 EDS point spectrum: not simulable (EDS point spectrum: the loop has no exported element maps of this field to read a spot from, so it is not simulated)
### Confidence
- detection detect.bsd_sfs_relief (BSD_HEIGHT, BSD_COMP) checked by validate.afm_relief_sign (afm_height_trace_processed): 6/8 confirmed -> medium
- detection detect.bsd_sfs_relief (BSD_HEIGHT, BSD_COMP) checked by validate.map_contrast (Cu/(Cu+Zn)): 0/1 confirmed -> low
- detection detect.bsd_composition (BSD_Q, BSD_COMP) checked by validate.map_contrast (Cu/(Cu+Zn)): 0/1 confirmed -> low
- instrument AFM: 8/10 simulated, outcomes {'registered': 1, 'confirmed': 5, 'not simulable': 2, 'not confirmed': 2}, median registration error 0.023 µm
- instrument EDS: 2/7 simulated, outcomes {'not simulable': 5, 'registered': 2}, median registration error 1.9 µm
### Findings
- Survey path: BSD (the field has BSD quadrants and the BSD SfS height). detect.bsd_sfs_relief: 35 features (27 pit, 8 protrusion); detect.bsd_composition: 33 features (28 compositional_dark, 5 phase).
- 25 steps (10× AFM topography scan, 8× EDS point spectrum, 7× EDS map), 135.1 min, planned before any slow measurement.
- 10 of 25 steps could be simulated with the existing data (not simulable: 2× outside the existing scan, 8× point spectrum, 5× too few pixels to register).
- AFM topography scan: 1 registered, 5 confirmed, 2 not simulable, 2 not confirmed.
- EDS point spectrum: 8 not simulable.
- EDS map: 5 not simulable, 2 registered.
- Targets from detect.bsd_sfs_relief checked by validate.afm_relief_sign: 6 of 8 confirmed -> confidence medium.
- Targets from detect.bsd_sfs_relief checked by validate.map_contrast: 0 of 1 confirmed -> confidence low.
- Targets from detect.bsd_composition checked by validate.map_contrast: 0 of 1 confirmed -> confidence low.
- Scans landed 8.54 µm (median) from their targets with stage coordinates, 0.04 µm after learning the stage offset from the first confidently registered scan; registration error 0.029 µm.

## brass: across fields
one field in the loop for this sample: no comparison across scan scales
- main (survey 0.028 µm px, [27.9, 27.9] µm): detect.bsd_sfs_relief 35 features; checked by validate.afm_relief_sign: 6/8 confirmed -> medium
- main (survey 0.028 µm px, [27.9, 27.9] µm): detect.bsd_sfs_relief 35 features; checked by validate.map_contrast: 0/1 confirmed -> low
- main (survey 0.028 µm px, [27.9, 27.9] µm): detect.bsd_composition 33 features; checked by validate.map_contrast: 0/1 confirmed -> low

## polymer / broad (material: polymer)
### Data
Survey channels: bsd_composition_broad (BSD_COMP, 0.034 µm px, [34.1, 34.1] µm), bsd_height_broad (BSD_HEIGHT, 0.034 µm px, [34.1, 34.1] µm), bsd_ne_broad (BSD_Q, 0.034 µm px, [34.1, 34.1] µm), bsd_nw_broad (BSD_Q, 0.034 µm px, [34.1, 34.1] µm), bsd_se_broad (BSD_Q, 0.034 µm px, [34.1, 34.1] µm), bsd_sw_broad (BSD_Q, 0.034 µm px, [34.1, 34.1] µm), sem_se_broad (SE, 0.034 µm px, [34.1, 34.1] µm)
Measurement channels: FIRE: afm_topography_retrace, afm_topography_trace, fire_adhesion_retrace, fire_adhesion_trace, fire_stiffness_retrace, fire_stiffness_trace
Modalities used for detection: BSD_COMP, BSD_HEIGHT
Full-map registration (ground truth of the simulation): FIRE registered (PSR 11.101, correction vs stage [2.16, -0.872] µm)
### Detection
Survey path: BSD (the field has BSD quadrants and the BSD SfS height). detect.bsd_sfs_relief: 11 features (4 pit, 4 protrusion, 2 ridge, 1 groove).
- **detect.bsd_sfs_relief** (BSD_HEIGHT, BSD_COMP): Relief features from the instrument's BSD shape-from-shading height: plane removed, a robust 3.0 µm Gaussian background subtracted, noise σ = 1.4826·MAD (0.017 height units). Regions beyond 3.0σ and ≥ 0.02 µm² become pits / protrusions, or grooves / ridges when elongated (≥ 4:1, ≥ 2 µm). Confidence = 1 − exp(−SNR/3.0). Each feature gets the BSD composition contrast against a ring around it, and a flag when it lies on a composition edge (BSD height least reliable there). Heights are in the SfS scale (relative). Parameters: {"scale_um": 3.0, "k": 3.0, "min_area_um2": 0.02, "channel": "bsd_height_broad", "noise_sigma": 0.017, "n_features": 11}.
### Planning
12 steps (11× AFM topography scan, 1× FIRE mechanical map), 174.3 min, planned before any slow measurement.
- **plan.relief** (no image input): Top 15 relief features: not covered by AFM and confidence ≥ 0.3 → AFM topography scan (box around the feature, pixel = width/20 within 0.01–0.05 µm; priority × 1.5 on a composition edge). BSD composition contrast |z| > 2.0 → the confirming measurement for the material (FIRE mechanical map (EDS cannot separate hydrocarbons)). Parameters: {"top": 15, "comp_z": 2.0, "material": "polymer"}.
- **plan.combined** (no image input): Recommendations of all sources in one list: each source's priorities divided by its top score; AFM requests merged into squares ≤ 10.0 µm; EDS point spectra inside a planned EDS map kept only as representatives of distinct contrast levels; sorted by priority. Times: AFM 0.5 lines/s, EDS 0.5 s/pixel. Parameters: {"max_scan_um": 10.0, "afm_line_hz": 0.5, "eds_s_per_px": 0.5}.
- **plan.alignment_scan** (no image input): Before the planned scans, each scanning instrument (AFM, FIRE) does one coarse 20.0 µm scan at 0.08 µm pixels at its current position (the centre of its last scan, in its own stage coordinates), only to learn its stage offset: offsets can be larger than the planned scans, so a small first scan can land off target with too little structure to register. Parameters: {"side_um": 20.0, "pixel_um": 0.08}.
- step 0a: AFM topography scan — alignment: coarse 20 µm scan at the FIRE instrument's current position, only to learn its stage offset before the small planned scans
- step 1: AFM topography scan — relief estimated from BSD only; BSD relief -169 nm needs AFM confirmation — targets: T001 (pit, by detect.bsd_sfs_relief, conf 0.966: bsd_sfs_height_survey: pit, bsd_composition: no clear contrast)
- step 2: AFM topography scan — relief estimated from BSD only; BSD relief 168 nm needs AFM confirmation — targets: T002 (protrusion, by detect.bsd_sfs_relief, conf 0.965: bsd_sfs_height_survey: protrusion, bsd_composition: no clear contrast)
- step 3: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T003 (pit, by detect.bsd_sfs_relief, conf 0.892: bsd_sfs_height_survey: pit, bsd_composition: brighter (higher Z))
- step 4: FIRE mechanical map — composition contrast: bsd_composition z=+2.1; polymer: EDS cannot separate hydrocarbons, stiffness can — targets: T003 (pit, by detect.bsd_sfs_relief, conf 0.892: bsd_sfs_height_survey: pit, bsd_composition: brighter (higher Z))
- step 5: AFM topography scan — relief estimated from BSD only; BSD relief 62 nm needs AFM confirmation — targets: T004 (ridge, by detect.bsd_sfs_relief, conf 0.711: bsd_sfs_height_survey: ridge, bsd_composition: no clear contrast)
- step 6: AFM topography scan — relief estimated from BSD only; BSD relief 76 nm needs AFM confirmation — targets: T005 (protrusion, by detect.bsd_sfs_relief, conf 0.779: bsd_sfs_height_survey: protrusion, bsd_composition: no clear contrast); T011 (pit, by detect.bsd_sfs_relief, conf 0.646: bsd_sfs_height_survey: pit, bsd_composition: no clear contrast)
- step 7: AFM topography scan — relief estimated from BSD only; BSD relief -57 nm needs AFM confirmation — targets: T006 (groove, by detect.bsd_sfs_relief, conf 0.677: bsd_sfs_height_survey: groove, bsd_composition: no clear contrast)
- step 8: AFM topography scan — relief estimated from BSD only; BSD relief 55 nm needs AFM confirmation — targets: T007 (ridge, by detect.bsd_sfs_relief, conf 0.664: bsd_sfs_height_survey: ridge, bsd_composition: no clear contrast)
- step 9: AFM topography scan — relief estimated from BSD only; BSD relief 53 nm needs AFM confirmation — targets: T008 (protrusion, by detect.bsd_sfs_relief, conf 0.652: bsd_sfs_height_survey: protrusion, bsd_composition: no clear contrast)
- step 10: AFM topography scan — relief estimated from BSD only; BSD relief 51 nm needs AFM confirmation — targets: T009 (protrusion, by detect.bsd_sfs_relief, conf 0.642: bsd_sfs_height_survey: protrusion, bsd_composition: no clear contrast)
- step 11: AFM topography scan — relief estimated from BSD only; BSD relief -54 nm needs AFM confirmation — targets: T010 (pit, by detect.bsd_sfs_relief, conf 0.657: bsd_sfs_height_survey: pit, bsd_composition: no clear contrast)
### Validation (simulated with the existing data)
- **simulate.crop_register** (no image input): The planned box is cut out of the existing map of that instrument at the stage position (so the real stage offset is in the crop), then registered to the survey like a new measurement. The first scan of each instrument is aimed with stage coordinates; once one is registered with confidence (PSR ≥ the weak-peak limit), its stage offset is learned and later scans are aimed with it and registered in a ±2 µm window. Ground truth: the registration of the full map. A step is not simulable when the box lies outside the existing scan, needs finer pixels than it has, or the crop is too small to register. Parameters: {"local_radius_um": 2.0}.
- **validate.afm_relief_sign** (AFM_HEIGHT): The scan's plane is removed (fitted outside the survey features); a member feature covered ≥ 80 % is confirmed when its mean height minus the rest of the scan has the survey's sign (pit/groove down, protrusion/ridge up) and exceeds 2σ/√n_eff (n_eff = pixels/25).
- step 0a AFM topography scan: registered [validate.afm_relief_sign]; 450×450 px cut from afm_topography_retrace, afm_topography_trace, fire_adhesion_retrace, fire_adhesion_trace, fire_stiffness_retrace, fire_stiffness_trace; lands 2.36 µm off target; registration error 0.036 µm; 
- step 1 AFM topography scan: not simulable (only 35% of the box lies inside the existing FIRE scan)
- step 2 AFM topography scan: not simulable (only 21% of the box lies inside the existing FIRE scan)
- step 3 AFM topography scan: not simulable (only 0% of the box lies inside the existing FIRE scan)
- step 4 FIRE mechanical map: not simulable (only 0% of the box lies inside the existing FIRE scan)
- step 5 AFM topography scan: not simulable (only 29% of the box lies inside the existing FIRE scan)
- step 6 AFM topography scan: not simulable (only 0% of the box lies inside the existing FIRE scan)
- step 7 AFM topography scan: not simulable (only 0% of the box lies inside the existing FIRE scan)
- step 8 AFM topography scan: not simulable (only 21% of the box lies inside the existing FIRE scan)
- step 9 AFM topography scan: registered [validate.afm_relief_sign]; 72×46 px cut from afm_topography_retrace, afm_topography_trace, fire_adhesion_retrace, fire_adhesion_trace, fire_stiffness_retrace, fire_stiffness_trace; lands 0.57 µm off target (aimed with the learned offset); registration error 2.004 µm; T008: not covered (0%)
- step 10 AFM topography scan: confirmed [validate.afm_relief_sign]; 68×68 px cut from afm_topography_retrace, afm_topography_trace, fire_adhesion_retrace, fire_adhesion_trace, fire_stiffness_retrace, fire_stiffness_trace; lands 0.09 µm off target (aimed with the learned offset); registration error 0.068 µm; T009: protrusion: AFM +44.2 nm vs rest of scan -> confirms
- step 11 AFM topography scan: not simulable (only 0% of the box lies inside the existing FIRE scan)
### Confidence
- detection detect.bsd_sfs_relief (BSD_HEIGHT, BSD_COMP) checked by validate.afm_relief_sign (afm_topography_trace): 1/1 confirmed -> medium
- instrument FIRE: 3/12 simulated, outcomes {'registered': 2, 'not simulable': 9, 'confirmed': 1}, median registration error 0.068 µm
### Findings
- Survey path: BSD (the field has BSD quadrants and the BSD SfS height). detect.bsd_sfs_relief: 11 features (4 pit, 4 protrusion, 2 ridge, 1 groove).
- 12 steps (11× AFM topography scan, 1× FIRE mechanical map), 174.3 min, planned before any slow measurement.
- 3 of 12 steps could be simulated with the existing data (not simulable: 9× outside the existing scan).
- AFM topography scan: 2 registered, 8 not simulable, 1 confirmed.
- FIRE mechanical map: 1 not simulable.
- Targets from detect.bsd_sfs_relief checked by validate.afm_relief_sign: 1 of 1 confirmed -> confidence medium.
- Scans landed 2.36 µm (median) from their targets with stage coordinates, 0.33 µm after learning the stage offset from the first confidently registered scan; registration error 0.068 µm.

## polymer / fine (material: polymer)
### Data
Survey channels: bsd_composition (BSD_COMP, 0.04 µm px, [40.0, 40.0] µm), bsd_height_shape_from_shading (BSD_HEIGHT, 0.04 µm px, [40.0, 40.0] µm), bsd_ne (BSD_Q, 0.04 µm px, [40.0, 40.0] µm), bsd_nw (BSD_Q, 0.04 µm px, [40.0, 40.0] µm), bsd_se (BSD_Q, 0.04 µm px, [40.0, 40.0] µm), bsd_sw (BSD_Q, 0.04 µm px, [40.0, 40.0] µm), sem_se_7p5kV (SE, 0.04 µm px, [40.0, 40.0] µm)
Measurement channels: AFM: afm_topography_retrace, afm_topography_retrace_processed, afm_topography_trace, afm_topography_trace_processed; EDS: element_map_Z07_N, element_map_Z10_Ne, element_map_Z12_Mg, element_map_Z13_Al, element_map_Z14_Si, element_map_Z21_Sc, element_map_Z26_Fe, element_map_Z27_Co, element_map_Z28_Ni, element_map_Z30_Zn, element_map_Z45_Rh, element_map_Z54_Xe; FIRE: fire_adhesion_retrace, fire_adhesion_trace, fire_error_retrace, fire_error_trace, fire_stiffness_retrace, fire_stiffness_trace, fire_topography_retrace, fire_topography_retrace_processed, fire_topography_trace, fire_topography_trace_processed; SE: sem_se_15kV; EDS_CUBE: eds_cube
Modalities used for detection: BSD_COMP, BSD_HEIGHT, BSD_Q
Full-map registration (ground truth of the simulation): AFM registered (PSR 15.241, correction vs stage [2.585, -4.17] µm); EDS nominal (PSR 4.454, correction vs stage [-0.0, -0.0] µm); FIRE registered (PSR 17.069, correction vs stage [2.67, -4.254] µm); SE registered (PSR 13.286, correction vs stage [7.373, 3.964] µm)
### Detection
Survey path: BSD (the field has BSD quadrants and the BSD SfS height). detect.bsd_sfs_relief: 229 features (166 protrusion, 63 pit); detect.bsd_composition: 78 features (39 compositional_bright, 39 compositional_dark).
- **detect.bsd_sfs_relief** (BSD_HEIGHT, BSD_COMP): Relief features from the instrument's BSD shape-from-shading height: plane removed, a robust 3.0 µm Gaussian background subtracted, noise σ = 1.4826·MAD (0.003 height units). Regions beyond 3.0σ and ≥ 0.02 µm² become pits / protrusions, or grooves / ridges when elongated (≥ 4:1, ≥ 2 µm). Confidence = 1 − exp(−SNR/3.0). Each feature gets the BSD composition contrast against a ring around it, and a flag when it lies on a composition edge (BSD height least reliable there). Heights are in the SfS scale (relative). Parameters: {"scale_um": 3.0, "k": 3.0, "min_area_um2": 0.02, "channel": "bsd_height_shape_from_shading", "noise_sigma": 0.003, "n_features": 229}.
- **detect.bsd_composition** (BSD_Q, BSD_COMP): Composition features from the BSD quadrants: their sum (composition) and opposite-detector differences (relief shading). Objects with contrast in the sum beyond 4σ and no strong shading peak (classified compositional by rule) and the regions of an automatic BSD phase map (no relief mask, smoothing 0.6 µm, up to 5 phases; 1 found, separation D = 0.0) become features. No relief classifier, no AFM or EDS. Parameters: {"relief_mask": null, "phase_smooth_um": 0.6, "k_max": 5, "n_phases": 1, "separation_D": 0.0, "n_features": 78}.
### Planning
34 steps (13× AFM topography scan, 13× FIRE mechanical map, 8× EDS map), 157.4 min, planned before any slow measurement.
- **plan.composition** (no image input): Composition features: objects within 5.0 µm of each other share one EDS map (≤ 20.0 µm; groups of ≥ 3 objects or containing one ≥ the EDS resolution 0.9 µm); isolated small objects get an EDS point spectrum; each pair of touching phases gets one EDS map across their boundary (10.0 µm box); each phase gets one EDS point spectrum at the deepest interior point of its largest region (SE phases: the point farthest from any other phase). Parameters: {"cluster_um": 5.0, "max_map_um": 20.0, "cluster_min": 3, "eds_resolution_um": 0.9, "boundary_box_um": 10.0}.
- **plan.relief** (no image input): Top 15 relief features: not covered by AFM and confidence ≥ 0.3 → AFM topography scan (box around the feature, pixel = width/20 within 0.01–0.05 µm; priority × 1.5 on a composition edge). BSD composition contrast |z| > 2.0 → the confirming measurement for the material (FIRE mechanical map (EDS cannot separate hydrocarbons)). Parameters: {"top": 15, "comp_z": 2.0, "material": "polymer"}.
- **plan.combined** (no image input): Recommendations of all sources in one list: each source's priorities divided by its top score; AFM requests merged into squares ≤ 10.0 µm; EDS point spectra inside a planned EDS map kept only as representatives of distinct contrast levels; sorted by priority. Times: AFM 0.5 lines/s, EDS 0.5 s/pixel. Parameters: {"max_scan_um": 10.0, "afm_line_hz": 0.5, "eds_s_per_px": 0.5}.
- **plan.alignment_scan** (no image input): Before the planned scans, each scanning instrument (AFM, FIRE) does one coarse 20.0 µm scan at 0.08 µm pixels at its current position (the centre of its last scan, in its own stage coordinates), only to learn its stage offset: offsets can be larger than the planned scans, so a small first scan can land off target with too little structure to register. Parameters: {"side_um": 20.0, "pixel_um": 0.08}.
- step 0a: AFM topography scan — alignment: coarse 20 µm scan at the AFM instrument's current position, only to learn its stage offset before the small planned scans
- step 0b: FIRE mechanical map — alignment: coarse 20 µm scan at the FIRE instrument's current position, only to learn its stage offset before the small planned scans
- step 1: EDS map — 22 compositional objects within 5 µm of each other: one map instead of 22 measurements (part of a group of 61, split to keep maps ≤ 20 µm) — targets: C031 (compositional_bright, by detect.bsd_composition, conf 1.0: bsd_composition: brighter (higher mean Z or density), bsd_shading: no relief dipole)
- step 2: EDS map — 16 compositional objects within 5 µm of each other: one map instead of 16 measurements (part of a group of 61, split to keep maps ≤ 20 µm) — targets: C069 (compositional_bright, by detect.bsd_composition, conf 1.0: bsd_composition: brighter (higher mean Z or density), bsd_shading: no relief dipole)
- step 3: EDS map — 14 compositional objects within 5 µm of each other: one map instead of 14 measurements (part of a group of 61, split to keep maps ≤ 20 µm) — targets: C005 (compositional_dark, by detect.bsd_composition, conf 0.754: bsd_composition: darker (lower mean Z or density), bsd_shading: relief dipole detected)
- step 4: EDS map — 9 compositional objects within 5 µm of each other: one map instead of 9 measurements — targets: C035 (compositional_bright, by detect.bsd_composition, conf 1.0: bsd_composition: brighter (higher mean Z or density), bsd_shading: no relief dipole)
- step 5: EDS map — 7 compositional objects within 5 µm of each other: one map instead of 7 measurements (part of a group of 61, split to keep maps ≤ 20 µm) — targets: C051 (compositional_bright, by detect.bsd_composition, conf 1.0: bsd_composition: brighter (higher mean Z or density), bsd_shading: no relief dipole)
- step 6: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T006 (protrusion, by detect.bsd_sfs_relief, conf 0.996: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z)); T007 (protrusion, by detect.bsd_sfs_relief, conf 0.992: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z)); T012 (protrusion, by detect.bsd_sfs_relief, conf 0.926: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 7: EDS map — 6 compositional objects within 5 µm of each other: one map instead of 6 measurements — targets: C058 (compositional_bright, by detect.bsd_composition, conf 0.982: bsd_composition: brighter (higher mean Z or density), bsd_shading: no relief dipole)
- step 8: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T001 (protrusion, by detect.bsd_sfs_relief, conf 0.999: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 9: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T010 (protrusion, by detect.bsd_sfs_relief, conf 0.993: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z)); T011 (protrusion, by detect.bsd_sfs_relief, conf 0.984: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 10: FIRE mechanical map — composition contrast: bsd_composition z=-4.0; polymer: EDS cannot separate hydrocarbons, stiffness can — targets: T006 (protrusion, by detect.bsd_sfs_relief, conf 0.996: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z)); T007 (protrusion, by detect.bsd_sfs_relief, conf 0.992: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z)); T012 (protrusion, by detect.bsd_sfs_relief, conf 0.926: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 11: EDS map — 2 compositional objects within 5 µm of each other: one map instead of 2 measurements (part of a group of 61, split to keep maps ≤ 20 µm) — targets: C073 (compositional_bright, by detect.bsd_composition, conf 1.0: bsd_composition: brighter (higher mean Z or density), bsd_shading: no relief dipole)
- step 12: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T002 (protrusion, by detect.bsd_sfs_relief, conf 0.994: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 13: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T003 (protrusion, by detect.bsd_sfs_relief, conf 0.975: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 14: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T004 (protrusion, by detect.bsd_sfs_relief, conf 0.984: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 15: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T005 (protrusion, by detect.bsd_sfs_relief, conf 0.989: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 16: FIRE mechanical map — composition contrast: bsd_composition z=-5.1; polymer: EDS cannot separate hydrocarbons, stiffness can — targets: T001 (protrusion, by detect.bsd_sfs_relief, conf 0.999: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 17: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T008 (protrusion, by detect.bsd_sfs_relief, conf 0.986: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 18: FIRE mechanical map — composition contrast: bsd_composition z=-4.9; polymer: EDS cannot separate hydrocarbons, stiffness can — targets: T010 (protrusion, by detect.bsd_sfs_relief, conf 0.993: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z)); T011 (protrusion, by detect.bsd_sfs_relief, conf 0.984: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 19: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T009 (protrusion, by detect.bsd_sfs_relief, conf 0.989: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 20: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T013 (protrusion, by detect.bsd_sfs_relief, conf 0.935: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 21: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T014 (protrusion, by detect.bsd_sfs_relief, conf 0.969: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 22: AFM topography scan — relief estimated from BSD only; BSD height unreliable on this composition edge — targets: T015 (protrusion, by detect.bsd_sfs_relief, conf 0.962: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 23: EDS map — 2 compositional objects within 5 µm of each other: one map instead of 2 measurements — targets: C075 (compositional_dark, by detect.bsd_composition, conf 0.632: bsd_composition: darker (lower mean Z or density), bsd_shading: no relief dipole)
- step 24: FIRE mechanical map — composition contrast: bsd_composition z=-4.8; polymer: EDS cannot separate hydrocarbons, stiffness can — targets: T002 (protrusion, by detect.bsd_sfs_relief, conf 0.994: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 25: FIRE mechanical map — composition contrast: bsd_composition z=-3.2; polymer: EDS cannot separate hydrocarbons, stiffness can — targets: T003 (protrusion, by detect.bsd_sfs_relief, conf 0.975: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 26: FIRE mechanical map — composition contrast: bsd_composition z=-3.9; polymer: EDS cannot separate hydrocarbons, stiffness can — targets: T004 (protrusion, by detect.bsd_sfs_relief, conf 0.984: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 27: FIRE mechanical map — composition contrast: bsd_composition z=-3.8; polymer: EDS cannot separate hydrocarbons, stiffness can — targets: T005 (protrusion, by detect.bsd_sfs_relief, conf 0.989: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 28: FIRE mechanical map — composition contrast: bsd_composition z=-3.6; polymer: EDS cannot separate hydrocarbons, stiffness can — targets: T008 (protrusion, by detect.bsd_sfs_relief, conf 0.986: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 29: FIRE mechanical map — composition contrast: bsd_composition z=-4.7; polymer: EDS cannot separate hydrocarbons, stiffness can — targets: T009 (protrusion, by detect.bsd_sfs_relief, conf 0.989: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 30: FIRE mechanical map — composition contrast: bsd_composition z=-2.8; polymer: EDS cannot separate hydrocarbons, stiffness can — targets: T013 (protrusion, by detect.bsd_sfs_relief, conf 0.935: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 31: FIRE mechanical map — composition contrast: bsd_composition z=-3.0; polymer: EDS cannot separate hydrocarbons, stiffness can — targets: T014 (protrusion, by detect.bsd_sfs_relief, conf 0.969: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
- step 32: FIRE mechanical map — composition contrast: bsd_composition z=-3.6; polymer: EDS cannot separate hydrocarbons, stiffness can — targets: T015 (protrusion, by detect.bsd_sfs_relief, conf 0.962: bsd_sfs_height_survey: protrusion, bsd_composition: darker (lower Z))
### Validation (simulated with the existing data)
- **simulate.crop_register** (no image input): The planned box is cut out of the existing map of that instrument at the stage position (so the real stage offset is in the crop), then registered to the survey like a new measurement. The first scan of each instrument is aimed with stage coordinates; once one is registered with confidence (PSR ≥ the weak-peak limit), its stage offset is learned and later scans are aimed with it and registered in a ±2 µm window. Ground truth: the registration of the full map. A step is not simulable when the box lies outside the existing scan, needs finer pixels than it has, or the crop is too small to register. Parameters: {"local_radius_um": 2.0}.
- **validate.afm_relief_sign** (AFM_HEIGHT): The scan's plane is removed (fitted outside the survey features); a member feature covered ≥ 80 % is confirmed when its mean height minus the rest of the scan has the survey's sign (pit/groove down, protrusion/ridge up) and exceeds 2σ/√n_eff (n_eff = pixels/25).
- **validate.map_contrast** (FIRE_STIFFNESS, EDS_MAP): The registered map (fire_stiffness_trace) is warped onto the survey; for each member feature the contrast inside vs a ring around it is computed in noise units; a step is confirmed when at least one member has |z| > 2. Parameters: {"map": "fire_stiffness_trace"}.
- **validate.registered_only** (no image input): No scoring rule for this instrument and sample: the step is only registered and its position error reported.
- step 0a AFM topography scan: registered [validate.afm_relief_sign]; 450×450 px cut from afm_topography_retrace, afm_topography_retrace_processed, afm_topography_trace, afm_topography_trace_processed; lands 4.72 µm off target; registration error 0.026 µm; 
- step 0b FIRE mechanical map: registered [validate.map_contrast]; 450×450 px cut from fire_adhesion_retrace, fire_adhesion_trace, fire_error_retrace, fire_error_trace, fire_stiffness_retrace, fire_stiffness_trace, fire_topography_retrace, fire_topography_retrace_processed, fire_topography_trace, fire_topography_trace_processed; lands 4.88 µm off target; registration error 0.044 µm; fire_stiffness_trace: no member covered by the registered map
- step 1 EDS map: no ground truth [validate.registered_only]; 42×42 px cut from element_map_Z07_N, element_map_Z10_Ne, element_map_Z12_Mg, element_map_Z13_Al, element_map_Z14_Si, element_map_Z21_Sc, element_map_Z26_Fe, element_map_Z27_Co, element_map_Z28_Ni, element_map_Z30_Zn, element_map_Z45_Rh, element_map_Z54_Xe; landing position unknown (no ground truth); no ground truth: the full EDS map is not registered
- step 2 EDS map: no ground truth [validate.registered_only]; 45×45 px cut from element_map_Z07_N, element_map_Z10_Ne, element_map_Z12_Mg, element_map_Z13_Al, element_map_Z14_Si, element_map_Z21_Sc, element_map_Z26_Fe, element_map_Z27_Co, element_map_Z28_Ni, element_map_Z30_Zn, element_map_Z45_Rh, element_map_Z54_Xe; landing position unknown (no ground truth); no ground truth: the full EDS map is not registered
- step 3 EDS map: no ground truth [validate.registered_only]; 42×45 px cut from element_map_Z07_N, element_map_Z10_Ne, element_map_Z12_Mg, element_map_Z13_Al, element_map_Z14_Si, element_map_Z21_Sc, element_map_Z26_Fe, element_map_Z27_Co, element_map_Z28_Ni, element_map_Z30_Zn, element_map_Z45_Rh, element_map_Z54_Xe; landing position unknown (no ground truth); no ground truth: the full EDS map is not registered
- step 4 EDS map: no ground truth [validate.registered_only]; 32×32 px cut from element_map_Z07_N, element_map_Z10_Ne, element_map_Z12_Mg, element_map_Z13_Al, element_map_Z14_Si, element_map_Z21_Sc, element_map_Z26_Fe, element_map_Z27_Co, element_map_Z28_Ni, element_map_Z30_Zn, element_map_Z45_Rh, element_map_Z54_Xe; landing position unknown (no ground truth); no ground truth: the full EDS map is not registered
- step 5 EDS map: not simulable (only 30% of the box lies inside the existing EDS scan)
- step 6 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 7 EDS map: no ground truth [validate.registered_only]; 27×26 px cut from element_map_Z07_N, element_map_Z10_Ne, element_map_Z12_Mg, element_map_Z13_Al, element_map_Z14_Si, element_map_Z21_Sc, element_map_Z26_Fe, element_map_Z27_Co, element_map_Z28_Ni, element_map_Z30_Zn, element_map_Z45_Rh, element_map_Z54_Xe; landing position unknown (no ground truth); no ground truth: the full EDS map is not registered
- step 8 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 9 AFM topography scan: confirmed [validate.afm_relief_sign]; 101×101 px cut from afm_topography_retrace, afm_topography_retrace_processed, afm_topography_trace, afm_topography_trace_processed; lands 0.04 µm off target (aimed with the learned offset); registration error 0.075 µm; T010: protrusion: AFM +49.7 nm vs rest of scan -> confirms; T011: protrusion: AFM +42.1 nm vs rest of scan -> confirms
- step 10 FIRE mechanical map: not simulable (only 0% of the box lies inside the existing FIRE scan)
- step 11 EDS map: not simulable (crop of 14x14 px is too small to register (< 24 px))
- step 12 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 13 AFM topography scan: not simulable (only 28% of the box lies inside the existing AFM scan)
- step 14 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 15 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 16 FIRE mechanical map: not simulable (only 0% of the box lies inside the existing FIRE scan)
- step 17 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 18 FIRE mechanical map: confirmed [validate.map_contrast]; 101×101 px cut from fire_adhesion_retrace, fire_adhesion_trace, fire_error_retrace, fire_error_trace, fire_stiffness_retrace, fire_stiffness_trace, fire_topography_retrace, fire_topography_retrace_processed, fire_topography_trace, fire_topography_trace_processed; lands 0.04 µm off target (aimed with the learned offset); registration error 0.097 µm; fire_stiffness_trace: contrast vs ring T010 z=-6.8, T011 z=-7.8
- step 19 AFM topography scan: registered [validate.afm_relief_sign]; 68×41 px cut from afm_topography_retrace, afm_topography_retrace_processed, afm_topography_trace, afm_topography_trace_processed; lands 0.64 µm off target (aimed with the learned offset); registration error 0.033 µm; T009: not covered (77%)
- step 20 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 21 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 22 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 23 EDS map: not simulable (only 18% of the box lies inside the existing EDS scan)
- step 24 FIRE mechanical map: not simulable (only 0% of the box lies inside the existing FIRE scan)
- step 25 FIRE mechanical map: not simulable (only 30% of the box lies inside the existing FIRE scan)
- step 26 FIRE mechanical map: not simulable (only 0% of the box lies inside the existing FIRE scan)
- step 27 FIRE mechanical map: not simulable (only 0% of the box lies inside the existing FIRE scan)
- step 28 FIRE mechanical map: not simulable (only 0% of the box lies inside the existing FIRE scan)
- step 29 FIRE mechanical map: confirmed [validate.map_contrast]; 68×43 px cut from fire_adhesion_retrace, fire_adhesion_trace, fire_error_retrace, fire_error_trace, fire_stiffness_retrace, fire_stiffness_trace, fire_topography_retrace, fire_topography_retrace_processed, fire_topography_trace, fire_topography_trace_processed; lands 0.49 µm off target (aimed with the learned offset); registration error 0.063 µm; fire_stiffness_trace: contrast vs ring T009 z=-3.9
- step 30 FIRE mechanical map: not simulable (only 0% of the box lies inside the existing FIRE scan)
- step 31 FIRE mechanical map: not simulable (only 0% of the box lies inside the existing FIRE scan)
- step 32 FIRE mechanical map: not simulable (only 0% of the box lies inside the existing FIRE scan)
### Confidence
- detection detect.bsd_sfs_relief (BSD_HEIGHT, BSD_COMP) checked by validate.afm_relief_sign (afm_topography_trace_processed): 2/2 confirmed -> medium
- detection detect.bsd_sfs_relief (BSD_HEIGHT, BSD_COMP) checked by validate.map_contrast (fire_stiffness_trace): 3/3 confirmed -> high
- detection detect.bsd_composition (BSD_Q, BSD_COMP): 8 planned targets, none testable -> untested
- instrument AFM: 3/13 simulated, outcomes {'registered': 2, 'not simulable': 10, 'confirmed': 1}, median registration error 0.033 µm
- instrument EDS: 5/8 simulated, outcomes {'no ground truth': 5, 'not simulable': 3}, median registration error None µm
- instrument FIRE: 3/13 simulated, outcomes {'registered': 1, 'not simulable': 10, 'confirmed': 2}, median registration error 0.063 µm
### Findings
- Survey path: BSD (the field has BSD quadrants and the BSD SfS height). detect.bsd_sfs_relief: 229 features (166 protrusion, 63 pit); detect.bsd_composition: 78 features (39 compositional_bright, 39 compositional_dark).
- 34 steps (13× AFM topography scan, 13× FIRE mechanical map, 8× EDS map), 157.4 min, planned before any slow measurement.
- 11 of 34 steps could be simulated with the existing data (not simulable: 22× outside the existing scan, 1× too few pixels to register).
- AFM topography scan: 2 registered, 10 not simulable, 1 confirmed.
- FIRE mechanical map: 1 registered, 10 not simulable, 2 confirmed.
- EDS map: 5 no ground truth, 3 not simulable.
- Targets from detect.bsd_sfs_relief checked by validate.afm_relief_sign: 2 of 2 confirmed -> confidence medium.
- Targets from detect.bsd_sfs_relief checked by validate.map_contrast: 3 of 3 confirmed -> confidence high.
- Targets from detect.bsd_composition: none of the 8 planned could be tested with the existing data -> confidence untested.
- Scans landed 4.8 µm (median) from their targets with stage coordinates, 0.26 µm after learning the stage offset from the first confidently registered scan; registration error 0.053 µm.

## polymer: across fields

- broad (survey 0.034 µm px, [34.1, 34.1] µm): detect.bsd_sfs_relief 11 features; checked by validate.afm_relief_sign: 1/1 confirmed -> medium
- fine (survey 0.04 µm px, [40.0, 40.0] µm): detect.bsd_sfs_relief 229 features; checked by validate.afm_relief_sign: 2/2 confirmed -> medium
- fine (survey 0.04 µm px, [40.0, 40.0] µm): detect.bsd_sfs_relief 229 features; checked by validate.map_contrast: 3/3 confirmed -> high
- fine (survey 0.04 µm px, [40.0, 40.0] µm): detect.bsd_composition 78 features; no target tested -> untested

## wire / wire10 (material: metal)
### Data
Survey channels: se_60um_4000px (SE, 0.015 µm px, [60.0, 60.0] µm)
Measurement channels: AFM: afm_phase_retrace_20um_500px, afm_topography_retrace_20um_500px, afm_topography_retrace_60um_500px; EDS: eds_Cu_60um_1000px, eds_Nb_60um_1000px, eds_Sn_60um_1000px, eds_Ta_60um_1000px
Modalities used for detection: SE
Full-map registration (ground truth of the simulation): AFM registered (PSR 15.86, correction vs stage [-5.505, -18.489] µm); EDS registered (PSR 10.306, correction vs stage [1.3, 0.274] µm)
### Detection
Survey path: SE (no field of the sample has a BSD image (BSD_Q / BSD_COMP / BSD_HEIGHT): detection uses the SE image). detect.se_relief: 15 features (13 se_dark_spot, 2 se_bright_spot); detect.se_boundary_steps: 3 features (3 phase_boundary); detect.se_phases: 24 features (24 phase).
- **detect.se_phases** (SE): Used because no field of the sample has a BSD image. Phases from the SE image alone: SE area-averaged to 0.06 µm, then method 'texture+split': the 'texture' method (Gaussian mixture on SE brightness and local standard deviation, number of phases by BIC with acceptance tests), then again inside each phase; a phase that splits into accepted sub-phases is replaced by them. Result: 3 phases (separation D = 2.04). Phase regions become features. Parameters: {"method": "texture+split", "channel": "se_60um_4000px", "pitch_um": 0.06, "n_phases": 3, "separation_D": 2.04}.
- **detect.se_relief** (SE): SE relief candidates (no BSD height exists): SE brightness smoothed at 0.15 µm minus the phase-wise local background (1.5 µm), in robust σ of each phase; spots with |z| > 4.0, ≥ 0.2 µm² and ≥ 0.4 µm from any phase boundary; the top 15 by |z|·√area are kept. The kind only says what SE shows (se_dark_spot / se_bright_spot). Parameters: {"smooth_um": 0.15, "k": 4.0, "min_area_um2": 0.2, "background_um": 1.5, "band_um": 0.4, "top_n": 15, "min_box_um": 6.0, "n_features": 15}.
- **detect.se_boundary_steps** (SE): One box per pair of touching SE phases, where both fill the most of a 10.0 µm square (each ≥ 30%), after merging phase islands smaller than a quarter of the box. Parameters: {"box_um": 10.0, "min_share": 0.3, "n_features": 3}.
### Planning
23 steps (17× AFM topography scan, 3× EDS point spectrum, 3× EDS map), 115.1 min, planned before any slow measurement.
- **plan.composition** (no image input): Composition features: objects within 5.0 µm of each other share one EDS map (≤ 20.0 µm; groups of ≥ 3 objects or containing one ≥ the EDS resolution 0.9 µm); isolated small objects get an EDS point spectrum; each pair of touching phases gets one EDS map across their boundary (10.0 µm box); each phase gets one EDS point spectrum at the deepest interior point of its largest region (SE phases: the point farthest from any other phase). Parameters: {"cluster_um": 5.0, "max_map_um": 20.0, "cluster_min": 3, "eds_resolution_um": 0.9, "boundary_box_um": 10.0}.
- **plan.se_afm** (no image input): Each SE relief candidate → AFM topography scan (box ≥ 6.0 µm, pixel = width/20 within 0.01–0.05 µm). Each SE phase-boundary box → AFM topography scan (10.0 µm, 0.05 µm pixels) to measure the height step; same box as that pair's EDS map. Parameters: {"min_box_um": 6.0, "box_um": 10.0, "step_pixel_um": 0.05}.
- **plan.combined** (no image input): Recommendations of all sources in one list: each source's priorities divided by its top score; AFM requests merged into squares ≤ 10.0 µm; EDS point spectra inside a planned EDS map kept only as representatives of distinct contrast levels; sorted by priority. Times: AFM 0.5 lines/s, EDS 0.5 s/pixel. Parameters: {"max_scan_um": 10.0, "afm_line_hz": 0.5, "eds_s_per_px": 0.5}.
- **plan.alignment_scan** (no image input): Before the planned scans, each scanning instrument (AFM, FIRE) does one coarse 20.0 µm scan at 0.08 µm pixels at its current position (the centre of its last scan, in its own stage coordinates), only to learn its stage offset: offsets can be larger than the planned scans, so a small first scan can land off target with too little structure to register. Parameters: {"side_um": 20.0, "pixel_um": 0.08}.
- step 0a: AFM topography scan — alignment: coarse 18 µm scan at the AFM instrument's current position, only to learn its stage offset before the small planned scans
- step 1: AFM topography scan — SE spot darker than its phase by 5.2 σ (0.59 µm², eccentricity 0.84), away from phase boundaries: measure its relief — targets: SR03 (se_dark_spot, by detect.se_relief, conf 0.73: se_residual: darker than SE phase 2 around it by 5.2 σ); SR07 (se_dark_spot, by detect.se_relief, conf 0.713: se_residual: darker than SE phase 2 around it by 5.0 σ)
- step 2: AFM topography scan — SE spot darker than its phase by 5.2 σ (0.64 µm², eccentricity 0.95), away from phase boundaries: measure its relief — targets: SR02 (se_dark_spot, by detect.se_relief, conf 0.731: se_residual: darker than SE phase 2 around it by 5.2 σ); SR13 (se_dark_spot, by detect.se_relief, conf 0.697: se_residual: darker than SE phase 2 around it by 4.8 σ)
- step 3: AFM topography scan — SE spot darker than its phase by 6.2 σ (0.54 µm², eccentricity 0.72), away from phase boundaries: measure its relief — targets: SR01 (se_dark_spot, by detect.se_relief, conf 0.787: se_residual: darker than SE phase 1 around it by 6.2 σ)
- step 4: AFM topography scan — height step between SE phases 1 and 2 of 3 (the box holds 50% / 50% of them; same box as their EDS map): measure the height step between the two phases — targets: SB01 (phase_boundary, by detect.se_boundary_steps, conf 1.0: )
- step 5: EDS point spectrum — composition of SE phase 1 of 3: the point of this phase farthest from any other (2.3 µm from the edge) — targets: P01 (phase, by detect.se_phases, conf 0.639: se_phase: darkest phase)
- step 6: AFM topography scan — height step between SE phases 1 and 3 of 3 (the box holds 50% / 50% of them; same box as their EDS map): measure the height step between the two phases — targets: SB02 (phase_boundary, by detect.se_boundary_steps, conf 1.0: )
- step 7: AFM topography scan — SE spot darker than its phase by 5.0 σ (0.58 µm², eccentricity 0.97), away from phase boundaries: measure its relief — targets: SR04 (se_dark_spot, by detect.se_relief, conf 0.716: se_residual: darker than SE phase 2 around it by 5.0 σ)
- step 8: AFM topography scan — SE spot brighter than its phase by 5.0 σ (0.57 µm², eccentricity 0.97), away from phase boundaries: measure its relief — targets: SR05 (se_bright_spot, by detect.se_relief, conf 0.715: se_residual: brighter than SE phase 1 around it by 5.0 σ)
- step 9: AFM topography scan — SE spot darker than its phase by 5.3 σ (0.49 µm², eccentricity 0.84), away from phase boundaries: measure its relief — targets: SR06 (se_dark_spot, by detect.se_relief, conf 0.735: se_residual: darker than SE phase 2 around it by 5.3 σ)
- step 10: AFM topography scan — SE spot darker than its phase by 5.1 σ (0.50 µm², eccentricity 0.97), away from phase boundaries: measure its relief — targets: SR08 (se_dark_spot, by detect.se_relief, conf 0.717: se_residual: darker than SE phase 2 around it by 5.1 σ)
- step 11: AFM topography scan — SE spot darker than its phase by 5.3 σ (0.42 µm², eccentricity 0.84), away from phase boundaries: measure its relief — targets: SR09 (se_dark_spot, by detect.se_relief, conf 0.737: se_residual: darker than SE phase 2 around it by 5.3 σ)
- step 12: AFM topography scan — SE spot darker than its phase by 5.0 σ (0.47 µm², eccentricity 0.97), away from phase boundaries: measure its relief — targets: SR10 (se_dark_spot, by detect.se_relief, conf 0.717: se_residual: darker than SE phase 2 around it by 5.0 σ)
- step 13: AFM topography scan — SE spot brighter than its phase by 6.1 σ (0.29 µm², eccentricity 0.64), away from phase boundaries: measure its relief — targets: SR11 (se_bright_spot, by detect.se_relief, conf 0.785: se_residual: brighter than SE phase 3 around it by 6.1 σ)
- step 14: AFM topography scan — SE spot darker than its phase by 5.3 σ (0.38 µm², eccentricity 0.80), away from phase boundaries: measure its relief — targets: SR12 (se_dark_spot, by detect.se_relief, conf 0.733: se_residual: darker than SE phase 2 around it by 5.3 σ)
- step 15: AFM topography scan — SE spot darker than its phase by 5.0 σ (0.41 µm², eccentricity 0.96), away from phase boundaries: measure its relief — targets: SR14 (se_dark_spot, by detect.se_relief, conf 0.717: se_residual: darker than SE phase 2 around it by 5.0 σ)
- step 16: AFM topography scan — SE spot darker than its phase by 5.1 σ (0.36 µm², eccentricity 0.91), away from phase boundaries: measure its relief — targets: SR15 (se_dark_spot, by detect.se_relief, conf 0.718: se_residual: darker than SE phase 2 around it by 5.1 σ)
- step 17: AFM topography scan — height step between SE phases 2 and 3 of 3 (the box holds 41% / 41% of them; same box as their EDS map): measure the height step between the two phases — targets: SB03 (phase_boundary, by detect.se_boundary_steps, conf 1.0: )
- step 18: EDS map — boundary between SE phases 1 and 2 of 3: the box holds 50% / 50% of them — targets: P01 (phase, by detect.se_phases, conf 0.639: se_phase: darkest phase)
- step 19: EDS map — boundary between SE phases 1 and 3 of 3: the box holds 50% / 50% of them — targets: P01 (phase, by detect.se_phases, conf 0.639: se_phase: darkest phase)
- step 20: EDS point spectrum — composition of SE phase 2 of 3: the point of this phase farthest from any other (3.1 µm from the edge) — targets: P02 (phase, by detect.se_phases, conf 0.639: se_phase: intermediate phase)
- step 21: EDS map — boundary between SE phases 2 and 3 of 3: the box holds 41% / 41% of them — targets: P18 (phase, by detect.se_phases, conf 0.639: se_phase: intermediate phase)
- step 22: EDS point spectrum — composition of SE phase 3 of 3: the point of this phase farthest from any other (1.9 µm from the edge) — targets: P08 (phase, by detect.se_phases, conf 0.639: se_phase: brightest phase)
### Validation (simulated with the existing data)
- **simulate.crop_register** (no image input): The planned box is cut out of the existing map of that instrument at the stage position (so the real stage offset is in the crop), then registered to the survey like a new measurement. The first scan of each instrument is aimed with stage coordinates; once one is registered with confidence (PSR ≥ the weak-peak limit), its stage offset is learned and later scans are aimed with it and registered in a ±2 µm window. Ground truth: the registration of the full map. A step is not simulable when the box lies outside the existing scan, needs finer pixels than it has, or the crop is too small to register. Parameters: {"local_radius_um": 2.0}.
- **simulate.eds_point** (EDS_MAP): EDS point spectrum simulated from the exported element maps: the beam goes to the stage position (aimed with the learned EDS offset when there is one); the composition is read within 0.45 µm of where it really lands (full-map registration; for maps recorded with the survey, exactly where it was aimed). Parameters: {"radius_um": 0.45, "elements": ["Nb", "Cu"]}.
- **validate.afm_se** (AFM_HEIGHT): The scan is read where it really landed, on the SE grid; a plane plus one height offset per SE phase is fitted. SE spot (covered ≥ 80 %): its mean minus its 0.5 µm ring must beat 95 % of the same shape placed elsewhere in the scan (unsigned; whether the sign matches 'SE-dark = lower' is reported). Boundary scan: the step between the two planned phases is measured when each fills ≥ 20 % of the scan, and counts when it exceeds 3 standard errors (texture σ, independent 0.3 µm patches).
- **validate.eds_point_phase** (EDS_MAP): Confirmed when the spot where the beam lands is pure (≥ 90 % one phase within the analysis radius) and in the same phase as the planned spot.
- **validate.eds_map_phases** (EDS_MAP): The measured crop is split into the two EDS phases (Nb/Cu: smoothed difference, ±margin); the map is confirmed when both phases fill ≥ 20 % of it. Parameters: {"elements": "Nb/Cu"}.
- step 0a AFM topography scan: registered [validate.afm_se]; 450×450 px cut from afm_phase_retrace_20um_500px, afm_topography_retrace_20um_500px, afm_topography_retrace_60um_500px; lands 19.58 µm off target; registration error 0.012 µm; 
- step 1 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 2 AFM topography scan: confirmed [validate.afm_se]; 224×224 px cut from afm_phase_retrace_20um_500px, afm_topography_retrace_20um_500px, afm_topography_retrace_60um_500px; lands 0.03 µm off target (aimed with the learned offset); registration error 0.121 µm; SR02: se_dark_spot: AFM -130.1 nm vs ring (same shape elsewhere in the scan: 95 % below 46 nm) -> confirms; sign as SE suggests; SR13: se_dark_spot: AFM -63.3 nm vs ring (same shape elsewhere in the scan: 95 % below 35 nm) -> confirms; sign as SE suggests
- step 3 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 4 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 5 EDS point spectrum: confirmed [validate.eds_point_phase]; lands 1.69 µm off target; lands 1.69 µm from the planned spot; measured Cu (purity 0.96); planned spot Cu
- step 6 AFM topography scan: not simulable (only 26% of the box lies inside the existing AFM scan)
- step 7 AFM topography scan: not simulable (only 24% of the box lies inside the existing AFM scan)
- step 8 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 9 AFM topography scan: not simulable (only 37% of the box lies inside the existing AFM scan)
- step 10 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 11 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 12 AFM topography scan: not simulable (only 3% of the box lies inside the existing AFM scan)
- step 13 AFM topography scan: not confirmed [validate.afm_se]; 150×150 px cut from afm_phase_retrace_20um_500px, afm_topography_retrace_20um_500px, afm_topography_retrace_60um_500px; lands 0.01 µm off target (aimed with the learned offset); registration error 0.031 µm; SR11: se_bright_spot: AFM +35.4 nm vs ring (same shape elsewhere in the scan: 95 % below 91 nm) -> does not confirm; sign as SE suggests
- step 14 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 15 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 16 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 17 AFM topography scan: not simulable (only 0% of the box lies inside the existing AFM scan)
- step 18 EDS map: confirmed [validate.eds_map_phases]; 167×166 px cut from eds_Cu_60um_1000px, eds_Nb_60um_1000px, eds_Sn_60um_1000px, eds_Ta_60um_1000px; lands 2.0 µm off target; registration error 0.011 µm; Nb 54%, Cu 36%, mixed 11% of the map; both phases: True
- step 19 EDS map: confirmed [validate.eds_map_phases]; 167×167 px cut from eds_Cu_60um_1000px, eds_Nb_60um_1000px, eds_Sn_60um_1000px, eds_Ta_60um_1000px; lands 0.47 µm off target (aimed with the learned offset); registration error 0.051 µm; Nb 58%, Cu 23%, mixed 19% of the map; both phases: True
- step 20 EDS point spectrum: confirmed [validate.eds_point_phase]; lands 0.68 µm off target (aimed with the learned offset); lands 0.68 µm from the planned spot; measured Nb (purity 0.93); planned spot Nb
- step 21 EDS map: registered [validate.eds_map_phases]; 167×141 px cut from eds_Cu_60um_1000px, eds_Nb_60um_1000px, eds_Sn_60um_1000px, eds_Ta_60um_1000px; lands 0.85 µm off target (aimed with the learned offset); registration error 0.101 µm; Nb 78%, Cu 12%, mixed 9% of the map; both phases: False
- step 22 EDS point spectrum: confirmed [validate.eds_point_phase]; lands 0.11 µm off target (aimed with the learned offset); lands 0.11 µm from the planned spot; measured Nb (purity 1.00); planned spot Nb
### Confidence
- detection detect.se_relief (SE) checked by validate.afm_se (afm_topography_retrace_20um_500px): 2/3 confirmed -> medium
- detection detect.se_boundary_steps (SE): 3 planned targets, none testable -> untested
- detection detect.se_phases (SE) checked by validate.eds_point_phase (EDS_MAP): 3/3 confirmed -> high
- detection detect.se_phases (SE) checked by validate.eds_map_phases (EDS_MAP): 2/3 confirmed -> medium
- instrument AFM: 3/17 simulated, outcomes {'registered': 1, 'not simulable': 14, 'confirmed': 1, 'not confirmed': 1}, median registration error 0.031 µm
- instrument EDS: 6/6 simulated, outcomes {'confirmed': 5, 'registered': 1}, median registration error 0.051 µm
### Findings
- Survey path: SE (no field of the sample has a BSD image (BSD_Q / BSD_COMP / BSD_HEIGHT): detection uses the SE image). detect.se_relief: 15 features (13 se_dark_spot, 2 se_bright_spot); detect.se_boundary_steps: 3 features (3 phase_boundary); detect.se_phases: 24 features (24 phase).
- 23 steps (17× AFM topography scan, 3× EDS point spectrum, 3× EDS map), 115.1 min, planned before any slow measurement.
- 9 of 23 steps could be simulated with the existing data (not simulable: 14× outside the existing scan).
- AFM topography scan: 1 registered, 14 not simulable, 1 confirmed, 1 not confirmed.
- EDS point spectrum: 3 confirmed.
- EDS map: 2 confirmed, 1 registered.
- Targets from detect.se_relief checked by validate.afm_se: 2 of 3 confirmed -> confidence medium; se_dark_spot: 2/2; se_bright_spot: 0/1.
- Targets from detect.se_boundary_steps: none of the 3 planned could be tested with the existing data -> confidence untested.
- Targets from detect.se_phases checked by validate.eds_point_phase: 3 of 3 confirmed -> confidence high.
- Targets from detect.se_phases checked by validate.eds_map_phases: 2 of 3 confirmed -> confidence medium.
- Scans landed 2.0 µm (median) from their targets with stage coordinates, 0.29 µm after learning the stage offset from the first confidently registered scan; registration error 0.041 µm.

## wire / wire11 (material: metal)
### Data
Survey channels: eds_Al_700um_1000px (EDS_MAP, 0.7 µm px, [674.4, 700.0] µm), eds_C_700um_1000px (EDS_MAP, 0.7 µm px, [674.4, 700.0] µm), eds_Cu_700um_1000px (EDS_MAP, 0.7 µm px, [674.4, 700.0] µm), eds_N_700um_1000px (EDS_MAP, 0.7 µm px, [674.4, 700.0] µm), eds_Nb_700um_1000px (EDS_MAP, 0.7 µm px, [674.4, 700.0] µm), eds_O_700um_1000px (EDS_MAP, 0.7 µm px, [674.4, 700.0] µm), eds_Si_700um_1000px (EDS_MAP, 0.7 µm px, [674.4, 700.0] µm), eds_Sn_700um_1000px (EDS_MAP, 0.7 µm px, [674.4, 700.0] µm), se_700um_1000px (SE, 0.7 µm px, [674.4, 700.0] µm)
Measurement channels: 
Modalities used for detection: SE
Full-map registration (ground truth of the simulation): 
### Detection
Survey path: SE (no field of the sample has a BSD image (BSD_Q / BSD_COMP / BSD_HEIGHT): detection uses the SE image). detect.se_relief: 15 features (15 se_bright_spot); detect.se_boundary_steps: 6 features (6 phase_boundary); detect.se_phases: 223 features (223 phase).
- **detect.se_phases** (SE): Used because no field of the sample has a BSD image. Phases from the SE image alone: SE area-averaged to 0.7 µm, then method 'texture+split': the 'texture' method (Gaussian mixture on SE brightness and local standard deviation, number of phases by BIC with acceptance tests), then again inside each phase; a phase that splits into accepted sub-phases is replaced by them. Result: 4 phases (separation D = 2.31). Phase regions become features. Parameters: {"method": "texture+split", "channel": "se_700um_1000px", "pitch_um": 0.7, "n_phases": 4, "separation_D": 2.31}.
- **detect.se_relief** (SE): SE relief candidates (no BSD height exists): SE brightness smoothed at 0.15 µm minus the phase-wise local background (1.5 µm), in robust σ of each phase; spots with |z| > 4.0, ≥ 0.2 µm² and ≥ 0.4 µm from any phase boundary; the top 15 by |z|·√area are kept. The kind only says what SE shows (se_dark_spot / se_bright_spot). Parameters: {"smooth_um": 0.15, "k": 4.0, "min_area_um2": 0.2, "background_um": 1.5, "band_um": 0.4, "top_n": 15, "min_box_um": 6.0, "n_features": 15}.
- **detect.se_boundary_steps** (SE): One box per pair of touching SE phases, where both fill the most of a 10.0 µm square (each ≥ 30%), after merging phase islands smaller than a quarter of the box. Parameters: {"box_um": 10.0, "min_share": 0.3, "n_features": 6}.
### Planning
31 steps (21× AFM topography scan, 4× EDS point spectrum, 6× EDS map), 177.8 min, planned before any slow measurement.
- **plan.composition** (no image input): Composition features: objects within 5.0 µm of each other share one EDS map (≤ 20.0 µm; groups of ≥ 3 objects or containing one ≥ the EDS resolution 0.9 µm); isolated small objects get an EDS point spectrum; each pair of touching phases gets one EDS map across their boundary (10.0 µm box); each phase gets one EDS point spectrum at the deepest interior point of its largest region (SE phases: the point farthest from any other phase). Parameters: {"cluster_um": 5.0, "max_map_um": 20.0, "cluster_min": 3, "eds_resolution_um": 0.9, "boundary_box_um": 10.0}.
- **plan.se_afm** (no image input): Each SE relief candidate → AFM topography scan (box ≥ 6.0 µm, pixel = width/20 within 0.01–0.05 µm). Each SE phase-boundary box → AFM topography scan (10.0 µm, 0.05 µm pixels) to measure the height step; same box as that pair's EDS map. Parameters: {"min_box_um": 6.0, "box_um": 10.0, "step_pixel_um": 0.05}.
- **plan.combined** (no image input): Recommendations of all sources in one list: each source's priorities divided by its top score; AFM requests merged into squares ≤ 10.0 µm; EDS point spectra inside a planned EDS map kept only as representatives of distinct contrast levels; sorted by priority. Times: AFM 0.5 lines/s, EDS 0.5 s/pixel. Parameters: {"max_scan_um": 10.0, "afm_line_hz": 0.5, "eds_s_per_px": 0.5}.
- step 1: AFM topography scan — SE spot brighter than its phase by 7.9 σ (4.41 µm², eccentricity 0.99), away from phase boundaries: measure its relief — targets: SR01 (se_bright_spot, by detect.se_relief, conf 0.861: se_residual: brighter than SE phase 4 around it by 7.9 σ)
- step 2: AFM topography scan — height step between SE phases 1 and 2 of 4 (the box holds 50% / 50% of them; same box as their EDS map): measure the height step between the two phases — targets: SB01 (phase_boundary, by detect.se_boundary_steps, conf 1.0: )
- step 3: AFM topography scan — height step between SE phases 1 and 4 of 4 (the box holds 50% / 50% of them; same box as their EDS map): measure the height step between the two phases — targets: SB02 (phase_boundary, by detect.se_boundary_steps, conf 1.0: )
- step 4: AFM topography scan — height step between SE phases 2 and 3 of 4 (the box holds 50% / 50% of them; same box as their EDS map): measure the height step between the two phases — targets: SB03 (phase_boundary, by detect.se_boundary_steps, conf 1.0: )
- step 5: AFM topography scan — height step between SE phases 2 and 4 of 4 (the box holds 50% / 50% of them; same box as their EDS map): measure the height step between the two phases — targets: SB04 (phase_boundary, by detect.se_boundary_steps, conf 1.0: )
- step 6: AFM topography scan — height step between SE phases 3 and 4 of 4 (the box holds 50% / 50% of them; same box as their EDS map): measure the height step between the two phases — targets: SB05 (phase_boundary, by detect.se_boundary_steps, conf 1.0: )
- step 7: EDS point spectrum — composition of SE phase 4 of 4: the point of this phase farthest from any other (78.4 µm from the edge) — targets: P01 (phase, by detect.se_phases, conf 0.685: se_phase: brightest phase)
- step 8: AFM topography scan — SE spot brighter than its phase by 7.6 σ (4.41 µm², eccentricity 0.79), away from phase boundaries: measure its relief — targets: SR02 (se_bright_spot, by detect.se_relief, conf 0.851: se_residual: brighter than SE phase 4 around it by 7.6 σ)
- step 9: AFM topography scan — SE spot brighter than its phase by 9.1 σ (2.94 µm², eccentricity 1.00), away from phase boundaries: measure its relief — targets: SR03 (se_bright_spot, by detect.se_relief, conf 0.897: se_residual: brighter than SE phase 4 around it by 9.1 σ)
- step 10: AFM topography scan — SE spot brighter than its phase by 6.3 σ (5.88 µm², eccentricity 0.94), away from phase boundaries: measure its relief — targets: SR04 (se_bright_spot, by detect.se_relief, conf 0.795: se_residual: brighter than SE phase 4 around it by 6.3 σ)
- step 11: EDS map — boundary between SE phases 3 and 4 of 4: the box holds 50% / 50% of them — targets: P02 (phase, by detect.se_phases, conf 0.685: se_phase: intermediate phase)
- step 12: AFM topography scan — SE spot brighter than its phase by 6.0 σ (6.37 µm², eccentricity 0.96), away from phase boundaries: measure its relief — targets: SR05 (se_bright_spot, by detect.se_relief, conf 0.779: se_residual: brighter than SE phase 4 around it by 6.0 σ)
- step 13: AFM topography scan — SE spot brighter than its phase by 6.0 σ (5.88 µm², eccentricity 0.64), away from phase boundaries: measure its relief — targets: SR06 (se_bright_spot, by detect.se_relief, conf 0.779: se_residual: brighter than SE phase 4 around it by 6.0 σ)
- step 14: AFM topography scan — SE spot brighter than its phase by 9.3 σ (2.45 µm², eccentricity 0.82), away from phase boundaries: measure its relief — targets: SR07 (se_bright_spot, by detect.se_relief, conf 0.902: se_residual: brighter than SE phase 4 around it by 9.3 σ)
- step 15: AFM topography scan — SE spot brighter than its phase by 5.7 σ (6.37 µm², eccentricity 0.92), away from phase boundaries: measure its relief — targets: SR08 (se_bright_spot, by detect.se_relief, conf 0.758: se_residual: brighter than SE phase 4 around it by 5.7 σ)
- step 16: EDS map — boundary between SE phases 1 and 4 of 4: the box holds 50% / 50% of them — targets: P03 (phase, by detect.se_phases, conf 0.685: se_phase: darkest phase)
- step 17: AFM topography scan — SE spot brighter than its phase by 8.3 σ (2.94 µm², eccentricity 1.00), away from phase boundaries: measure its relief — targets: SR09 (se_bright_spot, by detect.se_relief, conf 0.875: se_residual: brighter than SE phase 4 around it by 8.3 σ)
- step 18: AFM topography scan — SE spot brighter than its phase by 7.2 σ (3.92 µm², eccentricity 0.94), away from phase boundaries: measure its relief — targets: SR10 (se_bright_spot, by detect.se_relief, conf 0.835: se_residual: brighter than SE phase 4 around it by 7.2 σ)
- step 19: AFM topography scan — SE spot brighter than its phase by 6.4 σ (4.90 µm², eccentricity 0.93), away from phase boundaries: measure its relief — targets: SR11 (se_bright_spot, by detect.se_relief, conf 0.799: se_residual: brighter than SE phase 4 around it by 6.4 σ)
- step 20: EDS point spectrum — composition of SE phase 3 of 4: the point of this phase farthest from any other (35.1 µm from the edge) — targets: P02 (phase, by detect.se_phases, conf 0.685: se_phase: intermediate phase)
- step 21: AFM topography scan — SE spot brighter than its phase by 7.1 σ (3.92 µm², eccentricity 1.00), away from phase boundaries: measure its relief — targets: SR12 (se_bright_spot, by detect.se_relief, conf 0.83: se_residual: brighter than SE phase 4 around it by 7.1 σ)
- step 22: AFM topography scan — SE spot brighter than its phase by 7.5 σ (3.43 µm², eccentricity 1.00), away from phase boundaries: measure its relief — targets: SR13 (se_bright_spot, by detect.se_relief, conf 0.846: se_residual: brighter than SE phase 4 around it by 7.5 σ)
- step 23: AFM topography scan — SE spot brighter than its phase by 5.5 σ (6.37 µm², eccentricity 0.93), away from phase boundaries: measure its relief — targets: SR14 (se_bright_spot, by detect.se_relief, conf 0.746: se_residual: brighter than SE phase 4 around it by 5.5 σ)
- step 24: AFM topography scan — SE spot brighter than its phase by 6.5 σ (4.41 µm², eccentricity 0.83), away from phase boundaries: measure its relief — targets: SR15 (se_bright_spot, by detect.se_relief, conf 0.805: se_residual: brighter than SE phase 4 around it by 6.5 σ)
- step 25: EDS map — boundary between SE phases 1 and 3 of 4: the box holds 41% / 40% of them — targets: P03 (phase, by detect.se_phases, conf 0.685: se_phase: darkest phase)
- step 26: EDS point spectrum — composition of SE phase 1 of 4: the point of this phase farthest from any other (17.3 µm from the edge) — targets: P03 (phase, by detect.se_phases, conf 0.685: se_phase: darkest phase)
- step 27: AFM topography scan — height step between SE phases 1 and 3 of 4 (the box holds 41% / 40% of them; same box as their EDS map): measure the height step between the two phases — targets: SB06 (phase_boundary, by detect.se_boundary_steps, conf 1.0: )
- step 28: EDS map — boundary between SE phases 2 and 4 of 4: the box holds 50% / 50% of them — targets: P12 (phase, by detect.se_phases, conf 0.685: se_phase: intermediate phase)
- step 29: EDS map — boundary between SE phases 2 and 3 of 4: the box holds 50% / 50% of them — targets: P05 (phase, by detect.se_phases, conf 0.685: se_phase: intermediate phase)
- step 30: EDS map — boundary between SE phases 1 and 2 of 4: the box holds 50% / 50% of them — targets: P12 (phase, by detect.se_phases, conf 0.685: se_phase: intermediate phase)
- step 31: EDS point spectrum — composition of SE phase 2 of 4: the point of this phase farthest from any other (11.4 µm from the edge) — targets: P04 (phase, by detect.se_phases, conf 0.685: se_phase: intermediate phase)
### Validation (simulated with the existing data)
- **simulate.crop_register** (no image input): The planned box is cut out of the existing map of that instrument at the stage position (so the real stage offset is in the crop), then registered to the survey like a new measurement. The first scan of each instrument is aimed with stage coordinates; once one is registered with confidence (PSR ≥ the weak-peak limit), its stage offset is learned and later scans are aimed with it and registered in a ±2 µm window. Ground truth: the registration of the full map. A step is not simulable when the box lies outside the existing scan, needs finer pixels than it has, or the crop is too small to register. Parameters: {"local_radius_um": 2.0}.
- **simulate.eds_point** (EDS_MAP): EDS point spectrum simulated from the exported element maps: the beam goes to the stage position (aimed with the learned EDS offset when there is one); the composition is read within 0.45 µm of where it really lands (full-map registration; for maps recorded with the survey, exactly where it was aimed). Parameters: {"radius_um": 0.45, "elements": ["Nb", "Cu"], "reference": "k-means (k = 3) on 8 element maps (Al, C, Cu, N, Nb, O, Si, Sn), each smoothed by 2 px"}.
- **validate.eds_point_phase** (EDS_MAP): Confirmed when the spot where the beam lands is pure (≥ 90 % one phase within the analysis radius) and in the same phase as the planned spot.
- **validate.eds_map_reference** (EDS_MAP): Reference EDS phases: k-means (k = 3) on 8 element maps (Al, C, Cu, N, Nb, O, Si, Sn), each smoothed by 2 px (Cu+Nb+Sn / Cu / Si+O). The measured crop is confirmed when at least two reference phases each fill ≥ 20 % of it. Parameters: {"reference": "k-means (k = 3) on 8 element maps (Al, C, Cu, N, Nb, O, Si, Sn), each smoothed by 2 px", "phases": "Cu+Nb+Sn / Cu / Si+O"}.
- step 1 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 2 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 3 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 4 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 5 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 6 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 7 EDS point spectrum: confirmed [validate.eds_point_phase]; recorded with the survey (same frame): no stage offset, lands on the planned position; lands 0.00 µm from the planned spot; measured Si+O (purity 1.00); planned spot Si+O
- step 8 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 9 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 10 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 11 EDS map: not confirmed [validate.eds_map_reference]; 14×14 px cut from eds_Al_700um_1000px, eds_C_700um_1000px, eds_Cu_700um_1000px, eds_N_700um_1000px, eds_Nb_700um_1000px, eds_O_700um_1000px, eds_Si_700um_1000px, eds_Sn_700um_1000px; recorded with the survey (same frame): no stage offset, lands on the planned position; Cu+Nb+Sn 95%, Cu 5%, Si+O 0% of the map; two reference phases: False
- step 12 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 13 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 14 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 15 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 16 EDS map: not confirmed [validate.eds_map_reference]; 14×14 px cut from eds_Al_700um_1000px, eds_C_700um_1000px, eds_Cu_700um_1000px, eds_N_700um_1000px, eds_Nb_700um_1000px, eds_O_700um_1000px, eds_Si_700um_1000px, eds_Sn_700um_1000px; recorded with the survey (same frame): no stage offset, lands on the planned position; Cu+Nb+Sn 0%, Cu 100%, Si+O 0% of the map; two reference phases: False
- step 17 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 18 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 19 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 20 EDS point spectrum: confirmed [validate.eds_point_phase]; recorded with the survey (same frame): no stage offset, lands on the planned position; lands 0.00 µm from the planned spot; measured Cu+Nb+Sn (purity 1.00); planned spot Cu+Nb+Sn
- step 21 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 22 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 23 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 24 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 25 EDS map: confirmed [validate.eds_map_reference]; 14×14 px cut from eds_Al_700um_1000px, eds_C_700um_1000px, eds_Cu_700um_1000px, eds_N_700um_1000px, eds_Nb_700um_1000px, eds_O_700um_1000px, eds_Si_700um_1000px, eds_Sn_700um_1000px; recorded with the survey (same frame): no stage offset, lands on the planned position; Cu+Nb+Sn 24%, Cu 76%, Si+O 0% of the map; two reference phases: True
- step 26 EDS point spectrum: confirmed [validate.eds_point_phase]; recorded with the survey (same frame): no stage offset, lands on the planned position; lands 0.00 µm from the planned spot; measured Cu (purity 1.00); planned spot Cu
- step 27 AFM topography scan: not simulable (no existing data for 'AFM topography scan')
- step 28 EDS map: not confirmed [validate.eds_map_reference]; 14×14 px cut from eds_Al_700um_1000px, eds_C_700um_1000px, eds_Cu_700um_1000px, eds_N_700um_1000px, eds_Nb_700um_1000px, eds_O_700um_1000px, eds_Si_700um_1000px, eds_Sn_700um_1000px; recorded with the survey (same frame): no stage offset, lands on the planned position; Cu+Nb+Sn 0%, Cu 100%, Si+O 0% of the map; two reference phases: False
- step 29 EDS map: confirmed [validate.eds_map_reference]; 15×14 px cut from eds_Al_700um_1000px, eds_C_700um_1000px, eds_Cu_700um_1000px, eds_N_700um_1000px, eds_Nb_700um_1000px, eds_O_700um_1000px, eds_Si_700um_1000px, eds_Sn_700um_1000px; recorded with the survey (same frame): no stage offset, lands on the planned position; Cu+Nb+Sn 49%, Cu 51%, Si+O 0% of the map; two reference phases: True
- step 30 EDS map: not confirmed [validate.eds_map_reference]; 15×14 px cut from eds_Al_700um_1000px, eds_C_700um_1000px, eds_Cu_700um_1000px, eds_N_700um_1000px, eds_Nb_700um_1000px, eds_O_700um_1000px, eds_Si_700um_1000px, eds_Sn_700um_1000px; recorded with the survey (same frame): no stage offset, lands on the planned position; Cu+Nb+Sn 0%, Cu 100%, Si+O 0% of the map; two reference phases: False
- step 31 EDS point spectrum: confirmed [validate.eds_point_phase]; recorded with the survey (same frame): no stage offset, lands on the planned position; lands 0.00 µm from the planned spot; measured Cu (purity 1.00); planned spot Cu
### Confidence
- detection detect.se_relief (SE): 15 planned targets, none testable -> untested
- detection detect.se_boundary_steps (SE): 6 planned targets, none testable -> untested
- detection detect.se_phases (SE) checked by validate.eds_point_phase (EDS_MAP): 4/4 confirmed -> high
- detection detect.se_phases (SE) checked by validate.eds_map_reference (EDS_MAP): 2/6 confirmed -> low
- instrument EDS: 10/10 simulated, outcomes {'confirmed': 6, 'not confirmed': 4}, median registration error None µm
### Findings
- Survey path: SE (no field of the sample has a BSD image (BSD_Q / BSD_COMP / BSD_HEIGHT): detection uses the SE image). detect.se_relief: 15 features (15 se_bright_spot); detect.se_boundary_steps: 6 features (6 phase_boundary); detect.se_phases: 223 features (223 phase).
- 31 steps (21× AFM topography scan, 4× EDS point spectrum, 6× EDS map), 177.8 min, planned before any slow measurement.
- 10 of 31 steps could be simulated with the existing data (not simulable: 21× no existing data).
- AFM topography scan: 21 not simulable.
- EDS point spectrum: 4 confirmed.
- EDS map: 4 not confirmed, 2 confirmed.
- Targets from detect.se_relief: none of the 15 planned could be tested with the existing data -> confidence untested.
- Targets from detect.se_boundary_steps: none of the 6 planned could be tested with the existing data -> confidence untested.
- Targets from detect.se_phases checked by validate.eds_point_phase: 4 of 4 confirmed -> confidence high.
- Targets from detect.se_phases checked by validate.eds_map_reference: 2 of 6 confirmed -> confidence low.

## wire: across fields

- wire10 (survey 0.015 µm px, [60.0, 60.0] µm): detect.se_relief 15 features; checked by validate.afm_se: 2/3 confirmed -> medium
- wire10 (survey 0.015 µm px, [60.0, 60.0] µm): detect.se_boundary_steps 3 features; no target tested -> untested
- wire10 (survey 0.015 µm px, [60.0, 60.0] µm): detect.se_phases 24 features; checked by validate.eds_point_phase: 3/3 confirmed -> high
- wire10 (survey 0.015 µm px, [60.0, 60.0] µm): detect.se_phases 24 features; checked by validate.eds_map_phases: 2/3 confirmed -> medium
- wire11 (survey 0.7 µm px, [674.4, 700.0] µm): detect.se_relief 15 features; no target tested -> untested
- wire11 (survey 0.7 µm px, [674.4, 700.0] µm): detect.se_boundary_steps 6 features; no target tested -> untested
- wire11 (survey 0.7 µm px, [674.4, 700.0] µm): detect.se_phases 223 features; checked by validate.eds_point_phase: 4/4 confirmed -> high
- wire11 (survey 0.7 µm px, [674.4, 700.0] µm): detect.se_phases 223 features; checked by validate.eds_map_reference: 2/6 confirmed -> low
