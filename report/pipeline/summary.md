Measurement loop: plan from SE/BSD only, then the plan's steps simulated with the existing data (cropped at the stage position, registered like new measurements).

| field | survey | plan_steps | simulable_steps | aim_error_um_stage_only | aim_error_um_after_learning | registration_error_um_median | afm_features_confirmed | afm_features_covered | plan_time_min |
|---|---|---|---|---|---|---|---|---|---|
| brass/main | 35 relief + 33 composition features | 24 | 7 | 8.63 | 0.67 | 0.616 | 2 | 4 | 126.8 |
| polymer/fine | 229 relief + 78 composition features | 32 | 9 | 4.98 | 0.72 | 0.328 | 1 | 1 | 141.0 |
| polymer/broad | 11 relief + 0 composition features | 11 | 1 | 2.39 | None | 0.739 | 0 | 0 | 166.1 |
| wire/wire10 | 24 SE-phase features, 15 SE relief candidates, 3 phase-boundary step scans (183 SE objects, reference only) | 22 | 6 | 1.84 | 0.58 | 0.048 | 0 | 0 | 107.6 |
| wire/wire11 | 223 SE-phase features, 15 SE relief candidates, 6 phase-boundary step scans (2836 SE objects, reference only) | 31 | 10 | None | None | None | 0 | 0 | 177.8 |

Why some steps cannot be simulated with the existing data:
- brass/main: 4× outside the existing scan, 8× point spectrum, 5× too few pixels to register
- polymer/fine: 22× outside the existing scan, 1× too few pixels to register
- polymer/broad: 10× outside the existing scan
- wire/wire10: 16× outside the existing scan
- wire/wire11: 21× no existing data

Aim error: distance between the planned box centre and where the scan really lands (ground truth = registration of the full map). The first scan of each instrument is placed with stage coordinates; once it is registered with confidence, the stage offset is learned and later scans are aimed with it.
