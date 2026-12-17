Measurement loop: plan from SE/BSD only, then the plan's steps simulated with the existing data (cropped at the stage position, registered like new measurements).

| field | survey | plan_steps | simulable_steps | aim_error_um_stage_only | aim_error_um_after_learning | registration_error_um_median | afm_features_confirmed | afm_features_covered | plan_time_min |
|---|---|---|---|---|---|---|---|---|---|
| brass/main | 35 relief + 33 composition features | 25 | 10 | 8.54 | 0.04 | 0.029 | 6 | 8 | 135.1 |
| polymer/fine | 229 relief + 78 composition features | 34 | 11 | 4.8 | 0.26 | 0.053 | 2 | 2 | 157.4 |
| polymer/broad | 11 relief + 0 composition features | 12 | 3 | 2.36 | 0.33 | 0.068 | 1 | 1 | 174.3 |
| wire/wire10 | 24 SE-phase features, 15 SE relief candidates, 3 phase-boundary step scans (183 SE objects, reference only) | 23 | 9 | 2.0 | 0.29 | 0.041 | 2 | 3 | 115.1 |
| wire/wire11 | 223 SE-phase features, 15 SE relief candidates, 6 phase-boundary step scans (2836 SE objects, reference only) | 31 | 10 | None | None | None | 0 | 0 | 177.8 |

Why some steps cannot be simulated with the existing data:
- brass/main: 2× outside the existing scan, 8× point spectrum, 5× too few pixels to register
- polymer/fine: 22× outside the existing scan, 1× too few pixels to register
- polymer/broad: 9× outside the existing scan
- wire/wire10: 14× outside the existing scan
- wire/wire11: 21× no existing data

Aim error: distance between the planned box centre and where the scan really lands (ground truth = registration of the full map). The first scan of each instrument is placed with stage coordinates; once it is registered with confidence, the stage offset is learned and later scans are aimed with it.
