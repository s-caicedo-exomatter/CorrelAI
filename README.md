# CorrAI
AI-guided correlative microscopy project for the Microscopy Hackathon 2026 (challenge 1.22 "Find It, Measure It", Quantum Design FusionScope).
Physics-based and unsupervised by design: three samples are far too few to train large supervised models without overfitting.

## Data structure
Let us use the following common data structure:
```
CorrAI
|---Data
    |---FusionScope_Hackathon_Brass_Dataset_20261202
    |---FusionScope_Hackathon_Polymer_Dataset_20261202
    |---Wire_Dataset
```
The data can be downloaded from the following [link](https://www.dropbox.com/scl/fo/6orwbrak4x9rzu7ra9oow/AO_6vu6x-vV7Pq35u73GOyw?rlkey=rp8pf744c1x9i0fmv44z8eymk&st=3j72kxb2&e=1&dl=0).

The loader searches for `data/Brass`, `data/Polymer` and `data/Superconducting_Wire` below the folder
you pass (default `Data/`), so the dataset folder names above are not hard-coded. Per-channel height
maps (`report/height/*/maps.npz`) are not versioned; `python scripts/run_height.py` regenerates them.

## Layout

```
Data/                 the three datasets (not versioned; see "Data structure" above)
corrai/
  loaders/            JSON sidecars + TIFF/NumPy -> Sample / Field / Channel / SpectralCube
  registration/       metadata init -> masked-NCC search -> MI refinement -> drift check
  height_from_bsd/    4-quadrant BSD -> slopes -> height, AFM calibration & comparison
  uncertainty/        noise model (Immerkær), delta method, Monte Carlo propagation
  features/           (next) feature detection / ranking / measurement planning
scripts/
  run_registration.py   all samples -> report/registration/
  run_height.py         all BSD fields -> report/height/
  experiments/          calibration_variants.py (how defaults were chosen)
report/               generated JSON + figures (deterministic, shareable)
tests/                pytest; synthetic tests + real-data tests (skipped without data)
```

Install and run:

```bash
pip install -r requirements.txt
# data goes in Data/ as described above (or point CORRAI_DATA elsewhere)
python -m pytest -q
python scripts/run_registration.py   # ~2 min on 2 CPU cores
python scripts/run_height.py         # ~4 min
```

## Using the loader

```python
from corrai.loaders import load_sample
brass = load_sample("Data", "brass")
f = brass["main"]                         # fields: brass main/survey, polymer fine/broad, wire wire10/wire11
se = f["sem_secondary_electron"]          # Channel: .data .units .pixel_size_um .extent_um .attrs .notes
f.by_modality("BSD_Q")                    # 4 quadrants, attrs["quadrant"] in NE/NW/SE/SW
f.cubes["eds_cube"].window_map(7900, 8200)  # Cu Kα counts with linear background
```

Geometry: `extent_um = (x0, x1, y0, y1)` are field **edges** in stage µm;
pitch = width / n; pixel centres at `x0 + (i + ½)·pitch`; row 0 = top. This reproduces the provider's
stated EDS pitch (40 µm / 90 px = 0.444 µm).

Known package issues are applied explicitly (`corrai/loaders/known_issues.py`) and written into
`channel.notes`; `load_sample(..., apply_known_issues=False)` loads files exactly as shipped.

## Registration

Transforms are 3×3 matrices, **moving pixel → reference (SE) pixel**, saved in
`report/registration/<sample>_<field>.json` with the metadata transform, method, chosen proxies,
all candidates, metrics, drift tiles, warnings, config and library versions. Load them with
`corrai.registration.transforms.load_results` and resample with `warp_to_reference`.

Per moving frame group (channels sharing a stored frame move together):
1. init from stage coordinates;
2. common working pitch (the coarser of the two);
3. masked NCC (overlap-normalised) inside a search window, over candidate proxy pairs
   (reference: SE / BSD composition / BSD height; moving: AFM height/phase, FIRE, EDS maps or
   cube total counts; intensity ±polarity and gradient, optionally watershed `ws_mask`; two feature scales), screened on a
   ≤600 px pyramid level, winner polished at full working resolution;
4. SimpleITK Mattes-MI affine (similarity for small images), **accepted only if MI improves and
   rotation < 3°, |scale−1| < 10 %, |shear| < 0.05**;
5. weak groups are retried with already-registered groups as extra references (chaining), accepted
   only if the chained result is strong on its own;
6. if the data do not support a fit (low NCC with weak or inconsistent peaks) the group falls back to
   stage coordinates and is labelled `status: nominal`.

Quality per pair: NCC / gradient-NCC / NMI before vs after, peak-to-sidelobe ratio (PSR), top-5
consensus, and 4×4 tile phase-correlation residuals with a linear drift fit.

## BSD → height

`Dx = ((NE+SE)−(NW+SW))/Σ`, `Dy = ((NE+NW)−(SE+SW))/Σ`, Σ = composition. Slopes
`[∂z/∂x, ∂z/∂y] = G·[Dx, Dy] + c` (G absorbs detector gains, signs and any detector rotation),
fitted to AFM slopes in the overlap (Huber IRLS; D and AFM slopes smoothed by 4 px for the fit).
Frankot–Chellappa integration with mirror extension (Neumann boundary), plane removed.
Errors are reported **in-sample and by 2-fold spatial cross-validation** (fit on one half of the
overlap, score on the other). A height-domain ("integrate, then calibrate") variant is computed
too and reported as `alternative_calibration`.

Uncertainty (per pixel, µm): detector noise (signal-dependent σ per quadrant from Immerkær's
estimator, pushed exactly through the normalisation and the integrator by Monte Carlo, seed 0),
calibration (spatial block-bootstrap draws of G), and a model term from the CV residuals not
explained by the first two, estimated separately on and off composition edges.

## Current results (2026-12-15)

Registration (`report/registration/summary.md`):

| pair | status | PSR | NCC before → after | correction vs stage (µm) | median tile residual |
|---|---|---|---|---|---|
| brass AFM → SE | registered | 9.8 | 0.01 → 0.64 | (10.3, −6.4) | 0.09 µm |
| brass EDS → SE | registered | 5.8 | −0.03 → 0.67 (grad 0.88) | (4.4, 2.4) | 0.44 µm (= 1 EDS px) |
| polymer fine AFM → SE | registered | 15.2 | 0.05 → 0.64 | (2.6, −4.2) | 0.08 µm |
| polymer fine FIRE → SE | registered | 17.1 | 0.04 → 0.87 | (2.7, −4.3) | 0.04 µm |
| polymer fine SE 15 kV → 7.5 kV | registered | 13.3 | 0.00 → 0.27 | (7.4, 4.0) | 0.03 µm |
| polymer fine EDS → SE | **nominal** | 4.5 | — | stage coords | — |
| polymer broad AFM/FIRE → SE | registered (moderate) | 11.1 | 0.02 → 0.23 | (2.1, −0.9) | 0.39 µm, 6/16 tiles |
| wire EDS 60 µm → SE | registered | 10.3 | 0.05 → 0.65 | (1.3, 0.3) | 0.07 µm |
| wire AFM 20 µm → SE | registered (wide nested search) | 15.9 | 0.02 → grad 0.51 | (−5.5, −18.5) | 0.07 µm, 10/10 tiles |

BSD height vs AFM (`report/height/summary.md`; nm):

| field | AFM RMS | ours CV RMSE | ours r | instrument SfS RMSE (as stored) | SfS r | σ noise | σ calib | σ model (edges / off) |
|---|---|---|---|---|---|---|---|---|
| brass | 39 | 28 | 0.65 | 29 (19 with 1 AFM gain, CV) | 0.87 | 1.8 | 5.1 | 54 / 24 |
| polymer fine | 12.5 | 12.0 | 0.48 | 9.3 | 0.65 | 3.1 | 3.8 | 37 / 8 |
| polymer broad | 48 | 33 | 0.56 | 61 | 0.85 | 5.9 | 8.9 | 37 / 31 |

**Team decision (15 Dec): use the instrument SfS rescaled with AFM as the height product.**
`corrai.height_from_bsd.sfs_calibration.calibrate_sfs` fits `z_AFM = g·z_SfS + quadratic background`
in the overlap, with 2-fold spatial CV and per-pixel σ (noise, conservative gain uncertainty, model term
on/off composition edges). Outputs: `report/height/<field>/sfs_*` and `report/height/sfs_summary.md`.

| field | gain g | CV-half gains | transferable | raw SfS RMSE | rescaled CV RMSE | CV r | our 4-quadrant model CV RMSE |
|---|---|---|---|---|---|---|---|
| brass | 0.62 ± 0.07 | 0.68 / 0.60 | yes | 29 | **19** | 0.87 / 0.93 | 28 |
| polymer fine | 1.06 ± 0.34 | 0.53 / 1.20 | **no** | 9.3 | 10.1 | 0.71 / 0.39 | 12.0 |
| polymer broad | 0.51 ± 0.32 | 0.46 / 1.11 | **no** | 61 | 55 | 0.86 / 0.87 | 33 |

Brass: clear win (the inclusion pit depth is now recovered). Polymer: the SfS *shape* is good
(r ≈ 0.86 on the broad field) but the gain differs by ×2 between the two halves of the overlap, so
the absolute scale does not transfer; a per-phase gain (Otsu on BSD composition) did not help, and a
quadratic background only partly (broad 63 → 55 nm). Treat polymer BSD heights as relative.

Metadata (BSD height sidecars, `pipeline_string`): the SfS processor stores detector geometry
(inner/outer radius 3 / 9.35, height offset 2.8, signal offset 0.048, quadrant azimuths NE 225°,
NW 45°, SE 315°, SW 135°, geometric correction on, slope gain 1) followed by an "Auto Adjust" step;
working distance ≈ 15.5–15.9 mm. Enough in principle for a physics-based tilt model; not pursued
(BSD is semi-quantitative).

Take-aways for our own 4-quadrant model: the first-order linear quadrant model recovers coarse shape, but the dominant error is
**model error at composition edges and steep features** (e.g. the brass inclusion pit is under-
estimated), not detector noise. The instrument's saved shape-from-shading has better shape fidelity
(higher r) but an unreliable absolute scale; our AFM-calibrated model has the better absolute scale
on the polymer broad field. Wire: no BSD in the package, so no BSD height is possible.

## Decisions and open questions

* Wire AFM (resolved 15 Dec): the 20 µm AFM scan is ≈(−5.5, −18.5) µm from its stored stage coordinates,
  outside the earlier 4 µm (and 15 µm exploratory) search. With a 22 µm search **and** ≥90 % overlap
  required (the scan is nested inside the 60 µm SE field), one peak clearly wins (watershed-mask NCC 0.61
  vs ≤0.35 at the next-best positions within 25 µm; PSR ≤5.7 for all 7 flipped/rotated AFM
  orientations, so the scan orientation is right); intensity, gradient and watershed
  proxies agree within 0.2 µm, and the top-left scratch lines up. The earlier (−9.8, +7.0) µm candidate
  was a partial-overlap edge position on the quasi-periodic filament lattice.
* Search radius per sample (brass 15, polymer 8, wire 4 µm; wire AFM 22 µm with `min_overlap` 0.9) is
  set in `scripts/run_registration.py`. `RegConfig.search_radius_um` and `min_overlap` accept
  per-group dicts.
* Watershed segmentation proxy (`corrai/registration/segment.py`, kinds `ws_mask` / `ws_boundary`):
  Otsu foreground + distance-transform watershed, then the smoothed mask (or boundaries) is
  correlated. It compares *where* objects are, not their contrast. On the wire AFM it finds the same
  shift independently (PSR 11.5, consensus 1.0, highest NCC 0.57) but the plain gradient proxy has the
  higher PSR; `ws_boundary` is weak (modalities split objects differently). Enabled for the wire only;
  add `"ws_mask"` to `RegConfig.kinds` to use it elsewhere.
* Shared-frame checks: BSD quadrants show ±1–3 px apparent shifts against SE in *different
  directions per quadrant*, consistent with directional shading moving edge positions, not
  misregistration. They are therefore not corrected.
* Defaults for calibration were chosen with `scripts/experiments/calibration_variants.py`
  (held-out CV only) on these same samples: mild selection bias.
