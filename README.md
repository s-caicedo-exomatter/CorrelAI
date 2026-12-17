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
maps (`report/height/*/maps.npz`, `report/composition/*/maps.npz`) are not versioned; `python scripts/run_height.py`
and `python scripts/run_composition.py` regenerate them.

## Layout

```
Data/                 the three datasets (not versioned; see "Data structure" above)
config/landmarks.json manual registration landmarks (safeguard when cross-correlation is not reliable)
corrai/
  loaders/            JSON sidecars + TIFF/NumPy -> Sample / Field / Channel / SpectralCube
  registration/       metadata init -> masked-NCC search -> MI refinement -> drift check
  height_from_bsd/    4-quadrant BSD -> slopes -> height, AFM calibration & comparison
  uncertainty/        noise model (Immerkær), delta method, Monte Carlo propagation
  features/           feature schema, topographic detection, ranking, measurement plan, queries
  composition/        EDS maps, BSD vs EDS, compositional vs topographic contrast, phase maps (see its README)
  ask/                questions in plain language: tools over the reports + Claude tool use + offline fallback
  workflow/           measurement loop: plan steps simulated with existing data (crop at stage position, register)
  describe/           task 4: describes loop results (methods, signals, validation, confidence) for Python / LLMs
scripts/
  run_registration.py   all samples -> report/registration/
  run_height.py         all BSD fields -> report/height/
  run_composition.py    composition analysis of all fields -> report/composition/ (metrics, figures, maps)
  run_features.py       relief + composition features (writes report/composition/*/features.json), survey mode,
                        measurement plans -> report/features/
  run_pipeline.py       the 5-step measurement loop -> report/pipeline/
  ask.py                questions in plain language -> answers from the reports (Claude or offline rules)
  run_descriptions.py   task-4 descriptions from report/pipeline/ -> report/descriptions/ (JSON + Markdown)
  make_colab_notebook.py  builds notebooks/CorrAI_full_pipeline_colab.ipynb (all code inlined) from the repo
  experiments/          calibration_variants.py, composition_studies.py (how defaults were chosen)
report/               generated JSON + figures (deterministic, shareable)
tests/                pytest; synthetic tests + real-data tests (skipped without data)
```

**Run everything in Google Colab:** [`notebooks/CorrAI_full_pipeline_colab.ipynb`](notebooks/CorrAI_full_pipeline_colab.ipynb)
([open in Colab](https://colab.research.google.com/github/s-caicedo-exomatter/CorrAI/blob/main/notebooks/CorrAI_full_pipeline_colab.ipynb)).
It contains all the code (nothing to clone) and only needs the data on Google Drive. After changing the code,
regenerate it with `python scripts/make_colab_notebook.py . notebooks/CorrAI_full_pipeline_colab.ipynb`.

Install and run:

```bash
pip install -r requirements.txt
# data goes in Data/ as described above (or point CORRAI_DATA elsewhere)
python -m pytest -q
python scripts/run_registration.py   # ~10 min on 2 CPU cores
python scripts/run_height.py         # ~4 min
python scripts/run_composition.py    # ~11 min
python scripts/run_features.py --material brass=metal --material polymer=polymer --material wire=metal   # ~10 min
python scripts/run_pipeline.py --material brass=metal --material polymer=polymer --material wire=metal   # ~4 min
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
   stage coordinates and is labelled `status: nominal`;
7. **safeguard → manual landmark**: when cross-correlation is not reliable (status `nominal`, or PSR < 6 with
   < 60 % top-5 consensus), the run lists the pair in `report/registration/landmark_requests.json` and writes
   `landmark_request_<sample>_<field>_<group>.png` (moving and reference images side by side with µm grids).
   Pick one feature visible in both, add its (x, y) in µm to `config/landmarks.json`, and re-run: the landmark
   becomes the initial guess and the automatic refinement runs in a small window around it (wire AFM example
   in that file).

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
| wire AFM 20 µm → SE | registered (wide nested search) | 15.9 | 0.02 → grad 0.51 | (−5.1, −18.9) at AFM centre, rot −2.5° | 0.07 µm, 10/10 tiles |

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

## Features (topography side) — `corrai/features/`

Work split (15 Dec): topography (BSD quadrants, SfS/AFM height, registration, relief features) here;
composition (BSD-comp + EDS) by Sebastian. Both produce `Feature` records (`features/schema.py`:
position in px and stage µm, bbox, area, properties, per-channel `evidence`, confidence, score,
recommendations, flags), so ranking, queries and the measurement plan work on both.

Topographic detection (`features/topography.py`), unsupervised:
relief = height − robust background (global plane removed, then a 3 µm Gaussian background
re-estimated without the outliers, so deep pits do not create fake halos); robust noise
σ = 1.4826·MAD; regions beyond 3σ → pit / protrusion, elongated (≥ 4:1, ≥ 2 µm) → groove / ridge.
Per feature: relief, extreme, volume, size, Rq inside/around, SNR vs the height σ map, AFM
confirmation where covered, and for each evidence map a local contrast (vs a ring) plus the
position within the field (percentile). Confidence combines detection SNR, the σ map, AFM
confirmation and the registration status.

Recommendations (`features/recommend.py`): not covered by AFM → AFM scan; smaller than ~10 AFM
pixels → high-resolution AFM; composition contrast → EDS point/map. Nearby AFM requests are merged
into one scan; times come from stored parameters (AFM 0.5 lines/s, EDS 0.5 s/pixel).
`query()` answers requests like the challenge example, and `roughness_advice()` says whether Rq can
be read from existing AFM or needs a new scan.

Height used: SfS × AFM gain (brass, polymer; polymer flagged *relative*); for the wire, the 20 µm AFM
itself (positions *nominal*). Demo evidence until the composition module lands: brass Cu/(Cu+Zn) from
the EDS cube; polymer FIRE stiffness; wire EDS Cu/Nb/Sn.

Results (`report/features/`, `summary.md`):

| field | features | plan | notable |
|---|---|---|---|
| brass | 27 pits, 8 protrusions | 11 steps, ~44 min AFM | inclusion pit −85 nm (AFM confirms, darker in BSD comp → EDS map); height uncorrelated with Cu fraction (r = 0.04): the phase boundary has no relief |
| polymer fine | 63 pits, 166 protrusions | 23 steps, ~22 min AFM | height anti-correlated with FIRE stiffness (r = −0.70): raised particles are softer |
| polymer broad | 11 | 6 steps, ~65 min AFM | relative heights only (gain not transferable) |
| wire | 14 (AFM) | 9 steps | feature #1 = the scratch (the registration landmark); after registration, height correlates with Nb (+0.63) and anti-correlates with Cu (−0.66), so recessed features are Cu-matrix channels |

Challenge example, brass: *"Cu-rich regions with notable relief, where to measure roughness"* →
4 features in the upper 40 % of Cu/(Cu+Zn) with |relief| ≥ 15 nm: three are already covered by AFM
(Rq read from it: 106, 13, 6 nm); one (T004, +16 nm, outside AFM) gets a 4 µm AFM scan at 20 nm/pixel.

## Survey mode (challenge workflow) — SE/BSD only for detection

`scripts/run_features.py` also runs a **survey mode**, which is the challenge's actual question: find
features from the fast channels only, then decide where to measure. AFM and EDS/FIRE are used
**only after detection**, as evidence and ground truth.

* **brass, polymer** — detection on the raw instrument SfS height (plane removed, relative units) and
  BSD composition edges (`features/survey.py: survey_relief(fld)` gives the relief map + a topography
  mask, reusable by the composition module).
* **wire** — no BSD, so SE only: Sebastian's watershed segmentation (`features/objects.py:
  detect_objects`) gives filament-bundle objects.
* **Validation** (`features/validate.py`): *precision* = survey features inside the AFM field that AFM
  confirms with the same sign; *recall* = AFM's own relief features (same 3σ robust threshold,
  ≥ 0.05 µm²) overlapped by a same-sign survey feature. Objects: fraction whose contrast vs the
  surrounding ring has the physically expected sign.
* **After AFM exists**: the SfS→nm gain can be applied (`relief_nm_if_calibrated`).
* **Material (optional, described by the user)**: `recommend(..., material=...)` /
  `run_features.py --material SAMPLE=TYPE` only changes how a composition contrast is confirmed:
  `metal` → EDS; `polymer` → **FIRE mechanical map** (PS and LDPE are both hydrocarbons, EDS cannot
  separate them); `nanostructure` → high-resolution AFM for features below the EDS resolution
  (0.9 µm at 15 kV, same value as the composition module), EDS above it. Not given → EDS, with a note saying what to describe.
  The challenge reports use `--material brass=metal --material polymer=polymer --material wire=metal`.

Results (`report/features/survey_summary.md`):

| field | survey channels | features | precision vs AFM | recall vs AFM |
|---|---|---|---|---|
| brass | BSD SfS + BSD comp | 35 | 63 % (12/19) | 34 % (11/32) |
| polymer fine | BSD SfS + BSD comp | 229 | 62 % (38/61) | 42 % (51/121) |
| polymer broad | BSD SfS + BSD comp | 11 | 67 % (2/3) | 29 % (5/17) |
| wire | SE only (watershed) | 183 objects | AFM raised in 13/13 objects | EDS: Nb-rich and Cu-poor in 171/171 |

Reading: about 2 in 3 survey features are real relief; the survey misses most small/shallow AFM
features (recall 30–40 %), which is expected from a BSD shading signal and is why the plan proposes
AFM scans on the top-ranked features. Survey and AFM thresholds are both 3σ of their own noise.

## The measurement loop — `scripts/run_pipeline.py`

The workflow of a real session, in five steps, with the existing data standing in for new measurements:

1. **Survey (SE + BSD only):** relief features (SfS) and composition features, both computed in memory
   (`corrai.composition.features.build_composition_features`: BSD objects and phases by rule, no relief classifier,
   no AFM/EDS). The loop reads nothing from `report/composition` or `report/features`.
   Fields: brass/main, polymer/fine, polymer/broad, wire/wire10 and wire/wire11. Wire11 (700 µm overview) has SE and
   EDS maps only, recorded in the SE frame: its EDS maps and points are cut out of those maps without registration (no
   stage offset to recover) and judged against reference phases from k-means (k = 3) on its 8 element maps (filament
   core, Cu stabiliser, mount): maps must hold two of them, points must land in a pure one. The wire (no BSD in the
   sample) uses its SE-only phases and their EDS plan from the same function, and AFM scans from the same SE phases
   (`corrai/composition/se_relief.py`): SE spots that stand out from their phase, and one height-step scan across each
   phase boundary, in the box of its EDS map. The SE watershed objects are counted for reference.
2. **Suggest:** the material-aware plan, made **before any slow measurement** (no AFM/EDS/FIRE used).
   Merged AFM/FIRE scans are capped at 10 µm per side (`--max-scan-um`; 500 lines at 20 nm ≈ 17 min).
3. **Measure + register (simulated, `corrai/workflow/simulate.py`):** each scanning instrument (AFM, FIRE)
   starts with one **coarse alignment scan** at its current position (`--alignment-scan-um`, default 20 µm at
   80 nm pixels ≈ 8 min), registered with the wide search, only to learn its stage offset: the offsets (up to
   19.6 µm on the wire) are larger than the planned scans, so a small first scan lands off target with too little
   structure to register. Then each step is cut out of the raw
   AFM / FIRE / EDS map **at the stage position** (so the real stage offset is in the crop) and registered
   to the survey frame like a new measurement. The full-map registration is the ground truth. Each
   instrument learns its stage offset from its first confidently registered scan and aims the next ones
   with it; a later weak local match keeps the predicted position, a weak first match gives no position
   (landmark request), as on the instrument.
4. **Validate:** a simulated AFM scan confirms a feature when, after removing the scan's plane, the
   feature's mean height has the survey's sign and exceeds 2σ/√n_eff. Wire AFM (`corrai/workflow/afm_checks.py`):
   an SE spot is confirmed when its relief beats 95 % of the same shape elsewhere in the scan (unsigned); a boundary
   scan when the phase-height step exceeds 3 standard errors. FIRE: stiffness contrast; brass EDS:
   Cu/(Cu+Zn) contrast. Wire EDS: a map is confirmed when the measured crop holds both Nb-rich and Cu-rich
   phases (each ≥ 20 %); a point spectrum, simulated from the exported element maps where the beam really
   lands (`corrai/workflow/eds_maps.py`), when it hits a pure phase (≥ 90 % within 0.45 µm), the same as at
   the planned spot.
5. **Display:** `report/pipeline/<field>.png` (plan on the survey image, outcome per step, position error
   with stage coordinates vs after registration) and `report/pipeline/summary.md`.

Results (`report/pipeline/summary.md`):

| field | plan steps (incl. alignment) | simulable | stage offset learned by the alignment scan | planned scans land off target, after learning | AFM confirms |
|---|---|---|---|---|---|
| brass | 25 | 10 | AFM 12.0 µm | 0.04 µm | 6 of 8 targeted features |
| polymer fine | 34 | 11 | AFM 4.7 µm, FIRE 4.9 µm | 0.26 µm | 2 of 2 |
| polymer broad | 12 | 3 | FIRE 2.4 µm | 0.34 µm | 1 of 1 |
| wire10 (SE only) | 23 | 9 | AFM 19.6 µm | 0.29 µm | 2 of 3 (an SE-dark spot is a −130 nm pit); EDS: 2 of 3 maps hold both phases, 3 of 3 points in the planned phase |
| wire11 (700 µm, SE only) | 31 | 10 | – (no AFM; EDS recorded with the survey) | – | –; EDS: 2 of 6 maps hold two reference phases, 4 of 4 points in the planned phase |

Without the alignment scan (`--alignment-scan-um 0`) the first small scan of each instrument has to learn the
offset: brass and polymer still work (scans then land within ~0.7 µm), but on the wire every AFM step lands
outside the existing scan and nothing can be checked. Most remaining steps cannot be simulated because they lie
outside the existing AFM/FIRE/EDS scans (the wire AFM covers 20 µm of the 60 µm field), are EDS point spectra on
a cube-based sample, or the crop has too few pixels to register (EDS maps at 0.44 µm/pixel). The AFM
confirmations are a check of the loop, not a statistic. The EDS map that misses the Cu phase on the wire is the
boundary between two SE phases that are both Nb-rich (the rim and the core of the filament bundles), the known
extra phase of the SE-only method (`corrai/composition/README.md`, *Fields without BSD*).

## Questions in plain language — `scripts/ask.py`

```bash
python scripts/ask.py "Cu-rich regions with notable relief in brass: where should I measure roughness?"
python scripts/ask.py --figure answer.png "Which protrusions in the polymer are softer?"
```

`corrai/ask` exposes the results as **tools** (`list_fields`, `find_features`, `feature_details`,
`measurement_plan`, `roughness`, `explain_contrast`, `loop_results`) that read the JSON reports. With
`ANTHROPIC_API_KEY` set and `pip install anthropic`, **Claude** (default `claude-sonnet-5-5`, `--model` or
`$CORRAI_MODEL` to change) picks the tools and their arguments and writes the answer; it is instructed to take
every number, position and feature ID from the tool results. Without a key, or with `--offline`, keyword rules
call the same tools (field, kind, relief threshold, Cu/Zn/Nb/Sn-rich, softer/stiffer, plan, loop, roughness).
`--figure` circles the features of the answer on the survey image. With Claude, the same question also gets the
reasoning a microscopist would add from the tool results, e.g. that the Cu enrichment of these features is only a
field-level ranking (no local EDS contrast), and that one 7.6 µm AFM scan (6.8 min) covers both uncovered
protrusions. Keep the key out of the code: an environment variable, or the Colab Secrets panel in the notebook.

The challenge example, offline:

```
brass/main: 5 feature(s) match (|relief| ≥ 15 nm, eds_Cu_fraction upper 40 %):
- brass-main-T001 (pit) at (528.8, -259.5) µm; relief -85 nm; AFM confirms; more Cu-rich than 63 % of the field
- brass-main-T002 (pit) at (520.7, -247.4) µm; relief -22 nm; AFM confirms; more Cu-rich than 77 % of the field
...
Where to measure roughness:
- brass-main-T001: use existing AFM, Rq = 105.91 nm from the registered AFM
```

## Beyond the hackathon: running the loop on an automated microscope

The loop never reads data files directly: every acquisition goes through `corrai.workflow.Instrument`
(`name`, `pixel_um`, `acquire(box_um, pixel_um) -> Acquisition`). In this repo `ReplayInstrument` replays the
hackathon maps (the box is cut from the raw map at the stage position, so the real stage offset is in it). An
automated, Python-controlled instrument (AFM/SPM, SEM-EDS or STEM) plugs in with a small adapter:

```python
from corrai.loaders.channel import Channel
from corrai.workflow import Acquisition, NotAvailable

class MyAFM:
    name = "AFM"
    pixel_um = 0.01                                   # finest pixel the instrument offers

    def acquire(self, box_um, pixel_um=None):
        x0, y0, w, h = box_um                         # stage µm, as planned by CorrAI
        if w > 90:                                    # e.g. beyond the scanner range
            raise NotAvailable("outside scan range", f"{w} µm box")
        img = my_controller.scan(x0, y0, w, h, pixel_um or 0.05)   # your instrument API
        ch = Channel(key="afm_height", sample="s", field="f", modality="AFM_HEIGHT", data=img, units="m",
                     extent_um=(x0, x0 + w, y0, y0 + h), path=None)
        return Acquisition({ch.key: ch})
```

`simulate_step(fld, step, {}, cfg, correction=..., instrument=MyAFM())` then registers the new scan on the
survey, learns or applies the stage offset, and the validation of step 4 scores it; without ground truth,
`error_um` is simply not reported. The natural next steps on the automated SPM/STEM platforms at UTK, ORNL and EPFL
are (1) running the alignment scan + planned scans live, (2) re-planning after each confirmed or rejected feature
(the plan is cheap to recompute from SE/BSD), and (3) replacing the fixed ranking by an acquisition function that
trades information gain against instrument time, e.g. Bayesian optimisation over the candidate features.

## Descriptions for task 4 — `corrai/describe/`

*"Describe which signals support each conclusion and how confidence changes across channels and scan
scales."*

The descriptions come from the measurement loop's own results, so they work for any sample the loop
runs on.
- **What the loop writes:** `run_pipeline.py` adds a `record` to each `report/pipeline/<sample>_<field>.json`. The record holds:
  - the field's channels, with their frame group, pixel size and field of view;
  - the full-map registrations used as ground truth;
  - the survey path (BSD, or SE when the sample has no BSD image);
  - every detection, planning, simulation and validation method used, with its parameters;
  - the features the plan targets, keeping their survey signals apart from reference evidence (AFM/EDS/FIRE), which the plan never uses.
- **Per-target results:** each simulated step stores its validation method, the channels it cut, and a per-target `member_results` (tested / confirmed, with values).
- **Building the file:** `python scripts/run_descriptions.py` (after `run_pipeline.py`) turns `report/pipeline/*.json` into
  `report/descriptions/descriptions.json`, plus `descriptions.md`, the same content rendered for reading.

For each field the file has:

| section | content |
|---|---|
| `data` | survey and measurement channels; which modalities were used to detect; full-map registration |
| `detection` | why this survey path; each method's description (from `corrai/describe/methods.py`, filled with the run's parameters) and what it found (features by method and kind) |
| `planning` | the planning methods and rules; every step with its reason and the survey signals of its targets |
| `validation` | how steps were simulated and scored; per step: outcome, crop size and channels, aim and registration error, the result |
| `confidence` | per detection method and per validation method: targets tested / confirmed → a level by a fixed rule (`methods.CONFIDENCE_RULE`: high ≥ 80 % of ≥ 3, medium 50–80 % or all of 1–2, low < 50 %, untested); per instrument: outcomes and errors |
| `findings` | sentences built only from these numbers |

Per sample, `across_fields` lists the same counts for each field with its survey pixel size and field of view (the scale comparison; e.g. polymer fine vs broad).

Method descriptions are written once, in `METHODS`, and describe what the code does. A new method needs a
`METHODS` entry and a line in `run_pipeline.py` that records it.

```python
from corrai.describe import load_descriptions, get_section, to_llm_context, TOOL_DEFINITION, run_tool
d = load_descriptions()
get_section(d, "wire", "wire10", "confidence")                 # dict
context = to_llm_context(d, samples=["polymer"], max_steps=10)  # Markdown for a prompt
# or as a tool the model calls: tools=[TOOL_DEFINITION]; answer with run_tool(d, tool_use.input)
```

## Descriptions for task 4 — `corrai/describe/`

*"Describe which signals support each conclusion and how confidence changes across channels and scan
scales."*

The descriptions come from the measurement loop's own results, so they work for any sample the loop
runs on.
- **What the loop writes:** `run_pipeline.py` adds a `record` to each `report/pipeline/<sample>_<field>.json`. The record holds:
  - the field's channels, with their frame group, pixel size and field of view;
  - the full-map registrations used as ground truth;
  - the survey path (BSD, or SE when the sample has no BSD image);
  - every detection, planning, simulation and validation method used, with its parameters;
  - the features the plan targets, keeping their survey signals apart from reference evidence (AFM/EDS/FIRE), which the plan never uses.
- **Per-target results:** each simulated step stores its validation method, the channels it cut, and a per-target `member_results` (tested / confirmed, with values).
- **Building the file:** `python scripts/run_descriptions.py` (after `run_pipeline.py`) turns `report/pipeline/*.json` into
  `report/descriptions/descriptions.json`, plus `descriptions.md`, the same content rendered for reading.

For each field the file has:

| section | content |
|---|---|
| `data` | survey and measurement channels; which modalities were used to detect; full-map registration |
| `detection` | why this survey path; each method's description (from `corrai/describe/methods.py`, filled with the run's parameters) and what it found (features by method and kind) |
| `planning` | the planning methods and rules; every step with its reason and the survey signals of its targets |
| `validation` | how steps were simulated and scored; per step: outcome, crop size and channels, aim and registration error, the result |
| `confidence` | per detection method and per validation method: targets tested / confirmed → a level by a fixed rule (`methods.CONFIDENCE_RULE`: high ≥ 80 % of ≥ 3, medium 50–80 % or all of 1–2, low < 50 %, untested); per instrument: outcomes and errors |
| `findings` | sentences built only from these numbers |

Per sample, `across_fields` lists the same counts for each field with its survey pixel size and field of view (the scale comparison; e.g. polymer fine vs broad).

Method descriptions are written once, in `METHODS`, and describe what the code does. A new method needs a
`METHODS` entry and a line in `run_pipeline.py` that records it.

```python
from corrai.describe import load_descriptions, get_section, to_llm_context, TOOL_DEFINITION, run_tool
d = load_descriptions()
get_section(d, "wire", "wire10", "confidence")                 # dict
context = to_llm_context(d, samples=["polymer"], max_steps=10)  # Markdown for a prompt
# or as a tool the model calls: tools=[TOOL_DEFINITION]; answer with run_tool(d, tool_use.input)
```

## Decisions and open questions


* Wire AFM (resolved 15 Dec): the **AFM centre** sits (−5.1, −18.9) µm from its stage position (≈19.6 µm),
  rotated −2.5°; because of the rotation the AFM top-left corner moves (−5.5, −18.5) µm (the
  `correction_vs_metadata_um_xy` in the reports). This is outside the default search windows. Default
  method: a 22 µm search with ≥ 90 % overlap required (the scan is nested in the 60 µm SE field), so
  partial-overlap edge positions on the quasi-periodic filament lattice cannot win (the earlier
  (−9.8, +7.0) µm candidate was one). One peak clearly wins (PSR 15.9; watershed-mask NCC 0.61 vs ≤ 0.35
  at the next-best positions within 25 µm; PSR ≤ 5.7 for all 7 flipped/rotated AFM orientations, so the
  orientation is right); intensity, gradient and watershed proxies agree within 0.2 µm.
  Two independent confirmations: (1) the manual landmark (scratch, feature wire-wire10-T001, at
  (25, 24) µm in the SE) followed by refinement gives the AFM centre at (−5.03, −18.87) µm and −2.65°,
  i.e. the two methods **agree within ≈ 0.1 µm / 0.1°**. It is kept as an inactive example in
  `config/landmarks.json` (key starts with `_`; an active landmark would replace the wide search with a
  2 µm window). (2) AFM height vs EDS Nb r = +0.63 and vs Cu r = −0.66 at the registered position
  (raised Nb filaments, recessed Cu matrix) vs r ≈ 0 at the stage position; this check is not used by
  the registration and is a real-data test (`tests/test_segment.py`). Scale is exactly the nominal
  20 µm, so the larger-looking filaments in AFM come from tip convolution, not a scan-size error.
* Search radius per sample (brass 15, polymer 8, wire 4 µm; wire AFM 22 µm with `min_overlap` 0.9) is
  set in `scripts/run_registration.py`. `RegConfig.search_radius_um` and `min_overlap` accept
  per-group dicts.
* Watershed segmentation proxy (`corrai/registration/segment.py`, kinds `ws_mask` / `ws_boundary`):
  Otsu foreground + distance-transform watershed, then the smoothed mask (or boundaries) is
  correlated. It compares *where* objects are, not their contrast. On the wire AFM it finds the same
  shift independently (PSR 11.5, consensus 1.0, highest NCC 0.57) but the plain gradient proxy has the
  higher PSR; `ws_boundary` is weak (modalities split objects differently). Enabled for the wire only;
  add `"ws_mask"` to `RegConfig.kinds` to use it elsewhere. Tried on polymer fine (round particles):
  FIRE → SE is then won by `ws_mask` (PSR 17.1 → 18.5) at the same shift (≤ 0.03 µm); AFM and SE do not
  change (`ws_mask` alone agrees within 0.05 µm except AFM x, 0.44 µm, plausibly tip-enlarged particles);
  EDS stays `nominal` (maps too noisy to segment). No gain in the final transforms, so polymer keeps
  intensity + gradient.
* Shared-frame checks: BSD quadrants show ±1–3 px apparent shifts against SE in *different
  directions per quadrant*, consistent with directional shading moving edge positions, not
  misregistration. They are therefore not corrected.
* Defaults for calibration were chosen with `scripts/experiments/calibration_variants.py`
  (held-out CV only) on these same samples: mild selection bias.
