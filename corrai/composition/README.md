# `corrai.composition`: composition from BSD and EDS

This package does composition analysis for the challenge: what the BSD contrast means (Task 1) and how to tell composition from topography. It is the counterpart of `height_from_bsd/`, but for composition instead of height.

The package builds on `corrai.loaders` and the registration results **without changing them**. Outside this folder the branch adds:
- `scikit-learn` to `requirements.txt` and `pyproject.toml`;
- the runner `scripts/run_composition.py` and the studies script `scripts/experiments/composition_studies.py`;
- the report `report/composition/`, the notebook `notebooks/01_composition.ipynb` (a guided read of the report) and `tests/test_composition.py`.

## Running it

```bash
python scripts/run_composition.py                      # ≈ 5 min → report/composition/
python scripts/experiments/composition_studies.py      # ≈ 8 min → report/composition/studies.{json,md}
```

The pipeline needs the registration results in `report/registration/` (from `scripts/run_registration.py`). It writes, like the height pipeline:

| File | Content |
|---|---|
| `report/composition/summary.md`, `summary.json` | One row per field with the key numbers. |
| `<sample>_<field>/metrics.json` | All metrics of the field, per stage, plus the configuration. |
| `<sample>_<field>/*.png` | One figure per stage: `eds`, `bsd_vs_eds`, `contrast`, `relief`, `phases` (BSD fields) or `wire`. |
| `<sample>_<field>/features.json` | Compositional objects and phase regions as `Feature` objects (`corrai/features/schema.py`), for ranking, queries and the measurement plan. |
| `<sample>_<field>/maps.npz` | Maps on the reference grid: BSD sum, object classes, P(relief) in %, contrast type, phase maps, relief masks, EDS Cu fraction on the BSD grid (reference, for checks). Not versioned (regenerate with the script). |
| `studies.md`, `studies.json` | The comparisons behind the choices (feature sets, transfer, brass crop, mask variants, sensitivity). |

**Pipeline stages** (`pipeline.run_sample`), per field:

1. **EDS** (fields with a cube): cube consistency, peaks, element maps with Poisson σ.
2. **BSD vs EDS** (brass): EDS phases from the Cu count fraction, the BSD step between them, and the correlation registered vs at the stage position.
3. **Particles vs matrix** (polymer fine): EDS averaged over BSD-bright/dark particles vs the matrix.
4. **Contrast** (fields with 4 BSD quadrants): sum and differences, crosstalk removal, object classes, AFM height per object.
5. **Relief classifier** (per sample, fields with AFM): spatial CV per field, then one model trained on all fields of the sample; contrast-type maps.
6. **Phases:** automatic number of phases without and with the relief mask; scored against EDS on brass.
7. **Features:** compositional objects and phase regions as `Feature` objects from BSD only, with EDS recommendations; AFM/EDS used only for the validation (`features.py`).
8. **Wire:** exported EDS maps only (no cube, no BSD quadrants).

## Modules

| Module | What it does |
|---|---|
| `lines.py` | X-ray line table (`LINES`), line energy for a given beam voltage (`line_energy`), detector resolution (`fwhm_eV`), and peak identification (`identify`). |
| `data.py` | `load_composition(root, sample)` returns one `CompositionField` per field. Each holds the BSD composition maps, the exported EDS maps, the EDS spectral cube, its per-pixel statistics, the point and cumulative spectra, and the brass maps resampled to the SEM grid. |
| `maps.py` | Element maps from the EDS cube (`element_map`, `element_maps_from_cube`): a peak window of ±0.6 FWHM, a linear background from side windows, normalisation by live time, and Poisson σ per pixel. Also the sum spectrum over a mask (`sum_spectrum`) and peak finding (`find_peaks`). |
| `bsd_contrast.py` | The four BSD quadrants combined: the sum, which is the instrument's BSD composition map, and the opposite-detector differences d1 = (NE−SW)/(NE+SW) and d2 = (NW−SE)/(NW+SE), which carry the directional shading from relief. It removes the gradient crosstalk (`remove_gradient_crosstalk`), sorts objects into compositional and topographic (`classify_objects`, `analyse_bsd_contrast`), and checks the objects against AFM height (`object_heights`). |
| `bsd_classifier.py` | A learned classifier that labels each pixel flat, raised or pit from multi-scale BSD features. Its training labels come from AFM (`afm_relief_labels`), and it is evaluated with spatially blocked cross-validation (`spatial_cv`). `contrast_map` combines its output with the BSD contrast into four classes: no contrast, compositional, raised and pit. |
| `phases.py` | Phase maps from BSD brightness: a relief mask (`relief_mask`), smoothing that skips masked pixels (`masked_smooth`), and brightness thresholds (`phase_map_by_contrast`). `choose_n_phases` picks the number of phases automatically. |
| `pipeline.py` | The stages above (`run_sample`, one function per stage) and the AFM pair on the BSD grid (`afm_on_grid`). |
| `plots.py` | The report figures, one per stage, and the EDS plan figure used by `run_features.py` (`plot_eds_plan`). |
| `features.py` | BSD-only composition features in the shared `Feature` schema: `object_features` (compositional objects) and `phase_features` (phase regions), with EDS point/map recommendations; `validate_features` (check against AFM/EDS); `feature_from_dict` reads `features.json` back. |

## Composition features: BSD decides, AFM/EDS are evidence

**Detection and recommendations use only the electron images.** The features (position, size, kind, score, confidence) and every recommendation come from the BSD quadrants (sum = composition contrast, opposite-detector differences = relief shading) and from the relief classifier's prediction, which also uses BSD alone (AFM supplied its training labels). Where AFM or EDS exist, they are attached as **evidence** (`afm`, `eds_Cu_fraction_net`, `eds_coverage`) but never change a recommendation, so a new field with only SE/BSD gets the same plan. `validate_features` summarises how the BSD-only features compare with AFM and EDS (`metrics.json` → `features.validation`).

| Kind | What it is | BSD evidence | Reference evidence (if available) |
|---|---|---|---|
| `compositional_bright` / `compositional_dark` | BSD objects classed as composition (contrast in the sum, no relief dipole) | `bsd_composition` (contrast vs ring, σ), `bsd_shading` (dipole), `relief_classifier` (predicted P(flat/raised/pit)) | `afm` (coverage, mean/extreme height, verdict), `eds_Cu_fraction_net` (local contrast, level in field) |
| `phase` | Connected regions of the automatic BSD phase map (≥ 2 phases) | `bsd_phase` (index, mean brightness); confidence from the phase separation D | `eds_Cu_fraction_net` (mean, std), `eds_coverage` |

**Recommendations** (settings in `CompositionConfig`; the EDS resolution, 0.9 µm, is an instrument setting, not EDS data):

| Situation (from BSD) | Recommendation |
|---|---|
| objects whose edges lie within 5 µm of each other form a group; a group wider than 20 µm is split greedily into sub-groups that fit in a 20 µm box; a (sub-)group of ≥ 3 objects, or one containing an object ≥ the EDS resolution | **one EDS map** over it (on its strongest member), at most 20 µm across |
| isolated object smaller than the EDS resolution (no other object within 5 µm) | **EDS point spectrum** at its centroid |
| each pair of touching phases | **one EDS map across their boundary**: a 10 µm box where both phases fill the most of it (each ≥ 30 %) |
| each phase | **one EDS point spectrum** at the deepest point of its largest region |
| classifier predicts relief (P > 0.7) | confidence × 0.7 and a flag: the BSD contrast may be partly shading |

**Current report and check against the references:**

| Field | Features | EDS recommendations | Check (evidence, not used for the plan) |
|---|---|---|---|
| brass | 28 dark objects, 5 phase regions | 6 maps (5 object groups of 3–9 objects, 1 phase boundary with 50 % / 50 %), 6 point spectra (4 isolated objects, 1 per phase) | AFM: 19 of 19 covered objects flat, so the BSD contrast is composition. The existing EDS map (0.44 µm pixels) shows none of the 28 objects. EDS per BSD phase: Cu fraction 0.687 (dark) vs 0.636 (bright). |
| polymer fine | 39 bright, 39 dark objects | 8 maps (6–20 µm; the 61-object group split into 5), no point spectra | AFM: 11 of 22 covered objects flat: composition calls on the polymer are weaker; 3 of 4 relief-flagged objects are relief. |
| polymer broad | none | – | – |

**Link to `corrai.features`.** `scripts/run_features.py` (`--composition report/composition`) passes the BSD phase map as `extra_evidence` (`bsd_phase`) to the relief detection, so queries such as `query(feats, kind=["pit", "groove"], evidence={"bsd_phase": 0.6})` work, and merges `features.json` with the relief features in `measurement_plan_combined` (each source's priorities rescaled by its top score). In the combined plan, EDS point spectra that fall inside a planned EDS map are dropped, except one representative per distinct BSD contrast level, compared across all maps of the field (contrasts ≥ 2σ apart, `--rep-contrast-sigma`). The point spectrum of each BSD phase and points outside every map are always kept. Each map lists the points it replaces (`covers`), and each representative lists the points it stands for (`represents`). The EDS steps are drawn on the BSD sum in `report/features/<sample>_<field>_eds.png` (`plots.plot_eds_plan`), next to the relief figures. Without `--material`, polymer fine goes from 15 point spectra to 4 (2 representatives, at −5.1σ and −2.8σ, standing for 11 others; 2 points outside any map); with `--material polymer=polymer` the relief side asks for FIRE maps instead, and no EDS point spectra remain (the 8 composition EDS maps do not depend on `--material`). On brass the point spectra go from 8 to 7. The relief-only `measurement_plan` is unchanged. P(relief) is not passed as extra evidence, because `recommend()` reads any local contrast as a composition hint.

## Quick start

```python
from corrai.loaders import load_sample
from corrai.composition import (load_composition, element_maps_from_cube, analyse_bsd_contrast,
                                phase_map_by_contrast, relief_mask)

comp = load_composition("Data", "brass")["main"]
print(comp.summary())
maps = element_maps_from_cube(comp.cube, ["Cu", "Zn"])           # net counts/s with σ per pixel

fld = load_sample("Data", "polymer").fields["fine"]
bc, objects = analyse_bsd_contrast(fld)                          # sum, differences, object classes
print(objects.counts())

# phase map: optional relief mask, then the number of phases is chosen automatically
pm = phase_map_by_contrast(bc.total, bc.valid, pitch_um=0.04, n_phases="auto")
print(pm.info["n_phases_choice"].summary())
```

Run the tests with `python -m pytest tests/test_composition.py` (24 tests; the real-data tests are skipped when `Data/` is missing).

## Findings

Numbers from `report/composition/` (pipeline) and `studies.md`.

### BSD sum vs composition map

The instrument's BSD composition map is exactly the mean of the four quadrants: the fitted weights are 0.250 each and the residual is about 1e-8, on both brass and the polymer. It therefore contains topography wherever the sum does.

### Brass (Cu–Zn), EDS vs BSD

- EDS shows two phases in diagonal bands, with a Cu count fraction of 0.69 vs 0.63. These are count fractions, not wt %, because no k-factors are applied yet.
- The Zn-rich phase is brighter in BSD, as expected from Z (Zn 30 > Cu 29). The step is tiny but significant: ΔBSD (Cu-rich − Zn-rich) = −0.0031 ± 0.0001, a 35σ difference.
- The correlation exists only after registration. Pixel by pixel, r = −0.43 with the registered EDS position vs −0.05 at the stage position.

### Polymer EDS

- Si from the substrate dominates. C and O have about 2 and 9 counts per pixel, so no single-pixel map can show their structure, with or without background removal.
- Averaged over particles vs the matrix, no element differs significantly: all differences are below 2.5σ. The polymer EDS is still at its nominal, unregistered position, so this is not yet a real test.

### BSD quadrants: compositional vs topographic contrast (polymer, checked with AFM)

- Relief shows as a dipole in the difference maps; composition changes only the sum.
- **Gradient crosstalk.** The differences also follow the brightness gradient (d ≈ a·∂x ln S + b·∂y ln S). AFM shows this is a mixture of an artefact on flat spots and real relief. Removing it makes the relief sign more reliable (11 of 14 objects agree with AFM, vs 12 of 19) but hides shallow pits.
- **The polymer's populations.** Sharp particles are raised by 40–80 nm. Bright round particles are shallow pits (about −20 nm on average), and their brightness is compositional. The diffuse dark spots are nearly flat dimples with rims.
- **Threshold.** The rule-based topographic cut (`d_peak ≥ 5`) was calibrated against AFM on the polymer, where 12 of 13 topographic objects are raised by more than 15 nm. My first guess of 8 was too strict.
- **The rule does not carry over to brass.** There only 2 of 33 "topographic" objects are raised; most are shallow scratches and pits. The cut encodes the polymer's raised particles, so each material needs its own AFM calibration.

### Learned relief classifier

| Test | Result |
|---|---|
| Within the polymer fine field (spatial CV) | Balanced accuracy 0.68 (sum features only 0.62, difference features only 0.49). Relief vs flat at the same false-alarm rate: 0.57 of relief found, vs 0.34 for a threshold on \|d\|. |
| Polymer broad field (spatial CV) | 0.68 |
| Polymer fine → broad field | 0.57 (sum features only 0.76) |
| Polymer broad → fine field | 0.64 (sum features only 0.68) |
| Brass (own CV) | 0.59 (≈ 0.4 without the inclusion: too few relief examples) |
| Across materials (polymer → brass and brass → polymer) | Near chance (0.32–0.47) |

- **It does not transfer between materials.** The model learns each sample's appearance, for example "dark = raised" on the polymer but "dark inclusion = pit" on brass, rather than the shading physics alone. Treat it as a per-material tool that needs a little AFM for training.
- **Its relief-vs-flat output is still useful as a mask.** The brass-trained model still separates relief from flat on the polymer (ROC AUC 0.77–0.83, vs 0.91–0.92 with each field's own CV), and the polymer-trained model is a usable relief mask on brass (AUC 0.87).

### Phase maps from BSD brightness (brass, scored against the EDS phases)

The α/β step is about 0.4 % of the BSD signal, below the per-pixel noise, so it only shows after smoothing over about 0.5–1 µm.

| Method | Balanced accuracy vs EDS |
|---|---|
| Otsu threshold on all pixels, no relief mask | 0.53 (chance: the threshold separates the inclusion instead) |
| Relief mask + Otsu (2 phases) | 0.88–0.96 (learned masks 0.93–0.96) |
| AFM relief mask + 3 phases | 0.95 |
| **`n_phases="auto"`, no mask** | **0.99** (0.995 away from relief, 0.95 within 1 µm of it) |
| `n_phases="auto"` with a relief mask | 0.85–0.97 (AFM 0.97, learned 0.93–0.96) |

These scores are for the AFM ∩ EDS area. Over the whole EDS area the pipeline's map scores 0.96; most misses are at the field edge.

- **How `choose_n_phases` works.**
  1. Only phase interiors are used, the 50 % of pixels with the smallest brightness gradient. This keeps blurred boundaries and relief out of the fit.
  2. BIC proposes a number of phases, computed on an effective sample size (pixels / smoothing area) so it doesn't over-split.
  3. Each phase must pass four tests: separation (Ashman's D ≥ 2), a dip in the data histogram between phases, a minimum area, and spatial coherence (connected regions, not speckle).
- **Brass:** 2 phases under every mask, and under every threshold and smoothing variation tested.
- **Polymer:** mostly 1 phase. Its particles are well under a micron, so they are *objects* (see `classify_objects`), not phases at this scale.
- **The inclusion is not a third phase at this scale.** It covers 1.35 % of the field, and 71 % of it falls under the AFM relief mask; what remains is a thin rim, not a region of its own.

### Recipe for a new sample

1. Optionally mask relief, using any relief-vs-flat detector.
2. Call `phase_map_by_contrast(..., n_phases="auto")`.
3. Check the table in `info["n_phases_choice"].summary()`.
4. Calibrate the phases against a few EDS points.

## Known limits

- **Registration.** Polymer EDS is still at its nominal position, and the broad-field AFM registration is weak (gradient NCC 0.22). Conclusions that rely on these are provisional.
- **Light elements.** C and O maps from a linear background are unreliable; O even goes negative.
- **The classifier's scope.** It only judges relief on scales below about 3 µm, because its AFM labels are high-passed at 3 µm. Its probabilities are not calibrated uncertainties.
- **`choose_n_phases`:**
  - A large, flat, unmasked relief feature counts as a phase.
  - A phase whose brightness varies strongly inside can fail the separation test despite a clear histogram gap. This happens with the dark region in the polymer broad field without a mask (D ≈ 0.9, dip 0.00).
  - A brightness drift about as large as the phase step makes it miss small phases.
- **Only one sample per material.** All results come from a single sample each of brass and the polymer, so re-validate on a new material.

## Not done yet

- Register the polymer EDS, then repeat the particle vs matrix comparison.
- Apply the phase recipe to the wire. For now only its exported maps are used; they are complementary (Nb vs Cu r ≈ −1 on wire10), so they are likely normalised fractions.
- Apply k-factors to turn count fractions into wt %.
- Find relief features that encode the physics, for example differences calibrated per field against AFM slopes, so the classifier transfers between materials.
