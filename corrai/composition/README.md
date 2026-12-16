# `corrai.composition`: composition from BSD and EDS

This package does composition analysis for the challenge: what the BSD contrast means (Task 1) and how to tell composition from topography. It is the counterpart of `height_from_bsd/`, but for composition instead of height.

The package builds on `corrai.loaders` and the registration results **without changing them**. Outside this folder, the branch changes only two things: it adds `scikit-learn` to `requirements.txt` and `pyproject.toml`, and it adds a notebook and a test file.

The work is walked through in `notebooks/01_composition.ipynb`, and the synthetic and real-data tests are in `tests/test_composition.py`.

## Modules

| Module | What it does |
|---|---|
| `lines.py` | X-ray line table (`LINES`), line energy for a given beam voltage (`line_energy`), detector resolution (`fwhm_eV`), and peak identification (`identify`). |
| `data.py` | `load_composition(root, sample)` returns one `CompositionField` per field. Each holds the BSD composition maps, the exported EDS maps, the EDS spectral cube, its per-pixel statistics, the point and cumulative spectra, and the brass maps resampled to the SEM grid. |
| `maps.py` | Element maps from the EDS cube (`element_map`, `element_maps_from_cube`): a peak window of ±0.6 FWHM, a linear background from side windows, normalisation by live time, and Poisson σ per pixel. Also the sum spectrum over a mask (`sum_spectrum`) and peak finding (`find_peaks`). |
| `bsd_contrast.py` | The four BSD quadrants combined: the sum, which is the instrument's BSD composition map, and the opposite-detector differences d1 = (NE−SW)/(NE+SW) and d2 = (NW−SE)/(NW+SE), which carry the directional shading from relief. It removes the gradient crosstalk (`remove_gradient_crosstalk`), sorts objects into compositional and topographic (`classify_objects`, `analyse_bsd_contrast`), and checks the objects against AFM height (`object_heights`). |
| `bsd_classifier.py` | A learned classifier that labels each pixel flat, raised or pit from multi-scale BSD features. Its training labels come from AFM (`afm_relief_labels`), and it is evaluated with spatially blocked cross-validation (`spatial_cv`). `contrast_map` combines its output with the BSD contrast into four classes: no contrast, compositional, raised and pit. |
| `phases.py` | Phase maps from BSD brightness: a relief mask (`relief_mask`), smoothing that skips masked pixels (`masked_smooth`), and brightness thresholds (`phase_map_by_contrast`). `choose_n_phases` picks the number of phases automatically. |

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

Run the tests with `python -m pytest tests/test_composition.py` (19 tests; the real-data tests are skipped when `Data/` is missing).

## Findings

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
- **Threshold.** The rule-based topographic cut (`d_peak ≥ 5`) was calibrated against AFM. My first guess of 8 was too strict.

### Learned relief classifier

| Test | Result |
|---|---|
| Within the polymer (spatial CV) | Balanced accuracy 0.64 (sum features only 0.60, difference features only 0.48). Relief vs flat at the same false-alarm rate: 0.52 of relief found, vs 0.31 for a threshold on \|d\|. |
| Polymer fine → broad field | 0.58 |
| Polymer broad → fine field | 0.61 |
| Brass (own CV) | 0.63 |
| Across materials (polymer → brass and brass → polymer) | Near chance (0.33–0.50) |

- **It does not transfer between materials.** The model learns each sample's appearance, for example "dark = raised" on the polymer but "dark inclusion = pit" on brass, rather than the shading physics alone. Treat it as a per-material tool that needs a little AFM for training.
- **Its relief-vs-flat output is still useful as a mask.** The brass-trained model still separates relief from flat on the polymer (ROC AUC 0.75–0.81, vs 0.90–0.92 within the polymer), and the polymer-trained model is a usable relief mask on brass.

### Phase maps from BSD brightness (brass, scored against the EDS phases)

The α/β step is about 0.3 % of the BSD signal, below the per-pixel noise, so it only shows after smoothing over about 0.5–1 µm.

| Method | Balanced accuracy vs EDS |
|---|---|
| Otsu threshold on all pixels, no relief mask | 0.53 (chance: the threshold separates the inclusion instead) |
| Relief mask + Otsu (2 phases) | 0.88–0.94 (learned masks 0.92–0.94) |
| AFM relief mask + 3 phases | 0.95 |
| **`n_phases="auto"`, no mask** | **0.99** |
| `n_phases="auto"` with a relief mask | 0.85–0.97 (AFM 0.97, learned 0.91–0.94) |

- **How `choose_n_phases` works.**
  1. Only phase interiors are used, the 50 % of pixels with the smallest brightness gradient. This keeps blurred boundaries and relief out of the fit.
  2. BIC proposes a number of phases, computed on an effective sample size (pixels / smoothing area) so it doesn't over-split.
  3. Each phase must pass four tests: separation (Ashman's D ≥ 2), a dip in the data histogram between phases, a minimum area, and spatial coherence (connected regions, not speckle).
- **Brass:** 2 phases under every mask, and under every threshold and smoothing variation tested.
- **Polymer:** mostly 1 phase. Its particles are well under a micron, so they are *objects* (see `classify_objects`), not phases at this scale.
- **The inclusion is not a third phase at this scale.** It covers 1.3 % of the field, and 76 % of it falls under the AFM relief mask; what remains is a thin rim, not a region of its own.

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
- Apply the phase recipe to the wire. For now only its exported maps are loaded.
- Apply k-factors to turn count fractions into wt %.
- Find relief features that encode the physics, for example differences calibrated per field against AFM slopes, so the classifier transfers between materials.
