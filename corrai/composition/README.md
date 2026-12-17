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
python scripts/experiments/relief_feature_sets.py      # ≈ 12 min → report/composition/relief_feature_sets.{json,md,png}
python scripts/experiments/se_only_eds.py              # ≈ 3.5 min → report/composition/se_only_eds.{json,md,png}
```

The relief classifier's input features are a setting; see [Relief classifier input features](#relief-classifier-input-features-bsd-se-bsdse). Choices: `bsd`, `se`, `bsd+se`.

- By default it is BSD-only.
- With the optional `--material SAMPLE=TYPE` (same types as `run_features.py`), the set is chosen per sample: `metal` → `bsd+se`, `polymer` → `bsd`, `nanostructure` → `bsd` (not tested on our data). Example: `python scripts/run_composition.py --material brass=metal --material polymer=polymer`. The material is also written to `metrics.json`.
- `--relief-features bsd|se|bsd+se` sets it for every sample and overrides `--material` (in code: `CompositionConfig(relief_features=...)`, or `pipeline.relief_features_for(material)`).

`--material` has to be given to both scripts: `run_composition.py` uses it to choose the relief classifier input, `run_features.py` to choose how composition contrast is confirmed (EDS or FIRE).

The pipeline needs the registration results in `report/registration/` (from `scripts/run_registration.py`). It writes, like the height pipeline:

| File | Content |
|---|---|
| `report/composition/summary.md`, `summary.json` | One row per field with the key numbers. |
| `<sample>_<field>/metrics.json` | All metrics of the field, per stage, plus the configuration. |
| `<sample>_<field>/*.png` | One figure per stage: `eds`, `bsd_vs_eds`, `contrast`, `relief`, `phases` (BSD fields), or `wire` (fields without BSD). |
| `<sample>_<field>/features.json`, `se_phases.png` | Written by `scripts/run_features.py`, not by this runner: compositional objects and phase regions as `Feature` objects (`corrai/features/schema.py`) with their EDS recommendations, AFM/EDS evidence and validation; for fields without BSD, the SE image, SE phase map and EDS plan. |
| `<sample>_<field>/maps.npz` | Maps on the reference grid: BSD sum, object classes, P(relief) in %, contrast type, phase maps, relief masks, EDS Cu fraction on the BSD grid (reference, for checks). Not versioned (regenerate with the script). |
| `studies.md`, `studies.json` | The comparisons behind the choices (feature sets, transfer, brass crop, mask variants, sensitivity). |
| `se_only_eds.{md,json,png}` | SE-only phase methods for fields without BSD, scored against EDS (wire10, wire11, brass). |
| `relief_feature_sets.{md,json,png}` | Effect of the relief classifier's input features (BSD-only, SE-only, BSD+SE) on the whole workflow. |

**Pipeline stages** (`pipeline.run_sample`), per field:

1. **EDS** (fields with a cube): cube consistency, peaks, element maps with Poisson σ.
2. **BSD vs EDS** (brass): EDS phases from the Cu count fraction, the BSD step between them, and the correlation registered vs at the stage position.
3. **Particles vs matrix** (polymer fine): EDS averaged over BSD-bright/dark particles vs the matrix.
4. **Contrast** (fields with 4 BSD quadrants): sum and differences, crosstalk removal, object classes, AFM height per object.
5. **Relief classifier** (per sample, fields with AFM): spatial CV per field, then one model trained on all fields of the sample; contrast-type maps.
6. **Phases:** automatic number of phases without and with the relief mask; scored against EDS on brass.
7. **Features:** not a stage of `run_sample` any more. Compositional objects and phase regions with their EDS recommendations are built by `features.build_composition_features` from SE/BSD only (see [Composition features](#composition-features-bsd-decides-afmeds-are-evidence)); `scripts/run_features.py` adds the AFM/EDS evidence and the validation, and `scripts/run_pipeline.py` calls it without them.
8. **Wire:** exported EDS maps only (no cube, no BSD quadrants).
9. **SE only** (only for samples with no BSD image in any field, i.e. the wire: wire10, wire11; a sample with BSD keeps the BSD path, and its SE-only fields such as the brass survey are not analysed): phases from the SE image alone with `texture+split` (`CompositionConfig.se_only_method`; SE area-averaged to `se_only_pitch_um` = 0.06 µm), The EDS plan from these phases (same rules as for BSD) is built by `features.build_composition_features`; `run_features.py` writes it to `features.json` with `se_phases.png` and merges it into the wire's combined plan like the BSD features. See [Fields without BSD](#fields-without-bsd-se-only-phases-and-eds-plan-wire).

## Modules

| Module | What it does |
|---|---|
| `lines.py` | X-ray line table (`LINES`), line energy for a given beam voltage (`line_energy`), detector resolution (`fwhm_eV`), and peak identification (`identify`). |
| `data.py` | `load_composition(root, sample)` returns one `CompositionField` per field. Each holds the BSD composition maps, the exported EDS maps, the EDS spectral cube, its per-pixel statistics, the point and cumulative spectra, and the brass maps resampled to the SEM grid. |
| `maps.py` | Element maps from the EDS cube (`element_map`, `element_maps_from_cube`): a peak window of ±0.6 FWHM, a linear background from side windows, normalisation by live time, and Poisson σ per pixel. Also the sum spectrum over a mask (`sum_spectrum`) and peak finding (`find_peaks`). |
| `bsd_contrast.py` | The four BSD quadrants combined: the sum, which is the instrument's BSD composition map, and the opposite-detector differences d1 = (NE−SW)/(NE+SW) and d2 = (NW−SE)/(NW+SE), which carry the directional shading from relief. It removes the gradient crosstalk (`remove_gradient_crosstalk`), sorts objects into compositional and topographic (`classify_objects`, `analyse_bsd_contrast`), and checks the objects against AFM height (`object_heights`). |
| `bsd_classifier.py` | A learned classifier that labels each pixel flat, raised or pit from multi-scale BSD features. Its training labels come from AFM (`afm_relief_labels`), and it is evaluated with spatially blocked cross-validation (`spatial_cv`). `contrast_map` combines its output with the BSD contrast into four classes: no contrast, compositional, raised and pit. |
| `se_only.py` | Phases and EDS plan from the SE image alone, for fields without BSD (the wire): `se_phases(method, …)` with `contrast`, `texture`, `watershed`, `superpixel`, `contrast+split`, `texture+split`; `se_eds_plan` applies the same EDS rules as the BSD path. The pipeline uses `texture+split` (`pipeline.se_only_stage`); the methods are compared in `scripts/experiments/se_only_eds.py`. `plot_se_only` draws the figure. |
| `se_relief.py` | AFM recommendations for fields without BSD, from the SE phases: `se_relief_candidates` (SE spots that stand out from their phase → AFM topography scans) and `boundary_step_scans` (one scan across each SE phase boundary, in the EDS map's box, to measure the height step). Used by `scripts/run_pipeline.py`; checked with `corrai/workflow/afm_checks.py`. See [AFM recommendations without BSD](#afm-recommendations-without-bsd-wire). |
| `se_features.py` | Multi-scale SE features for the same classifier (`se_features`): brightness, local contrast, signed gradient (slope direction to the SE detector), gradient magnitude, Hessian, local std; `stack_features` combines them with the BSD features. The pipeline picks the set with `relief_features` (`pipeline.RELIEF_FEATURE_SETS`). |
| `phases.py` | Phase maps from BSD brightness: a relief mask (`relief_mask`), smoothing that skips masked pixels (`masked_smooth`), and brightness thresholds (`phase_map_by_contrast`). `choose_n_phases` picks the number of phases automatically. |
| `pipeline.py` | The stages above (`run_sample`, one function per stage) and the AFM pair on the BSD grid (`afm_on_grid`). |
| `plots.py` | The report figures, one per stage, and the EDS plan figure used by `run_features.py` (`plot_eds_plan`). |
| `features.py` | BSD-only composition features in the shared `Feature` schema: `object_features` (compositional objects) and `phase_features` (phase regions), with EDS point/map recommendations; `validate_features` (check against AFM/EDS); `build_composition_features` (all features of one field from SE/BSD, optional classifier and AFM/EDS evidence); `feature_from_dict` reads `features.json` back. |

## Composition features: BSD decides, AFM/EDS are evidence

**Detection and recommendations use only the electron images.** The features (position, size, kind, score, confidence) and every recommendation come from the BSD quadrants (sum = composition contrast, opposite-detector differences = relief shading) by rules (objects: contrast in the sum beyond 4σ, sorted by the shading peak; phases: automatic BSD brightness phases without relief mask). The relief classifier is not used: it is trained on the AFM of the sample it is applied to. `build_composition_features` accepts its prediction (`p_relief`) only for studies such as `scripts/experiments/relief_feature_sets.py`. Where AFM or EDS exist, `run_features.py` attaches them as **evidence** (`afm`, `eds_Cu_fraction_net`, `eds_coverage`), and they never change a recommendation, so a new field with only SE/BSD gets the same plan. `validate_features` summarises how the BSD-only features compare with AFM and EDS (`features.json` → `validation`).

| Kind | What it is | BSD evidence | Reference evidence (if available) |
|---|---|---|---|
| `compositional_bright` / `compositional_dark` | BSD objects classed as composition (contrast in the sum, no relief dipole) | `bsd_composition` (contrast vs ring, σ), `bsd_shading` (dipole); `relief_classifier` (P(flat/raised/pit)) only in studies | `afm` (coverage, mean/extreme height, verdict), `eds_Cu_fraction_net` (local contrast, level in field) |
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

Run the tests with `python -m pytest tests/test_composition.py` (31 tests; the real-data tests are skipped when `Data/` is missing).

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

### Relief classifier input features: BSD, SE, BSD+SE

The SE image adds relief information that BSD mixes with composition: the SE yield depends on the surface tilt and rises at edges, and only weakly on atomic number. Three classifiers, same model, AFM labels and folds, different inputs (44 BSD features, 36 SE features, 80 together). Full pipeline per feature set in `relief_feature_sets.md`; within-field and transfer comparison in the sandbox notebook.

**The relief model itself** (spatial CV, balanced accuracy):

| Field | BSD-only | SE-only | BSD+SE |
|---|---|---|---|
| brass/main | 0.59 | 0.60 | **0.64** (pits found 0.68 → 0.84) |
| polymer/fine | **0.68** | 0.61 | 0.67 |
| polymer/broad | 0.68 | 0.56 | **0.69** |

Transfer: SE does not fix the transfer between materials (polymer → brass stays at chance for all three), and adding SE makes the transfer between the two polymer fields worse (broad → fine 0.64 → 0.55), because their SE images differ.

**In the workflow: separating relief from composition.** On the AFM pixels with BSD contrast (out-of-fold, against AFM):

| Field | Features | Composition purity | Relief leakage | Composition kept | Sign correct |
|---|---|---|---|---|---|
| brass/main | BSD-only | 0.73 | 0.19 | 0.66 | 0.91 |
| | SE-only | 0.77 | 0.17 | 0.75 | 0.97 |
| | **BSD+SE** | **0.82** | **0.13** | **0.76** | **0.98** |
| polymer/fine | **BSD-only** | **0.91** | **0.19** | 0.74 | 0.99 |
| | SE-only | 0.86 | 0.32 | 0.83 | 0.92 |
| | BSD+SE | 0.90 | 0.21 | 0.79 | 0.99 |
| polymer/broad | BSD-only | 0.91 | 0.22 | 0.77 | 1.00 |
| | SE-only | 0.85 | 0.40 | 0.84 | 0.97 |
| | **BSD+SE** | **0.94** | **0.17** | **0.89** | 0.99 |

*Purity*: share of pixels called compositional that AFM sees as flat. *Leakage*: share of AFM-relief contrast pixels wrongly called compositional. *Kept*: share of AFM-flat contrast pixels called compositional. *Sign correct*: raised vs pit right.

- **BSD+SE separates best on brass and on polymer broad**: purer composition, less relief leaking in, more composition kept. On polymer fine it is a trade-off (keeps more composition, leaks a little more relief).
- **SE-only lets too much relief through on the polymer** (leakage 0.32–0.40): it calls bumps compositional.
- **Phase maps do not change**: with the relief mask, the brass phase map vs EDS (whole EDS area) is 0.92 / 0.90 / 0.91 (BSD / SE / BSD+SE); the default phase map uses no mask (0.96 on the same area, 0.991 on the AFM area) and does not depend on the relief model.
- **The EDS plan does not change**: recommendations come from BSD object size and grouping, not from the relief model.
- **Relief flags on compositional objects** (polymer fine): BSD-only flags 33 objects, of which AFM confirms 75 % as relief where it covers them; BSD+SE flags 27, SE-only 21, all confirmed where covered (few objects).
- **Outside the AFM the maps differ**: 9–22 % of contrast pixels change type with BSD+SE vs BSD-only, 22–31 % with SE-only. This cannot be checked without AFM.

**Recommendation:** keep BSD-only as the default (best on polymer fine, transfers best between fields); use `bsd+se` for brass-like samples (metal, scratches, sharp edges) and when the model is trained on the same field it is applied to. Do not use SE-only. This is what `--material` does: `metal` selects `bsd+se`, every other material and no material keep `bsd`. One CV split and one seed: differences of 0.01–0.02 are within the noise.

### Fields without BSD: SE-only phases and EDS plan (wire)

The wire has SE, AFM and EDS but no BSD, so the BSD path gives it no phase map and no EDS plan. `se_only.py` finds phases in the SE image alone and plans EDS with the same rules: one map across each phase boundary, one point per phase, and objects grouped within 5 µm into maps of at most 20 µm. `scripts/experiments/se_only_eds.py` scores the methods against EDS, which no method uses.

Fields:

- wire10: 60 µm, Nb filaments vs Cu matrix.
- wire11: 700 µm overview with filament core, Cu stabiliser and mount.
- brass: BSD ignored, to test SE-only where BSD exists.

Purity = each found phase mapped to its majority EDS phase; bF1 = boundary F1 within 0.5 µm; "plan OK" = every boundary map holds 2 EDS phases and every point is pure:

| field | contrast | texture | watershed | superpixel | texture+split | BSD |
|---|---|---|---|---|---|---|
| wire10 (2 EDS phases) | k=2, purity 0.89, bF1 0.74, plan OK | k=2, 0.90, 0.86, plan OK | **k=2, 0.93, 0.95, plan OK** | k=2, 0.85, 0.82, map not 2-phase | k=3 (boundary band), 0.90, 0.76 | – |
| wire11 (3 EDS phases) | k=1 (no plan) | k=2 (mount vs wire), 0.67 | k=2, 0.44; 870 object maps | k=2, 0.68; 85 s | **k=4, 0.92, all 3 phases sampled by pure points** | – |
| brass (2 EDS phases) | k=1 | k=1 | pit only | k=1 | k=1 | k=2, 0.90 |

- **wire10:** every method finds the filament bundles. Watershed traces the boundaries best. Contrast, texture and watershed give the same plan: 1 boundary map and 2 pure points, one in each EDS phase. Watershed's object plan (24 maps, 7200 µm² for a 3600 µm² field, overlapping) is not worth it on a repetitive microstructure. The SE phases are also AFM phases: the Nb filaments stand ≈ 140 nm above the Cu matrix (polishing relief). So SE sees composition here through relief and texture, not through atomic number.
- **wire11:** the core (SE 1.00 × median) and the Cu stabiliser (0.88) separate cleanly in SE. But the bright, broad, charging mount (1.3–4.8) dominates every one-level fit. Only recursive splitting of the texture mixture recovers all three phases. It also splits the Cu ring into two sub-phases, which gives 6 boundary maps, of which 2 cross a real EDS boundary. Watershed segments the mount texture into 870 maps.
- **brass:** without BSD no method sees α/β; watershed only finds the pit. SE-only is a fallback for samples whose phases differ in relief or texture. It does not replace BSD where the contrast is atomic number alone.
- **Points** sit at the spot of each phase farthest from any other phase. For **boundary maps**, phase islands smaller than a quarter of the box are merged first, so a speck cannot attract a map.
- **In the pipeline:** `texture+split` for the fields of samples without any BSD image (`pipeline.BSD_MODALITIES`), because it is the only method that handles both the fine field and the overview.
  - wire10: 3 phases, 3 boundary maps and 3 points.
  - wire11: 4 phases, 6 boundary maps (10 µm, bunched at the top of the Cu ring) and 4 points.
  - Change it with `CompositionConfig(se_only_method=...)`.
- **Limits:**
  - The superpixel size (2 µm) was chosen on wire10; with 1–3 µm it finds 1–4 phases.
  - The texture mixture can turn a boundary band into an extra phase. Fitting it on phase interiors (as `choose_n_phases` does) made this worse (3 phases on wire10, 7 on wire11), so it was not kept.
  - One field per scale.

### AFM recommendations without BSD (wire)

Without BSD there is no SfS height, so the relief path gives the wire no AFM plan. `se_relief.py` plans two kinds of AFM topography scan from the SE phases, and `corrai/workflow/afm_checks.py` reads the scans.

| Recommendation | From SE | AFM check |
|---|---|---|
| **SE spot** (`se_dark_spot` / `se_bright_spot`), top 15 by \|z\|·√area, box ≥ 6 µm | brightness minus the phase's local background (phase-wise smooth, 1.5 µm) after 0.15 µm smoothing, \|z\| > 4 robust σ of that phase, area ≥ 0.2 µm², ≥ 0.4 µm from any phase boundary | plane + one offset per SE phase removed; the spot's mean minus its 0.5 µm ring beats 95 % of the same shape placed elsewhere in the scan (unsigned); the SE hypothesis dark = lower is reported |
| **Boundary step**, one per pair of touching SE phases, 10 µm, 50 nm pixels | same box as that pair's EDS boundary map | phase-height step from the same fit; measured when each phase fills ≥ 20 % of the scan, significant above 3 standard errors (texture σ, independent 0.3 µm patches) |

**Check on wire10**, using the full registered 20 µm AFM (sandbox; the loop itself cannot reach these places, see the main README):

- **SE-dark spots:** 5 of 6 are confirmed, as depressions of 68–153 nm (holes and gaps between filaments). The sixth is −58 nm, against a 59 nm threshold.
- **SE-bright spots:** all 3 are 18–36 nm bumps, within the texture. They are bright SE edges along a crack.
- **Sign:** all 9 candidates have the sign SE suggests.
- **Steps:** SE phase 1 (Cu matrix) is 68–135 nm below phases 2 and 3 in all 12 windows of 10 µm. Phases 2 and 3 (the rim and core of the filament bundles) differ by −11 to +44 nm.
- **Settings:** chosen on wire10. Coarser smoothing (0.25–0.4 µm) and larger areas leave almost no candidates.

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
