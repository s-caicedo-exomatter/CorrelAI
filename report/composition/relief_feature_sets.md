# Relief classifier input features: effect on the composition workflow

Full pipeline run once per feature set (`CompositionConfig.relief_features`). Separation scores use out-of-fold probabilities on the labelled AFM pixels that have BSD contrast.

## 1. Relief model (spatial CV)

| field | features | balanced acc. | recall raised | recall pit | AUC relief vs flat |
|---|---|---|---|---|---|
| brass/main | BSD-only | 0.59 | 0.10 | 0.68 | 0.91 |
| brass/main | SE-only | 0.60 | 0.03 | 0.81 | 0.89 |
| brass/main | BSD+SE | 0.64 | 0.07 | 0.84 | 0.94 |
| polymer/broad | BSD-only | 0.68 | 0.73 | 0.34 | 0.92 |
| polymer/broad | SE-only | 0.56 | 0.46 | 0.24 | 0.85 |
| polymer/broad | BSD+SE | 0.69 | 0.78 | 0.31 | 0.92 |
| polymer/fine | BSD-only | 0.68 | 0.64 | 0.41 | 0.91 |
| polymer/fine | SE-only | 0.61 | 0.49 | 0.35 | 0.89 |
| polymer/fine | BSD+SE | 0.67 | 0.64 | 0.40 | 0.91 |

## 2. Separation of relief and composition vs AFM

| field | features | composition purity | relief leakage | composition kept | sign correct |
|---|---|---|---|---|---|
| brass/main | BSD-only | 0.73 | 0.19 | 0.66 | 0.91 |
| brass/main | SE-only | 0.77 | 0.17 | 0.75 | 0.97 |
| brass/main | BSD+SE | 0.82 | 0.13 | 0.76 | 0.98 |
| polymer/broad | BSD-only | 0.91 | 0.22 | 0.77 | 1.00 |
| polymer/broad | SE-only | 0.85 | 0.40 | 0.84 | 0.97 |
| polymer/broad | BSD+SE | 0.94 | 0.17 | 0.89 | 0.99 |
| polymer/fine | BSD-only | 0.91 | 0.19 | 0.74 | 0.99 |
| polymer/fine | SE-only | 0.86 | 0.32 | 0.83 | 0.92 |
| polymer/fine | BSD+SE | 0.90 | 0.21 | 0.79 | 0.99 |

## 3. Full field: share of valid pixels

| field | features | compositional | raised | pit |
|---|---|---|---|---|
| brass/main | BSD-only | 0.02 | 0.00 | 0.03 |
| brass/main | SE-only | 0.02 | 0.00 | 0.03 |
| brass/main | BSD+SE | 0.02 | 0.00 | 0.03 |
| polymer/broad | BSD-only | 0.16 | 0.05 | 0.00 |
| polymer/broad | SE-only | 0.15 | 0.05 | 0.01 |
| polymer/broad | BSD+SE | 0.15 | 0.06 | 0.01 |
| polymer/fine | BSD-only | 0.05 | 0.05 | 0.03 |
| polymer/fine | SE-only | 0.06 | 0.05 | 0.02 |
| polymer/fine | BSD+SE | 0.06 | 0.05 | 0.03 |

## 4. Phase map with the relief mask, composition objects

| field | features | phases | masked | phase vs EDS (EDS area) | near AFM relief | objects flagged relief | flagged that AFM sees as relief |
|---|---|---|---|---|---|---|---|
| brass/main | BSD-only | 2 | 0.09 | 0.92 | 0.86 | 1 | 0.00 |
| brass/main | SE-only | 2 | 0.13 | 0.90 | 0.81 | 1 | 0.00 |
| brass/main | BSD+SE | 2 | 0.09 | 0.91 | 0.84 | 0 | - |
| polymer/broad | BSD-only | 1 | 0.18 | - | - | 0 | - |
| polymer/broad | SE-only | 1 | 0.18 | - | - | 0 | - |
| polymer/broad | BSD+SE | 1 | 0.19 | - | - | 0 | - |
| polymer/fine | BSD-only | 1 | 0.20 | - | - | 33 | 0.75 |
| polymer/fine | SE-only | 1 | 0.18 | - | - | 21 | 1.00 |
| polymer/fine | BSD+SE | 1 | 0.18 | - | - | 27 | 1.00 |

## 5. Contrast map outside the AFM: share of contrast pixels whose type changes vs BSD-only

| field | SE-only | BSD+SE |
|---|---|---|
| brass/main | 0.31 | 0.22 |
| polymer/broad | 0.22 | 0.09 |
| polymer/fine | 0.26 | 0.13 |
