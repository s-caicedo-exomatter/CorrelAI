Survey mode: features detected from SE/BSD only; AFM/EDS/FIRE used afterwards for validation.

| field | survey_channels | n_features | precision_vs_afm | survey_in_afm | recall_vs_afm | afm_features | afm_gain_after | plan_steps |
|---|---|---|---|---|---|---|---|---|
| brass/main | BSD SfS height + BSD comp | 35 | 63% | 19 | 34% | 32 | 0.62 | 9 |
| polymer/fine | BSD SfS height + BSD comp | 229 | 62% | 61 | 42% | 121 | 1.06 | 19 |
| polymer/broad | BSD SfS height + BSD comp | 11 | 67% | 3 | 29% | 17 | 0.51 | 9 |
| wire/wire10 | SE only (watershed objects) | 183 | - | 13 | - | - | - | - |

Physical checks for SE-only objects (fraction with the expected contrast sign inside objects vs. surrounding matrix):
- wire/wire10: afm_height 100%, eds_Nb 100%, eds_Cu 100%
