# SE-only phases and EDS recommendations (fields without BSD)

Input to every method: the SE image only. EDS (and AFM) only score the result. See `scripts/experiments/se_only_eds.py` and `corrai/composition/se_only.py`.

## Phase maps

| field | method | k | D | purity | ARI | ref. phases | boundary P / R / F1 | AFM nm by phase | s |
|---|---|---|---|---|---|---|---|---|---|
| wire/wire10 | EDS reference | 2 | | | | | | {0: -105.2, 1: 38.7} | |
| wire/wire10 | contrast | 2 | 3.96 | 0.89 | 0.60 | 2/2 | 0.86 / 0.65 / 0.74 | {0: -114.0, 1: 23.5} | 4.1 |
| wire/wire10 | texture | 2 | 2.04 | 0.90 | 0.65 | 2/2 | 0.93 / 0.80 / 0.86 | {0: -84.0, 1: 35.5} | 3.2 |
| wire/wire10 | watershed | 2 | 3.08 | 0.93 | 0.74 | 2/2 | 0.95 / 0.94 / 0.95 | {0: -101.3, 1: 32.2} | 1.9 |
| wire/wire10 | superpixel | 2 | 4.21 | 0.85 | 0.48 | 2/2 | 0.81 / 0.82 / 0.82 | {0: -67.4, 1: 40.0} | 5.2 |
| wire/wire10 | contrast+split | 2 | 3.96 | 0.89 | 0.60 | 2/2 | 0.86 / 0.65 / 0.74 | {0: -114.0, 1: 23.5} | 11.9 |
| wire/wire10 | texture+split | 3 | 2.04 | 0.90 | 0.43 | 2/2 | 0.71 / 0.81 / 0.76 | {0: -84.0, 1: 36.0, 2: 35.2} | 8.4 |
| wire/wire11 | EDS reference | 3 | | | | | |  | |
| wire/wire11 | contrast | 1 | 0.0 | 0.36 | 0.00 | 1/3 | nan / 0.00 / 0.00 |  | 2.5 |
| wire/wire11 | texture | 2 | 2.62 | 0.67 | 0.53 | 2/3 | 0.05 / 0.01 / 0.02 |  | 7.2 |
| wire/wire11 | watershed | 2 | 2.9 | 0.44 | 0.03 | 2/3 | 0.01 / 0.01 / 0.01 |  | 19.7 |
| wire/wire11 | superpixel | 2 | 2.4 | 0.68 | 0.55 | 2/3 | 0.14 / 0.05 / 0.08 |  | 79.9 |
| wire/wire11 | contrast+split | 1 | 0.0 | 0.36 | 0.00 | 1/3 | nan / 0.00 / 0.00 |  | 4.7 |
| wire/wire11 | texture+split | 4 | 2.31 | 0.92 | 0.70 | 3/3 | 0.15 / 0.21 / 0.17 |  | 17.8 |
| brass/main | EDS reference | 2 | | | | | |  | |
| brass/main | contrast | 1 | 0.0 | 0.51 | 0.00 | 1/2 | nan / 0.00 / 0.00 |  | 3.2 |
| brass/main | texture | 1 | 0.0 | 0.51 | 0.00 | 1/2 | nan / 0.00 / 0.00 |  | 5.2 |
| brass/main | watershed | 2 | 3.14 | 0.51 | -0.00 | 1/2 | 0.09 / 0.02 / 0.03 |  | 0.5 |
| brass/main | superpixel | 1 | 0.0 | 0.51 | 0.00 | 1/2 | nan / 0.00 / 0.00 |  | 0.7 |
| brass/main | contrast+split | 1 | 0.0 | 0.51 | 0.00 | 1/2 | nan / 0.00 / 0.00 |  | 6.3 |
| brass/main | texture+split | 1 | 0.0 | 0.51 | 0.00 | 1/2 | nan / 0.00 / 0.00 |  | 9.4 |
| brass/main | BSD (baseline) | 2 | nan | 0.90 | 0.63 | 2/2 | 0.45 / 0.48 / 0.46 |  | 0.0 |

## EDS plans

| field | method | plan | maps | map area µm² | 2-phase maps | points | pure points | ref. phases by points | ref. phases in maps |
|---|---|---|---|---|---|---|---|---|---|
| wire/wire10 | contrast | phases | 1 | 100 | 1/1 | 2 | 2/2 | 2/2 | 2/2 |
| wire/wire10 | texture | phases | 1 | 100 | 1/1 | 2 | 2/2 | 2/2 | 2/2 |
| wire/wire10 | watershed | phases | 1 | 100 | 1/1 | 2 | 2/2 | 2/2 | 2/2 |
| wire/wire10 | watershed | objects | 24 | 7168 | 23/24 | 0 | 0/0 | 0/2 | 2/2 |
| wire/wire10 | superpixel | phases | 1 | 100 | 0/1 | 2 | 2/2 | 2/2 | 2/2 |
| wire/wire10 | contrast+split | phases | 1 | 100 | 1/1 | 2 | 2/2 | 2/2 | 2/2 |
| wire/wire10 | texture+split | phases | 3 | 301 | 2/3 | 3 | 2/3 | 2/2 | 2/2 |
| wire/wire11 | contrast | phases | 0 | 0 | 0/0 | 0 | 0/0 | 0/3 | 0/3 |
| wire/wire11 | texture | phases | 1 | 96 | 0/1 | 2 | 2/2 | 2/3 | 1/3 |
| wire/wire11 | watershed | phases | 1 | 96 | 0/1 | 2 | 2/2 | 2/3 | 1/3 |
| wire/wire11 | watershed | objects | 870 | 177668 | 6/870 | 0 | 0/0 | 0/3 | 3/3 |
| wire/wire11 | superpixel | phases | 1 | 96 | 0/1 | 2 | 2/2 | 2/3 | 3/3 |
| wire/wire11 | contrast+split | phases | 0 | 0 | 0/0 | 0 | 0/0 | 0/3 | 0/3 |
| wire/wire11 | texture+split | phases | 6 | 576 | 2/6 | 4 | 3/4 | 3/3 | 2/3 |
| brass/main | contrast | phases | 0 | 0 | 0/0 | 0 | 0/0 | 0/2 | 0/2 |
| brass/main | texture | phases | 0 | 0 | 0/0 | 0 | 0/0 | 0/2 | 0/2 |
| brass/main | watershed | phases | 0 | 0 | 0/0 | 1 | 1/1 | 1/2 | 0/2 |
| brass/main | watershed | objects | 4 | 2173 | 3/4 | 0 | 0/0 | 0/2 | 2/2 |
| brass/main | superpixel | phases | 0 | 0 | 0/0 | 0 | 0/0 | 0/2 | 0/2 |
| brass/main | contrast+split | phases | 0 | 0 | 0/0 | 0 | 0/0 | 0/2 | 0/2 |
| brass/main | texture+split | phases | 0 | 0 | 0/0 | 0 | 0/0 | 0/2 | 0/2 |
