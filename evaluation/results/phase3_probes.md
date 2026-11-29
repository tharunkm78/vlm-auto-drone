# Phase 3 — learned decisions on frozen VLM features

Train/select on dev cities (1-5, 16-20); numbers below are on test cities (6-15) only. AUC CIs: cluster bootstrap over cities.

## Person present (down camera)

frames: dev 5465 (371 positive, 10 cities), test 2674 (185 positive, 5 cities)

| method | auc | auc_lo | auc_hi | ap | ece | prec_at_thr | rec_at_thr | dev_loco_auc |
|---|---|---|---|---|---|---|---|---|
| zero-shot P(yes) | 0.951 | 0.926 | 0.975 | 0.870 | 0.074 | 0.716 | 0.870 |  |
| P(yes) + Platt (dev) | 0.951 | 0.926 | 0.975 | 0.870 | 0.016 |  |  |  |
| linear probe layer-1 (C=0.01) | 0.998 | 0.998 | 0.999 | 0.982 | 0.015 |  |  | 0.998 |
| linear probe layer-8 (C=0.01) | 0.999 | 0.998 | 0.999 | 0.984 | 0.012 |  |  | 0.998 |
| linear probe layer18 (C=0.01) | 0.999 | 0.998 | 0.999 | 0.984 | 0.014 |  |  | 0.998 |
| best probe layer-1 + Platt (dev) | 0.998 | 0.998 | 0.999 | 0.982 | 0.006 |  |  |  |

Model selection (dev cities only):
- layer-1: leave-one-city-out dev AUC by C = 0.001: 0.998, 0.01: 0.998, 0.1: 0.998, 1: 0.995
- layer-8: leave-one-city-out dev AUC by C = 0.001: 0.998, 0.01: 0.998, 0.1: 0.998, 1: 0.996
- layer18: leave-one-city-out dev AUC by C = 0.001: 0.998, 0.01: 0.998, 0.1: 0.998, 1: 0.996

**Best probe (layer-1, chosen on dev) minus zero-shot, test AUC:** +0.048 [+0.023, +0.073] (paired city bootstrap)

Decision gate: adopt the probe in flight only if this interval is above zero and wider than noise → **ADOPT**

## Hazards in view (forward camera, ≤ 20 m)

frames: dev 5465, test 2674


| method | auc | auc_lo | auc_hi | ap | ece | dev_loco_auc | positives | delta_auc_ci |
|---|---|---|---|---|---|---|---|---|
| fire: zero-shot letter prob | 0.717 | 0.562 | 0.833 | 0.306 | 0.025 |  | 122 |  |
| fire: probe layer18 (C=0.1) | 0.950 | 0.930 | 0.967 | 0.632 | 0.029 | 0.947 |  | [+0.110, +0.385] |
| flood: zero-shot letter prob | 0.401 | 0.350 | 0.505 | 0.025 | 0.104 |  | 88 |  |
| flood: probe layer18 (C=0.1) | 0.978 | 0.962 | 0.994 | 0.873 | 0.011 | 0.990 |  | [+0.489, +0.633] |
| gas: zero-shot letter prob | 0.763 | 0.667 | 0.849 | 0.138 | 0.068 |  | 120 |  |
| gas: probe layer18 (C=1) | 0.995 | 0.984 | 1.000 | 0.987 | 0.003 | 0.999 |  | [+0.150, +0.322] |
| collapse+debris: zero-shot letter prob | 0.349 | 0.315 | 0.382 | 0.150 | 0.435 |  | 557 |  |
| collapse+debris: probe layer18 (C=0.1) | 0.939 | 0.891 | 0.973 | 0.886 | 0.037 | 0.971 |  | [+0.536, +0.649] |
