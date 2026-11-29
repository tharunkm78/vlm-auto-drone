# imp_dev: new vs old (5 paired cities, mode full)

Per city (repeats averaged):

| City | runs a/b | Survivors found (of 8) (old → new) | Correct actions (old → new) | False survivor alarms (old → new) | Hazards found (of 10) (old → new) | Hazard-flag precision (old → new) | False hazard flags (old → new) |
|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 6.00 → 7.00 | 5.00 → 6.00 | 0.00 → 0.00 | 8.00 → 9.00 | 0.57 → 0.67 | 6.00 → 5.00 |
| 2 | 1/1 | 6.00 → 4.00 | 6.00 → 4.00 | 0.00 → 0.00 | 6.00 → 9.00 | 0.35 → 0.69 | 11.00 → 4.00 |
| 3 | 1/1 | 6.00 → 6.00 | 4.00 → 5.00 | 0.00 → 0.00 | 8.00 → 9.00 | 0.53 → 0.60 | 8.00 → 6.00 |
| 4 | 1/1 | 5.00 → 8.00 | 5.00 → 8.00 | 0.00 → 0.00 | 8.00 → 8.00 | 0.53 → 0.69 | 7.00 → 4.00 |
| 5 | 1/1 | 6.00 → 6.00 | 4.00 → 5.00 | 0.00 → 0.00 | 9.00 → 9.00 | 0.60 → 0.64 | 6.00 → 5.00 |

| Metric | old (mean) | new (mean) | difference [95% CI over cities] | sign test p (cities) |
|---|---|---|---|---|
| Survivors found (of 8) | 5.80 | 6.20 | +0.40 [-1.00, +1.80] | 1.00 |
| Correct actions | 4.80 | 5.60 | +0.80 [-0.80, +2.20] | 0.38 |
| False survivor alarms | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 1.00 |
| Hazards found (of 10) | 7.80 | 8.80 | +1.00 [+0.20, +2.00] | 0.25 |
| Hazard-flag precision | 0.52 | 0.66 | +0.14 [+0.06, +0.24] | 0.06 |
| False hazard flags | 7.60 | 4.80 | -2.80 [-5.00, -1.20] | 0.06 |
| Street coverage | 1.00 | 1.00 | +0.00 [+0.00, +0.00] | 1.00 |
| Crashes | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 1.00 |
| Mission time (min) | 22.79 | 23.57 | +0.78 [+0.13, +1.28] | 0.38 |

Files: 10 reports (sar_report_sar_city_1_20261107_192602.json, sar_report_sar_city_1_20261107_231030.json, sar_report_sar_city_2_20261107_195126.json, sar_report_sar_city_2_20261107_201715.json, sar_report_sar_city_3_20261107_204119.json, sar_report_sar_city_3_20261107_210642.json, sar_report_sar_city_4_20261107_213216.json, sar_report_sar_city_4_20261107_215911.json, sar_report_sar_city_5_20261107_222316.json, sar_report_sar_city_5_20261107_224656.json)
