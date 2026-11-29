# p6_final: new vs old (5 paired cities, mode full)

Per city (repeats averaged):

| City | runs a/b | Survivors found (of 8) (old → new) | Correct actions (old → new) | False survivor alarms (old → new) | Hazards found (of 10) (old → new) | Hazard-flag precision (old → new) | False hazard flags (old → new) |
|---|---|---|---|---|---|---|---|
| 11 | 2/2 | 5.50 → 6.50 | 5.00 → 6.50 | 0.00 → 0.00 | 7.00 → 8.00 | 0.48 → 0.62 | 8.00 → 5.00 |
| 12 | 2/2 | 7.00 → 4.50 | 6.50 → 4.00 | 0.00 → 0.00 | 7.00 → 6.50 | 0.44 → 0.75 | 9.00 → 2.50 |
| 13 | 2/2 | 3.50 → 3.00 | 3.50 → 1.00 | 0.00 → 0.50 | 8.50 → 8.50 | 0.57 → 0.63 | 6.50 → 5.00 |
| 14 | 2/2 | 7.00 → 6.00 | 6.50 → 5.00 | 0.00 → 0.00 | 6.00 → 9.50 | 0.45 → 0.70 | 7.50 → 4.00 |
| 15 | 2/2 | 4.00 → 6.00 | 2.50 → 4.50 | 0.00 → 1.50 | 6.00 → 8.00 | 0.58 → 0.62 | 5.00 → 5.00 |

| Metric | old (mean) | new (mean) | difference [95% CI over cities] | sign test p (cities) |
|---|---|---|---|---|
| Survivors found (of 8) | 5.40 | 5.20 | -0.20 [-1.50, +1.20] | 1.00 |
| Correct actions | 4.80 | 4.20 | -0.60 [-2.30, +1.10] | 1.00 |
| False survivor alarms | 0.00 | 0.40 | +0.40 [+0.00, +1.00] | 0.50 |
| Hazards found (of 10) | 6.90 | 8.10 | +1.20 [+0.00, +2.50] | 0.62 |
| Hazard-flag precision | 0.50 | 0.66 | +0.16 [+0.07, +0.25] | 0.06 |
| False hazard flags | 7.20 | 4.30 | -2.90 [-4.90, -1.20] | 0.12 |
| Street coverage | 0.92 | 0.93 | +0.01 [-0.20, +0.23] | 1.00 |
| Crashes | 0.10 | 0.10 | +0.00 [-0.30, +0.30] | 1.00 |
| Mission time (min) | 20.76 | 21.44 | +0.68 [-4.75, +5.46] | 0.38 |

Files: 20 reports (sar_report_sar_city_11_20261107_233323.json, sar_report_sar_city_11_20261108_013609.json, sar_report_sar_city_11_20261108_031831.json, sar_report_sar_city_11_20261108_052221.json, sar_report_sar_city_12_20261107_235954.json, sar_report_sar_city_12_20261108_020152.json, sar_report_sar_city_12_20261108_034436.json, sar_report_sar_city_12_20261108_052946.json, sar_report_sar_city_13_20261108_002439.json, sar_report_sar_city_13_20261108_022441.json, sar_report_sar_city_13_20261108_040944.json, sar_report_sar_city_13_20261108_055737.json, sar_report_sar_city_14_20261108_004731.json, sar_report_sar_city_14_20261108_024655.json, sar_report_sar_city_14_20261108_043226.json, sar_report_sar_city_14_20261108_062030.json, sar_report_sar_city_15_20261108_011324.json, sar_report_sar_city_15_20261108_025437.json, sar_report_sar_city_15_20261108_045933.json, sar_report_sar_city_15_20261108_064535.json)

## Reading (held-out cities 11-15, never used for any decision; 2 runs per city per version)

- **Hazard changes replicate on held-out cities:** hazard-flag precision 50% → 66% (+16 pts, 95% CI +7 to +25),
  false hazard flags 7.2 → 4.3 per run (CI −4.9 to −1.2), hazards found 6.9 → 8.1 of 10 (CI 0 to +2.5).
  Same direction and size as on the dev cities (+14 pts, −2.8 flags).
- **Survivor detection does not improve:** 5.4 → 5.2 of 8 (CI −1.5 to +1.2), correct actions 4.8 → 4.2
  (CI −2.3 to +1.1). The small dev-city gain (+0.4) did not replicate; the second close look gives no measurable benefit.
- **False survivor alarms 0 → 0.4 per run (4 flags in 10 runs):** none followed a second look; two are the same
  spot 2.6 m from a real survivor (a mislocalised detection just outside the scoring radius), two are 5.5 m and 10 m
  from any survivor (real false alarms).
- **Crashes 1 vs 1 (of 10 each):** both from the same root cause, inspection manoeuvres that are blind to obstacles
  except straight ahead (DECISIONS: known weaknesses); fix deferred until all frozen-code runs are done.
- Overall held-out level (old version): 67% of survivors found, 50% hazard-flag precision, 92% street coverage.
