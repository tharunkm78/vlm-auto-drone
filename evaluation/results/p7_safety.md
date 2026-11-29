# p7c_safety (MARK32-safe3) vs p6_final new (MARK29-imp) — 5 paired cities

Runs: MARK29-imp 10, MARK32-safe3 10 (versions in B: ['MARK32-safe3']).

Per city (repeats averaged):

| City | runs a/b | Survivors found (of 8) (a → b) | Correct actions (a → b) | False survivor alarms (a → b) | Hazards found (of 10) (a → b) | Hazard-flag precision (a → b) | False hazard flags (a → b) | Crashes (a → b) |
|---|---|---|---|---|---|---|---|---|
| 11 | 2/2 | 6.50 → 7.50 | 6.50 → 6.00 | 0.00 → 0.00 | 8.00 → 9.00 | 0.62 → 0.73 | 5.00 → 3.50 | 0 → 0 |
| 12 | 2/2 | 4.50 → 6.50 | 4.00 → 6.50 | 0.00 → 0.00 | 6.50 → 8.00 | 0.75 → 0.67 | 2.50 → 4.00 | 1 → 0 |
| 13 | 2/2 | 3.00 → 3.50 | 1.00 → 1.00 | 0.50 → 0.00 | 8.50 → 8.50 | 0.63 → 0.61 | 5.00 → 5.50 | 0 → 0 |
| 14 | 2/2 | 6.00 → 6.50 | 5.00 → 5.00 | 0.00 → 0.00 | 9.50 → 8.00 | 0.70 → 0.60 | 4.00 → 5.50 | 0 → 0 |
| 15 | 2/2 | 6.00 → 6.00 | 4.50 → 4.00 | 1.50 → 1.00 | 8.00 → 7.50 | 0.62 → 0.54 | 5.00 → 6.50 | 0 → 0 |

| Metric | MARK29-imp (mean) | MARK32-safe3 (mean) | difference [95% CI over cities] | sign test p (cities) |
|---|---|---|---|---|
| Survivors found (of 8) | 5.20 | 6.00 | +0.80 [+0.30, +1.40] | 0.12 |
| Correct actions | 4.20 | 4.50 | +0.30 [-0.40, +1.40] | 1.00 |
| False survivor alarms | 0.40 | 0.20 | -0.20 [-0.40, +0.00] | 0.50 |
| Hazards found (of 10) | 8.10 | 8.20 | +0.10 [-0.80, +1.00] | 1.00 |
| Hazard-flag precision | 0.66 | 0.63 | -0.03 [-0.09, +0.05] | 0.38 |
| False hazard flags | 4.30 | 5.00 | +0.70 [-0.50, +1.50] | 0.38 |
| Street coverage | 0.93 | 1.00 | +0.07 [+0.00, +0.20] | 1.00 |
| Crashes | 0.10 | 0.00 | -0.10 [-0.30, +0.00] | 1.00 |
| Mission time (min) | 21.44 | 23.69 | +2.25 [-0.13, +5.93] | 0.38 |
| inspect_stop events | 0.00 | 1.80 | +1.80 [+0.90, +3.20] | 0.06 |
| False debris flags < 20 s after an inspection | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 1.00 |

Crashes in total: MARK29-imp 1 of 10 runs, MARK32-safe3 0 of 10 runs.

Files A: sar_report_sar_city_11_20261108_031831.json, sar_report_sar_city_11_20261108_052221.json, sar_report_sar_city_12_20261108_034436.json, sar_report_sar_city_12_20261108_052946.json, sar_report_sar_city_13_20261108_040944.json, sar_report_sar_city_13_20261108_055737.json, sar_report_sar_city_14_20261108_043226.json, sar_report_sar_city_14_20261108_062030.json, sar_report_sar_city_15_20261108_045933.json, sar_report_sar_city_15_20261108_064535.json

Files B: sar_report_sar_city_11_20261109_140430.json, sar_report_sar_city_11_20261109_161438.json, sar_report_sar_city_12_20261109_143206.json, sar_report_sar_city_12_20261109_164105.json, sar_report_sar_city_13_20261109_145713.json, sar_report_sar_city_13_20261109_170710.json, sar_report_sar_city_14_20261109_152106.json, sar_report_sar_city_14_20261109_173007.json, sar_report_sar_city_15_20261109_155029.json, sar_report_sar_city_15_20261109_175350.json

## Reading (held-out cities 11-15; MARK32 was never tuned on these runs)
Pre-stated rule: keep the safety moves only if held-out crashes are not worse and survivors / false flags are not
clearly worse. **Result: kept — MARK32-safe3 is the final version.**
- **Crashes 1 → 0 of 10, coverage 93% → 100%.** The guard fired 1.8 times per run on average (inspect_stop) and
  no inspection ended in a collision; post-inspection debris flags stayed at 0.
- **Survivors 5.2 → 6.0 of 8 (+0.8 [+0.3, +1.4]).** Much of this is the reference's city-12 crash run ending the
  mission early (2 survivors); without that run city 12 is 7 → 6.5. Treat it as "no worse", not as a detection gain.
- Not clearly worse: false hazard flags 4.3 → 5.0 per run (+0.7 [−0.5, +1.5]), precision 66% → 63%
  (−3 pts [−9, +5]), correct actions 4.2 → 4.5, false survivor alarms 0.4 → 0.2. Missions take ~2 min longer
  (turning before moving).
- Caveats: cities 11-15 were used a second time (first for the improvement round), prompted by crashes seen there;
  MARK32 is the third iteration on dev cities 1-5 (two failed gates are reported in p7_safety_dev_gate.md and
  p7b_safety_dev_gate.md); n = 5 cities x 2 runs, so a 1-in-10 crash rate cannot be shown to be gone — only that
  none of the 10 held-out runs (plus 5 dev runs) crashed.
