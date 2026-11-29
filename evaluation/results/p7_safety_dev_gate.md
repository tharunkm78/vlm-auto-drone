# p7_safety_dev — MARK30-safe on dev cities 1-5: pre-registered gate **FAILED**

Gate (written before the runs, vs MARK29-imp new on the same dev cities, `imp_dev`): adopt iff
crashes == 0, survivors >= 30 (31 - 1), false hazard flags <= 27 (24 + 3).

| City | Survivors (MARK29 new → MARK30) | Correct actions | False survivor alarms | Hazards found | False hazard flags | Crashes |
|---|---|---|---|---|---|---|
| 1 | 7 → 7 | 6 → 5 | 0 → 0 | 9 → 8 | 5 → 4 | 0 → 0 |
| 2 | 4 → 5 | 4 → 5 | 0 → 1 | 9 → 8 | 4 → 9 | 0 → 0 |
| 3 | 6 → 7 | 5 → 5 | 0 → 0 | 9 → 9 | 6 → 10 | 0 → 0 |
| 4 | 8 → 6 | 8 → 4 | 0 → 0 | 8 → 7 | 4 → 9 | 0 → 0 |
| 5 | 6 → 5 | 5 → 3 | 0 → 0 | 9 → 8 | 5 → 5 | 0 → 0 |
| **Total** | **31 → 30** ✓ | 28 → 22 | 0 → 1 | 44 → 40 | **24 → 37** ✗ | **0 → 0** ✓ |

Verdict: **FAIL** (false hazard flags). Held-out runs with MARK30-safe were cancelled (same protocol as the
improvement round: held-out cities only see a version that passed the dev gate). The aborted Fast-mode city-1
attempt is excluded (`_to_delete/aborted_fast_mode`).

## Diagnosis (dev data only)
1. **False debris flags after inspections.** "passed on the left/right" depth-event flags that miss every GT hazard:
   15 of them within 20 s after an inspection task ended (MARK29 new: 0), 1 elsewhere (MARK29 new: 3). The safe
   moves leave the drone facing its inspection heading; navigation then yaws back to the street while the forward
   depth sweeps building walls → avoidance manoeuvres and scattered debris flags (e.g. 4 flags in 0.7 s, city 4 t311).
2. **Triage got worse:** injured → "trapped" errors 2 → 7 (correct actions 28 → 22). The side-view point is placed
   3 m back along the *current* heading; with safe moves the drone had turned toward the person during the descent,
   so the side view came from the building side instead of along the street.
3. Safety worked as intended: 0 crashes, `inspect_stop` fired 1-7 times per run (incl. a backwards side move
   stopped 0.6 m from an obstacle, the city-12 crash pattern).

## Next (MARK31-safe2, decided from the dev diagnosis above)
- climb stage: restore the pre-inspection street heading before handing back to navigation;
- side-view point along the street heading (pre-MARK30 geometry), travel still face-forward with the depth guard.
- Re-run the same gate on dev 1-5 (tag p7b_safety_dev); held-out 11-15 x2 only if it passes.
