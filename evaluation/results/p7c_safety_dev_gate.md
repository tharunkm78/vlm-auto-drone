# p7c_safety_dev — MARK32-safe3 on dev cities 1-5: pre-registered gate **PASSED**

Same gate as p7/p7b (vs MARK29-imp new, `imp_dev`): crashes == 0, survivors >= 30, false hazard flags <= 27.
MARK32 = MARK30 inspection safety (face travel direction, back away on depth < 1.2 m) + MARK31 (street heading
restored after inspections, side view along the street) + reset of the avoidance filter and a 3 s hold-off on
depth-event flags when navigation resumes after a task. Pre-committed as the last iteration.

| City | Survivors (MARK29 new → MARK32) | Correct actions | False survivor alarms | Hazards found | False hazard flags | Crashes |
|---|---|---|---|---|---|---|
| 1 | 7 → 6 | 6 → 6 | 0 → 0 | 9 → 7 | 5 → 5 | 0 → 0 |
| 2 | 4 → 4 | 4 → 3 | 0 → 0 | 9 → 8 | 4 → 3 | 0 → 0 |
| 3 | 6 → 7 | 5 → 4 | 0 → 0 | 9 → 9 | 6 → 5 | 0 → 0 |
| 4 | 8 → 6 | 8 → 6 | 0 → 0 | 8 → 9 | 4 → 6 | 0 → 0 |
| 5 | 6 → 8 | 5 → 7 | 0 → 1 | 9 → 8 | 5 → 5 | 0 → 0 |
| **Total** | **31 → 31** ✓ | 28 → 26 | 0 → 1 | 44 → 41 | **24 → 24** ✓ | **0 → 0** ✓ |

Verdict: **PASS** → held-out p7c_safety (cities 11-15 x2) runs as pre-queued.

## History of this gate (all on the same dev cities, reported in full)
| Version | Survivors | Correct actions | False hazard flags | Post-inspection debris flags | Crashes | Gate |
|---|---|---|---|---|---|---|
| MARK29-imp new (reference) | 31 | 28 | 24 | 0 | 0 | — |
| MARK30-safe | 30 | 22 | 37 | 15 | 0 | FAIL |
| MARK31-safe2 | 30 | 21 | 42 | 13 | 0 | FAIL |
| **MARK32-safe3** | **31** | **26** | **24** | **0** | **0** | **PASS** |

Caveat: three iterations against the same five dev cities means the dev numbers above are optimistic for MARK32;
the held-out cities (not used for any of these decisions) are the evidence that counts. inspect_stop fired 0-4 times
per run (the guard is active, nothing hit).
