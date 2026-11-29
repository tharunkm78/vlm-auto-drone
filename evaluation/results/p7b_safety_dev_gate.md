# p7b_safety_dev — MARK31-safe2 on dev cities 1-5: pre-registered gate **FAILED**

Same gate as p7 (vs MARK29-imp new, `imp_dev`): crashes == 0, survivors >= 30, false hazard flags <= 27.
MARK31 = MARK30 inspection safety + street heading restored after inspections + side view along the street.

| City | Survivors (MARK29 new → MARK31) | Correct actions | False survivor alarms | Hazards found | False hazard flags | Crashes |
|---|---|---|---|---|---|---|
| 1 | 7 → 6 | 6 → 4 | 0 → 0 | 9 → 9 | 5 → 5 | 0 → 0 |
| 2 | 4 → 5 | 4 → 3 | 0 → 0 | 9 → 9 | 4 → 13 | 0 → 0 |
| 3 | 6 → 5 | 5 → 4 | 0 → 0 | 9 → 8 | 6 → 5 | 0 → 0 |
| 4 | 8 → 7 | 8 → 5 | 0 → 0 | 8 → 9 | 4 → 11 | 0 → 0 |
| 5 | 6 → 7 | 5 → 5 | 0 → 0 | 9 → 9 | 5 → 8 | 0 → 0 |
| **Total** | **31 → 30** ✓ | 28 → 21 | 0 → 0 | 44 → 44 | **24 → 42** ✗ | **0 → 0** ✓ |

Verdict: **FAIL** (already certain after 4 cities: 34 > 27). The pre-queued held-out p7b entries were removed
before any of them started; city 5 was still flown to complete the pre-registered table.

Diagnosis: false "passed on the left/right" debris flags within 20 s after an inspection: 13 (MARK29 new: 0),
elsewhere 5 (MARK29 new: 3). Restoring the heading did not remove them: the avoidance ManeuverFilter keeps the
manoeuvre it committed to during the inspection (low, next to walls, inspect_stop), so navigation resumes "blocked"
and flags debris at points 10-20 m away (e.g. city 2, t = 626.8 s, 2 s after inspect_clear). Correct actions stayed
low (28 → 21) even with the side view back along the street; not explained yet.

Next: MARK32-safe3 (reset the avoidance filter when a task ends + no depth-event flags for 3 s), pre-committed as the
LAST iteration; tag p7c_safety_dev, same gate.
