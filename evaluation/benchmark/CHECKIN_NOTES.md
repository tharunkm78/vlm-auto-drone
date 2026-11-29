# Check-in notes (supersede older scheduled-prompt text where they differ) — 2026-11-09 09:22 local

- Queue = p7b_safety_dev cities 1-5, then PRE-QUEUED held-out p7b_safety 11-15 x2 (so no manual world loading is needed).
- When all 5 p7b_safety_dev reports exist: evaluate the gate (crashes 0, survivors >= 30, false hazard flags <= 27 vs imp_dev new).
  - FAIL → remove p7b_safety entries from queue.json at once; move any held-out p7b_safety report/logs to
    _to_delete/p7b_gate_failed without reading scores; set sar.inspect_safe_moves default false; write up.
  - PASS → let held-out finish, then compare vs p6_final new.

## 10:28 local update
- p7b dev so far: c1 6 surv / 4 act / 5 false haz; c2 5 / 3 / 13; 0 crashes. Post-inspection debris bursts persist (6 of 8).
- Diagnosis + LAST iteration staged: _staged_patches/mark32_safety3 (reset avoidance filter when a task ends + 3 s flag hold-off).
- Pre-committed: if MARK32's dev gate also fails, final system = MARK29-imp behaviour (inspect_safe_moves=false),
  inspection safety documented as known weakness. No further dev iterations (avoid overfitting dev cities 1-5).

## 13:44 local — p7c (MARK32) dev gate PASSED (31 surv, 24 false haz, 0 crashes; actions 26). Held-out p7c_safety running (city 11 started 13:38).

## 18:10 local — ALL DONE. Held-out verdict: MARK32-safe3 kept (0/10 crashes vs 1/10). Final = MARK33. No further check-ins.
