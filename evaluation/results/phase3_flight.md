# Phase 3 — do the learned probes help in flight?

Test cities 6–10, one run per city per variant, current navigation code. Baseline = `full`
(zero-shot P(yes) pipeline, MARKY-p3/p3b — full mode is identical in both). Full aggregate table:
`phase3_flight_summary.md`.

## Survivors found (correct actions), out of 8 per city

| City | Full (baseline) | Person + hazard probes (p3) | Person probe, re-centre off (p3b) | Probe everywhere (p3c) | **Hybrid (p3d)** |
|---|---|---|---|---|---|
| 6 | 6 (5) | 7 (6) | 6 (5) | 3 (2) | 5 (4) |
| 7 | 5 (5) | 4 (2) | — | 5 (4) | 4 (3) |
| 8 | 6 (5) | — | 5 (4) | 5 (3) | 5 (4) |
| 9 | 7 (6) | — | 6 (6) | — | 5 (5) |
| 10 | 5 (4) | — | 7 (5) | — | 5 (5) |
| **Total** | **29 (25) / 40** | — | — | — | **24 (21) / 40** |

All 19 runs: 0 crashes, 0 false survivor alarms, 20/20 streets covered.
Survivor recall: full 72% [62–81], hybrid 60% [55–62]. Hybrid vs full by city: 4 losses, 1 tie
(sign test p = 0.06 one-sided) — five noisy pairs (a single city varies ±2 survivors between runs).

## Verdict: keep the zero-shot pipeline in flight

No probe variant beat the baseline in flight, although the person probe is far better on frames
(AUC 0.998 vs 0.951 on the same test cities). Each variant failed for a different, diagnosable reason:

1. **Hazard probes (p3) — frame-level ≠ flag-level.** "Hazard within 20 m in view" is predicted well
   (AUC 0.94–0.995), but the flight code turns every positive frame into a box + ground projection:
   ~41 false hazard flags per run (flag precision 19% vs 53%). Rejected.
2. **p3b — a mode-gating bug.** The quadrant re-centre ran only when `mode == "full"`, so probe mode
   never re-centred. Fixed; lesson: new modes must be checked for silent feature gating.
3. **Probe everywhere (p3c) — distribution shift.** The probe was trained on 5 m cruise frames; at the
   4 m centred close look real people scored 0.62–0.68, under the 0.69 confirm threshold. Rejected.
4. **Hybrid (p3d) — operating points don't transfer to a multi-stage pipeline.** The probe scores the
   scan only; the close look stays zero-shot. The baseline confirmed 8 of its 29 survivors through the
   combined rule (close look 0.10–0.30 backed by scan ≥ 0.15); the hybrid confirmed 3. Its scan term
   was translated to 0.92 by matching recall over all dev positive frames, but frames that actually
   trigger inspections are a harder, selected subset (probe scores 0.2–0.9), so the rule rarely fired.
   Misses: 9 inspected-then-cleared + 7 never inspected (baseline 7 + 4).

## What would fix it (not done — would need tuning on flight data)
- Collect training frames at the close-look altitude and from the selected scan→inspect frames.
- Choose operating points end-to-end on dev-city *flights*, not on frames.
- Cities 11–15 have never been looked at and stay the clean hold-out for Phase 6.

## New evaluation metric
Hazard-flag precision (share of hazard flags within 7 m — flood 10 m — of a ground-truth hazard of
the same type) is now in `tools/aggregate.py`. Baseline: ~53%, ~7 false hazard flags per run.
