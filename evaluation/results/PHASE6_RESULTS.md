# Phases 4–6 results: improvement round, held-out test, real detectors, robustness, planning, inspection safety (2026-11-09)

Final snapshot **MARK33** (history: MARK29 → improvement round → MARK30 frozen test code → MARK31/32 safety iterations).
Files: `evaluation/results/imp_dev_gate.md`, `phase6_final.md`, `phase4_real_detectors.md`, `phase4_robustness.md`,
`phase5_rrt.md`, `p7_safety_dev_gate.md`, `p7b_safety_dev_gate.md`, `p7c_safety_dev_gate.md`, `p7_safety.md`; DECISIONS.md #20–23.

**Rules followed throughout:** tune on dev cities (1–5) only, gate every change with a rule written before the runs,
test on held-out cities (11–15) without tuning, report every run (failed gates included), snapshot before each change.

## 1. Improvement round (second close look, hazard location agreement, no gas on depth events)
Dev gate (cities 1–5): survivors 29 → 31, correct actions 24 → 28, false hazard flags 38 → 24, hazard-flag precision
52% → 66%, crashes 0 → 0 → **adopted**.

**Held-out (cities 11–15, 2 runs per city per version, never used before):**
| Metric (per city) | Before | After | Difference [95% CI over cities] |
|---|---|---|---|
| Survivors found (of 8) | 5.4 | 5.2 | −0.2 [−1.5, +1.2] |
| Hazard-flag precision | 50% | **66%** | **+16 pts [+7, +25]** |
| False hazard flags per run | 7.2 | **4.3** | **−2.9 [−4.9, −1.2]** |
| Hazards found (of 10) | 6.9 | 8.1 | +1.2 [0, +2.5] |
| False survivor alarms per run | 0 | 0.4 | +0.4 [0, +1.0] |
| Crashes | 1 / 10 | 1 / 10 | — |

- The hazard changes replicate on unseen cities, at the same size as on dev. Survivor detection does not improve;
  the second close look has no measurable benefit.
- Secondary check on cities 6–10: survivors 35/40 vs 29/40 (Phase 3 baseline), hazard precision 64% vs 53%.

## 2. Phase 4a — fair trained-detector baseline
YOLOv8n fine-tuned on 8,216 real aerial images (HERIDAL + SARD): mAP50 0.844, mAP50-95 0.476.

| Real test tiles, AUC | HERIDAL (colour, people ~60 px) | SARD (greyscale, ~16 px) |
|---|---|---|
| YOLOv8n COCO | 0.742 | 0.572 |
| YOLOv8n fine-tuned | **0.985** | 0.661 |
| Qwen2.5-VL-3B zero-shot | 0.973 | **0.754** |
| Fine-tuned − VLM (paired) | +0.011 [0.000, +0.024] | −0.092 [−0.135, −0.048] |

Flight on held-out cities 11–15 (same autopilot, detector swapped; YOLO 1 run/city, VLM 2):
| Per city | Survivors /8 | Correct actions | False survivor alarms | Crashes |
|---|---|---|---|---|
| YOLO COCO | 0.4 | 0.2 | 0.6 | 0/5 |
| YOLO fine-tuned | 4.6 | 1.8 | 0.0 | 1/5 |
| VLM (adopted version) | **5.2** | **4.2** | 0.4 | 1/10 |

- Fine-tuned − COCO: +4.2 survivors [+2.4, +6.0], better on 5/5 cities: real aerial training transfers to the sim.
- Fine-tuned − VLM survivors: −0.6 [−1.8, +0.4], no clear difference; correct actions −2.4 [−3.8, −1.0] (39% vs 81% of
  found survivors get the right response; cause not investigated). YOLO mode has no semantic hazard detector.
- Reading: ~8k labelled real images buy a small detector parity with the zero-shot VLM on clear imagery and in finding
  people; the VLM wins on degraded imagery and end to end (response, hazards) from one model with no task data.

## 3. Phase 4b — robustness (cities 11–13, 1 run per condition; indicative)
| Condition | Survivors /8 | Correct actions | Hazards /10 | Hazard-flag precision | Coverage | Crashes |
|---|---|---|---|---|---|---|
| Clean (2 runs/city) | 4.7 | 3.8 | 7.7 | 66% | 89% | 1 of 6 |
| Fog, 25 m visibility | 5.0 | 4.7 | 9.0 | 69% | 100% | 0 of 3 |
| Dusk, 25% light | 3.3 | 3.0 | 9.0 | 62% | 100% | 0 of 3 |
| GPS drift σ 1.5 m (fixed model) | 4.0 | 2.7 | 8.0 | 49% | 89% | 1 of 3 |

- Fog does not hurt at this visibility; dusk costs ~1.4 survivors per city; GPS drift leaves navigation intact but
  lowers hazard-flag precision and raises false survivor alarms (projection from a drifting position).
- The first GPS test was invalid (noise differenced into fake velocity, 3/3 crashes) and was re-run with a fixed model.

## 4. Phase 5 — VLM-biased RRT (offline, flight flags as the map, scored against ground truth)
| Planner | Success | Safe success |
|---|---|---|
| Geometry only | 54% | 51% |
| VLM semantics | **65%** | **62%** |
| Oracle (true hazards) | 99.8% | 99.8% |
VLM − geometry +10.6 pts [−8.2, +28.2] (5 maps, not significant). Street-corridor sampling −24% RRT iterations.
The gap to the oracle is perception (false hazard flags fence off streets), not planning.

## 5. Inspection safety (MARK30 → MARK32)
Four crashes in Phases 4–6 had one cause: inspection manoeuvres were blind PD moves while the depth camera only looks
forward (city 15 approach, city 12 backwards side move, city 12 fine-tuned-YOLO descent, city 13 GPS-drift slide).

| Version (dev cities 1–5, totals) | Survivors | Correct actions | False hazard flags | Post-inspection debris flags | Crashes | Gate |
|---|---|---|---|---|---|---|
| Reference (adopted improvement round) | 31 | 28 | 24 | 0 | 0 | — |
| MARK30: face travel direction, back away on depth < 1.2 m | 30 | 22 | 37 | 15 | 0 | FAIL |
| MARK31: + restore street heading, side view along street | 30 | 21 | 42 | 13 | 0 | FAIL |
| MARK32: + reset avoidance filter / 3 s flag hold-off after a task | **31** | 26 | **24** | **0** | **0** | **PASS** |

Each failure was diagnosed from dev data only; MARK32 was pre-committed as the last iteration.

**Held-out verdict (cities 11–15, 2 runs each, vs the adopted version):** **kept — MARK32-safe3 is the final version** (rule stated before the runs: crashes not worse, survivors / false
flags not clearly worse).

| Per city (held-out 11–15) | Adopted version | MARK32-safe3 | Difference [95% CI over cities] |
|---|---|---|---|
| Crashes | 1 / 10 | **0 / 10** | — |
| Street coverage | 93% | **100%** | +7 pts [0, +20] |
| Survivors found (of 8) | 5.2 | 6.0 | +0.8 [+0.3, +1.4] ¹ |
| Correct actions | 4.2 | 4.5 | +0.3 [−0.4, +1.4] |
| False hazard flags per run | 4.3 | 5.0 | +0.7 [−0.5, +1.5] |
| Hazard-flag precision | 66% | 63% | −3 pts [−9, +5] |
| False survivor alarms per run | 0.4 | 0.2 | −0.2 [−0.4, 0] |
| Mission time (min) | 21.4 | 23.7 | +2.3 [−0.1, +5.9] |

¹ mostly the reference's city-12 crash run ending the mission early; read as "no worse", not a detection gain.
The guard fired ~1.8 times per run and no inspection ended in a collision (0 of 15 runs since the fix, dev + held-out);
with this sample a 1-in-10 crash rate cannot be ruled out.

## 6. Honest limitations
- Simulation only (Webots); people and hazards are simple models; sim-to-real ranking transfers for people (Phase 3)
  but thresholds do not.
- Held-out level of the final version: 75% of survivors found (6.0 of 8; the improvement round alone did not raise it),
  hazard-flag precision 63%, correct response for 56% of all survivors.
- Phase 4 detector and robustness runs used the pre-safety code (MARK29-imp); only the final held-out comparison uses MARK33.
- n = 5 held-out cities, 1–2 runs per configuration; most differences have wide CIs. Cities 11–15 were used twice
  (improvement round, then the safety fix) — the second use was prompted by crashes seen there.
- Three safety iterations on the same five dev cities make dev numbers optimistic.
- Triage (correct action per found survivor) is the weakest stage (it dropped on dev with the safety moves, 28 → 26, but
  not on held-out, 4.2 → 4.5); flood water is not detected; GPS denial is not handled.
