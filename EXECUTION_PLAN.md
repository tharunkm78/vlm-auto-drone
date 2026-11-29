# Execution plan — from "working system" to "master's-level evidence"

**Reference version:** `_backups/MARKX` (= MARK24). Every result below is compared against MARKX.
**Numbering:** each phase is saved as the next MARK *before* its changes (MARK25, MARK26, ...).
**Goal:** answer the four questions a reviewer will ask:
1. Is the VLM actually needed? → baselines
2. Are the numbers real? → many cities, repeats, confidence intervals
3. Are the decisions learned or hand-tuned? → auto-labelled dataset + learned probes
4. Does it survive outside the toy world? → robustness + real drone images

Data split used throughout: **dev cities = seeds 1-5** (tuning allowed), **test cities = seeds 6-15** (never tuned on).

---

## Phase 1 — Foundation: clean code + experiment harness  → MARK25   (~5 h active)

| Task | Output |
|---|---|
| Split `drone_vlm_controller.py` (~1,600 lines) into modules: `perception/` (cameras, depth, VLM requests), `planning/` (street route, depth avoidance), `mission/` (inspect, triage, hazards, flags), `flight.py` (stabiliser, position hold) | Readable code a reviewer can follow |
| Experiment profiles in config: `mode: full / no_vlm / yolo / vlm_text`, `seed`, `latency_s`, `fog`, ... selected by `controllerArgs` | One switch per experiment |
| Unit tests (pytest) for the maths: pixel→ground (down + forward), depth decisions, street planner coverage, triage mapping, scoring | `tests/`, all green |
| Batch runner `tools/run_benchmark.py`: generates worlds, launches Webots per run (`--batch --minimize`, real-time mode), waits for the report, kills Webots, next run | Unattended overnight runs |
| Aggregator `tools/aggregate.py`: merges every `sar_report_*.json` → one table with means and **bootstrapped 95% CIs** | `evaluation/results/summary.csv` + `.md` |
| `DECISIONS.md`: one paragraph per design choice (why probabilities, why side view, why per-hazard thresholds, ...) | Interview preparation, authorship evidence |

**Done when:** MARKX behaviour is unchanged (re-run sar_city_5, same ballpark) and one command produces a results table.

---

## Phase 2 — Baselines & ablations: is GenAI needed?  → MARK26   (~3 h active + ~8 h unattended)

| Mode | Navigation | People | Hazards / actions |
|---|---|---|---|
| `no_vlm` | depth + street map | none | depth events only (beam/slab/blocked) |
| `yolo` | same | YOLOv8n on the down camera | rules: lying box → injured, else mobile |
| `vlm_text` | same | VLM generated yes/no (MARK10-style) | generated JSON |
| `full` (MARKX) | same | P(yes) → box → side-view triage | calibrated probabilities |
| `full + latency` | same | +1 s / +2 s / +4 s link delay (proposal's off-board link) | same |

- 5 test cities × 4 modes = 20 runs (~22 min each); latency sweep on 2 cities.
- Metrics: survivor recall, false alarms, correct action, hazard type+location, blocked-street accuracy, collisions, mission time, VLM calls & latency.

**Decision gate:** if YOLO matches the VLM on *finding* people, that is reported honestly; the VLM's value is then triage + hazard semantics (zero-shot, which YOLO cannot do).

---

## Phase 3 — Data science core: auto-labelled dataset + learned decisions  → MARK27   (~7 h active, QLoRA stretch +4 h)

| Task | Output |
|---|---|
| **Auto-labelling logger**: during runs save down/forward frames every ~1 s with labels computed from ground truth + drone pose (person in footprint & condition; hazard type in view; distance) | `dataset/` with thousands of labelled frames — free labels from simulation |
| Benchmark split by city (dev 1-5 / test 6-15) | No leakage between cities |
| **Zero-shot vs calibrated vs probe**: extract frozen Qwen hidden states once per frame; train logistic-regression probes (person, triage, each hazard) with leave-one-city-out CV | Ladder: generated text → P(yes) → contextual calibration → linear probe |
| Calibration analysis: reliability diagrams, ECE, ROC/PR curves per task | Plots + numbers |
| Replace the hand-made rules (regex triage, gas score fitted on 6 streets, magic thresholds) with probe outputs where they win on CV | Fewer heuristics, defensible thresholds |
| Ablations on the benchmark (no missions needed): **4-bit vs 8-bit**, image size, prompt wording | Accuracy-vs-latency table |
| Model comparison: Qwen2.5-VL-3B vs SmolVLM2 vs PaliGemma2-3B (whatever fits 8 GB) | Pareto plot |
| *Stretch:* QLoRA fine-tune Qwen2.5-VL-3B on dev-city frames, evaluate on test cities | Zero-shot → fine-tuned comparison |

**Decision gate:** a probe/fine-tune is only adopted in flight if it beats the zero-shot method on test cities by more than the CI width.

---

## Phase 4 — Robustness & reality check  → MARK28   (~4 h active + ~4 h unattended)

| Task | Output |
|---|---|
| Generator options: fog, dusk lighting, varied textures, GPS noise (σ 0.5-2 m), depth dropout | `--fog`, `--light`, `--gps-noise` flags |
| Run the best config on 3 test cities per condition | Degradation table |
| **Real images**: run person detection + triage on a real UAV search-and-rescue dataset (HERIDAL or SARD — you download it; the shell can't reach those sites) | Sim-vs-real performance gap, reported honestly |

---

## Phase 5 — VLM-biased RRT (proposal's core claim, your assigned part)  → MARK29   (~4 h active)

| Task | Output |
|---|---|
| Build 2-D occupancy maps from each mission's flags + building footprints | Map per run |
| Plain RRT vs VLM-RRT (gas/fire/collapse = no-go, beam/slab = passable corridor, VLM corridor bias in sampling) — 100 start/goal pairs per map | Planning time, path length, success, hazard crossings |
| Integrate VLM-RRT in flight as the detour planner for partially blocked streets | Used live, not only offline |

---

## Phase 6 — Final evaluation run  → MARK30   (~1 h active + ~6 h unattended)

Best configuration on all 10 test cities × 2 repeats → final tables with CIs, failure taxonomy, evidence images. This becomes the input for the deliverables (report, dashboard, video), which we plan separately.

---

## Order, effort, and what each phase buys

| Order | Phase | Active | Unattended | Why it matters to a reviewer |
|---|---|---|---|---|
| 1 | Foundation (MARK25) | 5 h | — | Clean, testable, reproducible |
| 2 | Baselines (MARK26) | 3 h | 8 h | Proves the GenAI part is needed |
| 3 | Learned decisions (MARK27) | 7 h | 2 h | The flagship data-science contribution |
| 4 | Robustness + real data (MARK28) | 4 h | 4 h | Answers "toy world" |
| 5 | VLM-RRT (MARK29) | 4 h | — | Proposal claim + your assigned role |
| 6 | Final evaluation (MARK30) | 1 h | 6 h | Credible headline numbers |
| | **Total** | **~24 h** | **~20 h** | Unattended runs go overnight |

If time runs short: **1 → 2 → 3 (probes, no QLoRA)** gives the biggest return; then 5 (your part), then 4.

## Risks
| Risk | Mitigation |
|---|---|
| Missions take ~22 min each | Batch runner overnight; no_vlm/yolo runs are faster; offline benchmark (Phase 3) needs no missions |
| Webots "Save world?" prompt corrupts worlds | Batch runner regenerates worlds from seeds before every run |
| Two Webots instances exhaust 8 GB VRAM | Runner launches one instance at a time and kills it afterwards |
| Refactor changes behaviour | Phase 1 acceptance test: re-run sar_city_5 vs MARKX numbers |
| Real-image dataset access | You download it; I process it in the folder |
