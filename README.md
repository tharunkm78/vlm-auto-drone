# VLM-Guided Zero-Shot Dynamic Recovery for Drones

**An autonomous search-and-rescue drone that uses a quantized open-source Vision-Language Model as its semantic reasoner — no task-specific training.**

DATA 623 · Hands-On Generative AI · UMBC · Fall 2026

The drone flies a disaster city it has never seen in simulation (Webots, DJI Mavic 2 Pro). It covers every street, avoids debris with a depth sensor, finds survivors, decides how to help each one, and flags hazards. Perception and decisions come from **Qwen2.5-VL-3B-Instruct in 4-bit**, running locally on a single 8 GB consumer GPU.

<p align="center"><img src="full_run/frame_05min.png" width="80%" alt="Drone mid-mission with the on-screen action board"></p>

---

## Contents
- [Results at a glance](#results-at-a-glance)
- [Demo](#demo)
- [System architecture](#system-architecture)
- [How the VLM is used](#how-the-vlm-is-used)
- [Evaluation methodology](#evaluation-methodology)
- [Detailed results](#detailed-results)
- [Engineering challenges and how we solved them](#engineering-challenges-and-how-we-solved-them)
- [Getting started](#getting-started)
- [Repository structure](#repository-structure)
- [Roadmap](#roadmap)
- [Limitations](#limitations)
- [Team](#team)

---

## Results at a glance

Final system on **held-out cities 11–15**. These cities were never used for any design decision. There were 2 full missions per city, and each city has 8 survivors, 10 hazards and 4 blocked streets.

| Metric (per city) | Final system |
|---|---|
| Survivors found | **6.0 / 8 (75%)** |
| Correct response to a survivor (medic / extraction / water drop) | 4.5 / 8 |
| False survivor alarms | 0.2 per mission |
| Hazards found | 8.2 / 10 |
| Hazard-flag precision | 63% |
| Street coverage | **100%** |
| Crashes | **0 / 10 missions** |
| VLM latency | 0.13–0.23 s per call, ~6,800 calls per mission |

Against baselines on the same pipeline (test cities 6–10):

| Mode | Survivor recall | Hazards flagged |
|---|---|---|
| **VLM, probability readout (ours)** | **70%** | **66%** |
| VLM, generated text / JSON | 45% | 58% |
| YOLOv8n (COCO) as person detector | 5% | 40% |
| No VLM (depth sensor only) | 0% | 36% |

---

## Demo

| File | Content |
|---|---|
| [`full_run/sar_city_11_full_run_12x.mp4`](full_run/sar_city_11_full_run_12x.mp4) | A complete autonomous mission on held-out city 11 at 12× speed (2:03) |
| [`full_run/README.md`](full_run/README.md) | Run details and score: 7/8 survivors, 8/10 hazards, 4/4 blocked streets, 20/20 streets, no crash |

The bottom-left **action board** is drawn live in the simulator. It shows what the drone is doing, every flag and response it issues, and the latest VLM question with its answer and latency.

---

## System architecture

```
                  ┌──────────────────────────── Webots: DJI Mavic 2 Pro ────────────────────────────┐
 Sensors          │  forward gimbal camera (15 fps)   downward camera   forward depth sensor   GPS/IMU │
                  └───────────────┬────────────────────────┬─────────────────────┬──────────────────┘
                                  │                        │                     │
        ┌─────────────────────────▼───────────┐            │       ┌─────────────▼───────────────────┐
        │  SLOW STREAM — semantic (async)     │            │       │  FAST STREAM — every step       │
        │  separate GPU process (vlm_worker)  │◄───────────┘       │  ~120 Hz control loop           │
        │  Qwen2.5-VL-3B, 4-bit NF4, ~2.5 GB  │                    │  depth analysis → manoeuvre     │
        │  token-probability readout          │                    │  filter (hysteresis) → PD       │
        │  scan · close look · triage ·       │                    │  attitude/position control      │
        │  hazard type · what blocks a street │                    │  attitude guard, flight recorder│
        └─────────────────┬───────────────────┘                    └─────────────┬───────────────────┘
                          │  results (never blocks the loop)                     │
                ┌─────────▼──────────────────────────────────────────────────────▼─────────┐
                │  MISSION LAYER                                                            │
                │  street-graph coverage & rerouting · inspection state machine (locate →  │
                │  descend → close look → side-view triage → respond) · hazard flagging    │
                │  with location agreement · automatic responses (beacon / payload drop)   │
                └─────────┬───────────────────────────────────────────────┬─────────────────┘
                          │                                               │
              on-screen action board                     reports, per-call VLM logs, events,
              (live in the 3D view)                      saved evidence frames, flight recorder
```

**Design principles**
- **The control loop never waits for the model.** The VLM runs in its own GPU process and returns results asynchronously. The drone hovers when it needs an answer, for example over a possible survivor. Latency therefore costs time, not safety.
- **Geometry for safety, semantics for decisions.** Obstacle avoidance uses only the depth sensor. The VLM decides what things *are*: a person, gas, a beam to fly under, a collapse.
- **Zero-shot.** No model is fine-tuned. All behaviour comes from prompt design, probability readout and calibration on development cities.

---

## How the VLM is used

| Question | Camera | Readout | Used for |
|---|---|---|---|
| "Is there a person in this image?" | down, at cruise height | P(yes) | Candidate survivors (scan) |
| Grounding box for the person | down | box → ground point | Where to fly and descend |
| Close look at 4 m | down | P(yes), quadrant re-centre | Confirm or reject |
| Triage A/B/C/D (mobile / injured / trapped / stranded) | forward, side view | letter probabilities, bias-corrected | Response action |
| Hazard multiple choice (fire / flood / gas / collapse) | forward | per-hazard calibrated thresholds | Hazard flags |
| "What blocks this street?" | forward | letter probabilities | Blocked-street label |

**Why probabilities instead of generated text:** a 3B model's written answers follow the wording of the prompt rather than the image. Reading the yes/no and answer-letter *token probabilities* gave **+25 points survivor recall** (70% vs 45%) and ~2.6× more correct responses. The JSON text mode is kept as an ablation (`--mode vlm_text`).

---

## Evaluation methodology

- **Procedural cities.** `tools/generate_city_world.py --seed N` builds a 4×4 street grid with 10–18 m buildings. Each city has 8 survivors in four conditions and 10 hazards: fire, gas, flood, collapses, beams and leaning slabs. Four streets are blocked. Ground truth is written next to the world and used **only** to score a finished mission.
- **Data splits.**
  - Development: cities 1–5, used for all tuning.
  - Test: cities 6–10, used for baselines.
  - **Held-out: cities 11–15**, used for the final verdicts.
- **Pre-registered gates.** Every change had an adoption rule written *before* the runs, for example "adopt if crashes = 0, survivors ≥ reference − 1, false hazard flags ≤ reference + 3". Changes that failed their gate were reported, not hidden.
- **Statistics.**
  - Repeats of a city are averaged first, so each city counts once.
  - 95% CIs come from a cluster bootstrap over cities.
  - Paired comparisons use the same cities, and sign tests are reported alongside.
- **Reproducibility.**
  - Every run writes a scored report, with all reports labelled by version and configuration.
  - Every VLM call is logged with its latency.
  - The code was snapshotted before each change.
  - A benchmark queue chains runs unattended.

---

## Detailed results

Full tables are in [`evaluation/results/`](evaluation/results/) and a narrative summary is in [`evaluation/results/PHASE6_RESULTS.md`](evaluation/results/PHASE6_RESULTS.md).

**1. Hazard-precision improvement round** (held-out, 2 runs/city): hazard location agreement across frames, plus no gas label on depth-only events.

| Per city | Before | After | Difference [95% CI] |
|---|---|---|---|
| Hazard-flag precision | 50% | 66% | **+16 pts [+7, +25]** |
| False hazard flags per mission | 7.2 | 4.3 | **−2.9 [−4.9, −1.2]** |
| Survivors found | 5.4 | 5.2 | −0.2 [−1.5, +1.2] |

**2. Inspection safety** (held-out, vs the version above): crashes 1/10 → **0/10**, coverage 93% → **100%**. Other metrics are not clearly worse: false hazard flags change by +0.7 [−0.5, +1.5].

**3. Trained detector vs zero-shot VLM.** YOLOv8n was fine-tuned on 8,216 real aerial images (HERIDAL + SARD), reaching mAP50 0.844.

| AUC on real drone imagery | HERIDAL (colour) | SARD (greyscale, tiny people) |
|---|---|---|
| YOLOv8n COCO | 0.742 | 0.572 |
| YOLOv8n fine-tuned | **0.985** | 0.661 |
| Qwen2.5-VL-3B zero-shot | 0.973 | **0.754** |

In flight, the fine-tuned detector finds as many people as the VLM: 4.6 vs 5.2 per city, which is not significantly different. It gives the right response far less often: 39% vs 81% of found survivors.

**4. VLM-biased RRT** (offline; the drone's own flight flags are the map, and paths are scored against ground truth):

| Planner | Success | Safe success |
|---|---|---|
| Plain RRT (geometry only) | 54% | 51% |
| **VLM-semantic RRT** | **65%** | **62%** |
| Oracle (true hazards) | 99.8% | 99.8% |

Sampling along street corridors cuts RRT iterations by 24%. The gap to the oracle comes from perception (false hazard flags), not from the planner.

**5. Robustness** (cities 11–13):
- Fog at 25 m visibility has no measurable effect.
- Dusk at 25% light costs about 1.4 survivors per city.
- GPS drift (σ 1.5 m) leaves navigation intact but lowers hazard-flag precision to 49%.

**6. Ablations.**
- Injected VLM latency up to 4 s: no measurable recall loss, at the cost of longer missions.
- 8-bit vs 4-bit quantization: AUC 0.89 vs 0.84, at 2.5× the latency, so we kept 4-bit.
- Linear probes on frozen VLM features raise frame-level AUC from 0.95 to 0.998. They lost in flight (24/40 vs 29/40) and were rejected.

---

## Engineering challenges and how we solved them

| # | Challenge | What we observed | Resolution |
|---|---|---|---|
| 1 | **Model latency vs real-time control** | Synchronous inference held the simulator at ~2 fps; calls took 4.8 s | Moved inference to a separate GPU process with an async queue. Compact prompts, 336 px input and a limit on output tokens brought calls to **0.13–0.23 s**. The loop now runs at 15 fps and ~120 Hz control in real time. |
| 2 | **Unreliable generated output** | Written yes/no answers detected 25% of people. Adding "say no if unsure" detected 0%. | **Token-probability readout** (P(yes), answer-letter probabilities), calibrated on labelled frames. Survivor recall rose from 45% to 70%. |
| 3 | **Answer bias** | The model answered "collapsed building" for ~97% of street views, and called most lying people "trapped" | Per-hazard thresholds fitted on development cities instead of argmax. **Contextual calibration** measures the letter bias on blank images and divides it out. |
| 4 | **Too many false hazard flags** | ~7 false hazard flags per mission fenced off streets for the planner | Required **two sightings that agree on location** before flagging. Stopped labelling depth-only events as gas, which was 0/12 correct. Precision went from 50% to 66% on held-out cities. |
| 5 | **Off-centre and partly hidden people** | Close looks missed people at the image edge | **Quadrant re-centre**: when the close look is negative, re-ask on image quadrants and move over the best one. Also added a zoomed crop check, because grounding boxes put a box on *something* even on empty road. |
| 6 | **Avoidance oscillation** | Smoke made the depth decision flip every frame, and the alternating commands flipped the drone | A **hysteresis filter** with confirmation frames, and vertical commitment when passing under or over a beam. The commitment is released at the altitude limit, which fixed the drone hovering in place. |
| 7 | **Crash during payload delivery** | Descending while approaching flew the drone into a flooded car under a survivor | Fly over the drop point first, then descend straight down. Abort the drop on close depth. |
| 8 | **Blind inspection manoeuvres** | 4 crashes, all while inspecting a person: moving backwards or sideways, or drifting, with a forward-only depth sensor | Face the direction of travel before moving. **Back away on depth alone** under 1.2 m. Restore the street heading afterwards and reset the avoidance filter. Two intermediate versions failed their gates and were reported. The final version: **0 crashes in 15 runs**. |
| 9 | **A flawed robustness test** | The first GPS-noise model crashed every run | Diagnosed from the flight recorder: noisy positions were being differenced into fake velocity. Rebuilt the model (position-only drift, Gauss–Markov) and re-ran; the first result is reported as invalid. |
| 10 | **Sim-to-real credibility** | A simulation-only project can overfit to rendered people | Evaluated person detection on real drone datasets (HERIDAL, SARD) against a fine-tuned detector. Learned probes keep their ranking on real images but not their thresholds; ~300 labelled real tiles are enough to recalibrate. |
| 11 | **Fitting in 8 GB of VRAM next to the simulator** | A 7B model plus Webots exceeded memory | Qwen2.5-VL-3B in 4-bit NF4 (~2.5 GB) with an unquantized vision encoder. GPU-only by design: the drone stays grounded if CUDA is unavailable, rather than silently falling back. |
| 12 | **Unattended benchmarking at scale** | Hundreds of 25-minute missions | A queue file chains worlds automatically, with a watchdog for stuck missions. A flight recorder (black box) dumps the last 10 s on any crash, and stray or duplicate runs are quarantined. |

---

## Getting started

### Requirements
- Windows 10/11 or Linux, **NVIDIA GPU with ≥ 8 GB VRAM** (developed on an RTX 5060 Ti), ~10 GB free disk for the model
- [Webots R2025a](https://cyberbotics.com/) (R2023b+ also opens the worlds)
- Python 3.10+ with a CUDA build of PyTorch (RTX 50-series GPUs need CUDA 12.8+ wheels)

```bash
git clone https://github.com/tharunkm78/vlm-auto-drone.git
cd vlm-auto-drone
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # pick the CUDA build for your GPU
pip install -r requirements.txt
python -m pytest -q tests          # 61 unit tests, no simulator or GPU needed
```

**Point Webots at this Python.** Webots runs the controller with its own Python setting: *Tools → Preferences → General → Python command* must be the interpreter where you installed the requirements (e.g. `C:\Users\<you>\AppData\Local\Programs\Python\Python311\python.exe`, or the `python` of your venv/conda env). Without this the controller cannot import `torch`/`transformers`.

The model (`Qwen/Qwen2.5-VL-3B-Instruct`, open weights, no token needed) downloads from Hugging Face on the first run (~7 GB) — the drone waits on the ground until it is loaded on the GPU. If CUDA is unavailable the drone deliberately stays grounded and the Webots console says why.

### Run a mission
Cities 1–20 ship ready to fly: open `worlds/sar_city_11.wbt` in Webots (*File → Open World*) and choose **Simulation → Real-time**. The drone takes off once the model is loaded, covers the city, inspects and responds to survivors, flags hazards, returns and lands; the action board in the 3D view shows each decision live. A scored report is written to `evaluation/logs/sar_report_*.md/.json` (logs folder is created automatically).

To change the experiment, regenerate a world with options (the city layout depends only on the seed):
```bash
python tools/generate_city_world.py --seed 11 --mode full --tag my_run
```
Then reopen (or *File → Reload World*) `worlds/sar_city_11.wbt`.

| Option | Example | Purpose |
|---|---|---|
| `--mode` | `full`, `vlm_text`, `yolo`, `no_vlm`, `probe` | System and baselines |
| `--flags` | `detector_weights=evaluation/offline/yolo_ft/aerial/weights/best.pt` | Config overrides for ablations |
| `--env` | `fog=25`, `dusk=1`, `gps=1.5` | Robustness conditions |
| `--latency` | `2` | Extra seconds per VLM call (simulated off-board link) |
| `--record` | `full_run/city11.mp4` | Record the whole mission, including the action board |
| `--queue` | `evaluation/benchmark/queue.json` | Chain many runs unattended |

### Analyse results
```bash
python tools/aggregate.py --tag p6_final                    # summary table for one experiment
python tools/compare_runs.py --tag p6_final                 # paired comparison with bootstrap CIs
python tools/p7_compare.py --out evaluation/results/p7_safety.md
python tools/vlm_rrt.py --data . --out evaluation/results   # VLM-biased RRT vs plain RRT
```

### Datasets (only for the detector baseline and the sim-to-real checks)
HERIDAL and SARD are free, public aerial search-and-rescue datasets. Download them into `datasets/`. `tools/make_yolo_aerial.py` builds the YOLO training set, and the `offline_eval` controller runs feature extraction and detector training on the GPU. Before retraining, set the `path:` in `evaluation/offline/yolo_aerial_windows.yaml` to where you built the dataset. The trained weights used in the results are included (`evaluation/offline/yolo_ft/aerial/weights/best.pt`), so retraining is optional.

---

## Repository structure
```
controllers/
  drone_vlm_controller/
    drone_vlm_controller.py   entry point: sensors, main loop, phases
    autopilot/                flight control, VLM scheduling, inspection, hazards,
                              street navigation, geometry, action board
    vlm_engine.py             model loading (4-bit) and probability-readout prompts
    vlm_worker.py             asynchronous GPU worker process
    depth_obstacle.py         depth analysis + manoeuvre hysteresis filter
    sar_mission.py            street graph, coverage, flags, scoring vs ground truth
    detector.py               YOLO baseline detector
  offline_eval/               GPU jobs: feature extraction, tiles, detector training
config/model_config.yaml      all thresholds and parameters
tools/                        world generator, aggregation, statistics, VLM-RRT, probes
tests/                        unit tests (geometry, filters, safety moves, planner, board)
worlds/                       generated cities (.wbt) + ground truth (.json)
evaluation/results/           every results table and write-up
full_run/                     recorded demo mission
DECISIONS.md                  design decisions with evidence, and known weaknesses
```

---

## Roadmap

**Delivered**
- [x] Dual-stream autopilot: depth avoidance every step, asynchronous 4-bit VLM
- [x] Zero-shot survivor detection, triage and automatic response; hazard and blocked-street flagging
- [x] Baselines: no-VLM, text-JSON VLM, COCO YOLO, fine-tuned YOLO on real aerial data
- [x] Ablations: latency (off-board link), quantization, readout method, learned probes
- [x] VLM-biased RRT against plain RRT
- [x] Robustness: fog, dusk, GPS drift
- [x] Held-out evaluation with pre-registered gates; inspection-safety fix with 0 crashes
- [x] Live on-screen action board and mission recording

**Next**
- [ ] **Triage accuracy.** This is the weakest stage, with the correct response for ~56% of all survivors. Next steps are multi-view triage and close-look training frames for the probes.
- [ ] **Flood detection.** The current down-camera question is uninformative (P ≈ 0.5).
- [ ] **VLM-RRT in the loop.** Replan online from live flags instead of offline.
- [ ] **GPS-denied navigation.** Visual-inertial odometry instead of GPS.
- [ ] **Real-world calibration.** Recalibrate thresholds with ~300 labelled real tiles; hardware-in-the-loop on an embedded GPU such as Jetson Orin.
- [ ] **Scale.** More cities and repeats for tighter confidence intervals; multi-drone coverage.
- [ ] **Operator web dashboard.** Live map, flags and evidence frames.

---

## Limitations
- **Simulation only.** People and hazards are simple models. Rankings transfer to real imagery, but thresholds do not.
- **Small evaluation.** 5 held-out cities with 2 runs each, so most differences have wide confidence intervals. Cities 11–15 were used twice: once for the hazard round and once for the safety fix.
- **Optimistic dev numbers.** Development numbers for the safety fix come after three iterations on the same five cities. The held-out numbers are the evidence.
- **GPS.** Relies on GPS and a street map; GPS denial is not handled.

---

## Team

| Member | Role | Contributions |
|---|---|---|
| **[Tharun Kumar Molapally](https://github.com/tharunkm78)** | **Project Lead** | System architecture, dual-stream autopilot, VLM integration and probability-readout prompting, mission and safety logic, VLM-biased RRT, city generator and the full evaluation framework |
| Shaik Asad Ashraf | VLM & Prompting | Supported model inference and 4-bit quantization setup; contributed to prompt design and output-format testing |
| Tilakraj Manickam Kumar | Simulation | Supported the Webots setup, drone and camera configuration, and simulator testing |
| Prabhas Teja Penugonda | Evaluation & Demo | Supported running and reviewing evaluation runs, the demo recording, and project documentation |

## Acknowledgements

Webots (Cyberbotics), Qwen2.5-VL (Alibaba Qwen team), Ultralytics YOLOv8, and the HERIDAL and SARD aerial search-and-rescue datasets.

---

Academic project for DATA 623 (Hands-On Generative AI), University of Maryland, Baltimore County, Fall 2026.
