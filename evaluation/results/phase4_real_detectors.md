# Phase 4a — fair trained-detector baseline on real drone photos

**Detector:** YOLOv8n fine-tuned on real aerial people. Training data: HERIDAL train (tiled to 640 px, 4,146 tiles)
+ SARD train (4,070 images); validation: HERIDAL val + SARD valid (852). 30 epochs, GPU. Final validation:
**mAP50 0.844, mAP50-95 0.476, precision 0.87, recall 0.78** (`evaluation/offline/yolo_ft/aerial/results.csv`).
HERIDAL test and SARD test were never used for training.

**Evaluation tiles** (identical for every model; positives centred on a person with jitter, negatives away from all people):

| AUC [95% CI, bootstrap over images] | HERIDAL test (674 tiles, colour, people ~60 px) | SARD test (760 tiles, greyscale, people ~16 px) |
|---|---|---|
| YOLOv8n COCO (colour order fixed) | 0.742 [0.695, 0.789] | 0.572 [0.546, 0.598] |
| **YOLOv8n fine-tuned (8,216 labelled aerial images)** | **0.985** [0.971, 0.994] | 0.661 [0.625, 0.697] |
| **Qwen2.5-VL-3B zero-shot P(yes)** (no aerial training) | 0.973 [0.957, 0.986] | **0.754** [0.718, 0.790] |
| Fine-tuned YOLO − VLM (paired, same tiles) | +0.011 [0.000, +0.024] | −0.092 [−0.135, −0.048] |

**Reading**
- With ~8k labelled aerial images a small detector *matches* the zero-shot VLM on clear, high-resolution photos
  (+0.011, CI touching 0) — the VLM gets there with no task-specific training at all.
- On degraded imagery (greyscale, tiny people, heavy upscaling) the VLM is clearly better (−0.092 for YOLO):
  the supervised detector is tied to the scale/appearance it was trained on, the VLM generalises.
- Off-the-shelf COCO YOLO is far behind on both. The RGB/BGR bug found in this round did not explain its weakness
  (0.782 with swapped channels vs 0.742 fixed — within CI); COCO simply doesn't see people from above.
- Flight results for both YOLOs on held-out cities 11-15 follow (domain gap the other way: trained on real, flown in sim).

## Flight — held-out cities 11-15 (frozen code MARK29-imp-g2, 8 survivors / 10 hazards per city)

Same autopilot, only the person detector swapped (`--mode yolo`; fine-tuned = `detector_weights=…/yolo_ft/aerial/weights/best.pt`).
YOLO: 1 run per city. VLM: the adopted new version from p6_final, mean of its 2 runs per city. Computed directly from
each report's `score_vs_ground_truth`.

| Per city (mean over 11-15) | Survivors found /8 | Correct actions | False survivor alarms | Hazards flagged | Crashes |
|---|---|---|---|---|---|
| YOLOv8n COCO | 0.4 | 0.2 | 0.6 | 4.0 | 0 / 5 |
| YOLOv8n fine-tuned (real aerial) | 4.6 | 1.8 | 0.0 | 3.8 | 1 / 5 (city 12) |
| Qwen2.5-VL-3B (new, p6_final) | **5.2** | **4.2** | 0.4 | **8.1** | 1 / 10 (city 12) |

Per city survivors (COCO / fine-tuned / VLM mean): c11 1 / 5 / 6.5 · c12 0 / 2 / 4.5 · c13 1 / 3 / 3 · c14 0 / 7 / 6 · c15 0 / 6 / 6.

Paired by city (bootstrap over the 5 cities, 95% CI):
- Fine-tuned − COCO survivors: **+4.2 [+2.4, +6.0]**, better on 5/5 cities. Real aerial training transfers to the sim.
- Fine-tuned − VLM survivors: −0.6 [−1.8, +0.4] — no clear difference; the city-12 crash (−2.5) drives most of it.
- Fine-tuned − VLM correct actions: **−2.4 [−3.8, −1.0]**. Fine-tuned YOLO finds people but only 9/23 get the right
  action (39%) vs 42/52 (81%) for the VLM run; most YOLO-found survivors were triaged "mobile → deliver water".
  Cause not investigated (the detector path hands a different low frame to the triage step); flagged, not tuned.
- Hazards are not comparable: yolo mode has no semantic hazard detector, its ~4 flags/city are depth-only
  (blocked streets / overhead obstructions).

**Reading.** A small detector trained on ~8k labelled real drone photos gets close to the zero-shot VLM at
*finding* people in the sim, which matches the offline picture (tie on clear imagery). The VLM still wins on
what the mission needs end to end: correct response per survivor and hazards, from one model with no task data.
Caveats: 1 YOLO run per city (VLM 2), n = 5 cities, the city-12 crash is the known blind-inspection problem
(fix staged as MARK30), and the triage gap may be a pipeline issue rather than a detector property.
