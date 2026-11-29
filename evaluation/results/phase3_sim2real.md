# Phase 3 — does the simulator-trained person probe transfer to real drone photos?

Probe: linear model on layer -1 of Qwen2.5-VL-3B (person question), trained and calibrated on
simulator frames from dev cities only. Applied unchanged to real tiles. AUC CIs: bootstrap over images.

| Dataset | Tiles (pos) | Zero-shot P(yes) AUC | Sim-trained probe AUC | Probe − zero-shot |
|---|---|---|---|---|
| HERIDAL test (colour, 4000×3000, people ~60 px, 448 px tiles) | 674 (337) | 0.973 [0.956, 0.985] | 0.980 [0.968, 0.989] | +0.008 [−0.001, +0.018] |
| SARD (greyscale, resized, people ~16 px, 80×60 tiles) | 760 (364) | 0.756 [0.719, 0.791] | 0.790 [0.755, 0.824] | +0.034 [+0.013, +0.055] |

**Ranking transfers.** The probe never saw a real image, yet it ranks real tiles at least as well as
the zero-shot readout (significantly better on the hard SARD case).

**Operating points do not transfer.** With the simulator thresholds the probe flags 67% of empty
HERIDAL tiles at the scan threshold and 17% at the confirm threshold, and misses most SARD people.
Calibration is domain-specific.

**A small real calibration set fixes it.** Re-fitting only the Platt layer and the threshold on half
the images (~320–380 labelled tiles) and testing on the other half (20 random splits):

| Dataset | Probe: ECE, recall @ precision | Zero-shot: ECE, recall @ precision |
|---|---|---|
| HERIDAL | 0.035, 0.92 @ 0.95 | 0.039, 0.91 @ 0.96 |
| SARD | 0.082, 0.23 @ 0.95 | 0.059, 0.15 @ 0.93 |

**Takeaway for deployment:** learned probes on frozen VLM features are cheap (same forward pass) and
their ranking survives the sim-to-real gap, but every new camera/domain needs a few hundred labelled
frames to set thresholds. Zero-shot P(yes) needs the same recalibration (its sim thresholds give
14% FPR on HERIDAL). For reference, the COCO detector scored AUC 0.782 (HERIDAL) and 0.572 (SARD).
