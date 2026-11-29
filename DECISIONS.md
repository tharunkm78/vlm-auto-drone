# Design decisions and the evidence behind them

Each entry: **what** was decided, **why**, and the **evidence** (with the MARK where it happened).
Use this to explain the system from first principles.

---

### 1. Run the VLM in a separate process, never in the control loop  (MARK2)
**Why.** Webots advances physics only when the controller returns from `step()`. A blocking 3-20 s VLM call froze the
whole simulation, which is why the original ran at ~2 FPS.
**How.** `vlm_worker.py` spawns a GPU process; the controller sends at most one request at a time and polls for results
without blocking. The camera renders every 64 ms instead of every 8 ms physics step.
**Evidence.** 2 FPS → 15 FPS at real-time x0.95 (MARK1 vs MARK2), unchanged ever since.

### 2. GPU-only, no CPU fallback  (MARK2)
**Why.** A CPU fallback hides misconfiguration and silently degrades perception to unusable latency (19.7 s/call
logged in MARK1). The drone stays grounded and the console says why if CUDA is missing.

### 3. Qwen2.5-VL-3B in 4-bit instead of the proposal's 7B
**Why.** The real GPU is an 8 GB RTX 5060 Ti (proposal assumed 16 GB). 3B-4bit uses ~3.3 GB, leaving room for Webots
rendering three cameras. The vision encoder stays in bf16 because its MLP width (3420) is not aligned for the fast 4-bit
kernel, so quantising it was slower.

### 4. Compact outputs  (MARK3)
**Why.** Qwen pretty-printed JSON; the indentation alone cost ~150 tokens. One-line JSON cut latency 4.8 s → 1.6 s.
Later decisions go further and avoid generation entirely (see 7).

### 5. Fly between buildings, not over them; forward + down cameras + depth  (MARK8)
**Why.** Flying over debris cannot see survivors under/near it, and the proposal's motivating case ("the corridor under
the tilted slab is passable") needs street-level flight. The down camera finds people; the forward camera sees hazards;
the depth sensor makes obstacle avoidance reliable (edge detection sees walls everywhere in a street canyon).

### 6. Navigation from depth + a pre-disaster street map, not from the VLM
**Why.** Obstacle avoidance must run every frame; the VLM runs at ~5 Hz at best. Depth handles geometry
(beam → go under/over, slab → change lane, wall → try both lanes → mark street blocked); the street map gives coverage
and rerouting. The VLM is used for what geometry cannot answer: *what* something is and *what to do about it*.

### 7. Read token probabilities, not generated words  (MARK18-19) — the central finding
**Why.** The 3B model's yes/no answers followed the prompt wording, not the image:
- with an "if none, answer no / output []" escape clause it answered "No" 32/33 times and `[]` 7/7 times;
- without it, it invented people on empty road.
P(yes) from the logits separates people from empty road (AUC 0.84 on 105 hand-labelled frames).
**Evidence.** Survivor recall 2/8 with many false alarms (MARK10) → 6-7/8 with 0 false alarms (MARK19-24).

### 8. Two-stage person confirmation with grounding  (MARK13-17)
**Why.** One frame's probability is noisy. Pipeline: scan P(person) ≥ 0.12 (high recall) → Qwen grounding box →
pixel → ground position → fly over it → P(person) at 4 m ≥ 0.30 (or scan ≥ 0.15 and low ≥ 0.10 for half-buried people)
→ zoom-in crop check if only a box supports it.
**Evidence.** Box positions within 0.1-0.9 m of true survivors; false alarms 0 on cities 4-5.

### 9. Side view for triage + contextual calibration  (MARK21-22)
**Why.** From straight above, standing and lying look alike (a head and shoulders). The drone backs off 3 m, drops to
2.6 m and tilts the forward camera at the person, then asks a 4-way multiple-choice question answered from the letter
probabilities. The model favours "trapped"; asking the same question about blank images measures that bias, which is
divided out (Zhao et al., 2021, *Calibrate Before Use*).
**Evidence.** Correct action 1/6 (MARK19) → 6/6 (MARK22, held-out city 4), 6/7 (MARK24, held-out city 5).

### 10. Per-hazard thresholds instead of argmax  (MARK22)
**Why.** The model answers "collapsed building" for ~97% of street views (479/492), so argmax never reports fire or gas.
Per-class probability thresholds were fitted against auto-labelled frames from city 3 (ground truth + drone pose) and
tested on cities 4-5.
**Evidence.** Hazards flagged with the right type and place: 1-2/10 (MARK19-20) → 6/10 (city 4) → 9/10 (city 5).

### 11. Depth events trigger classification  (MARK22)
**Why.** The fire's smoke column made the drone dodge, which used to be logged as "beam"/"debris". Now each depth event
asks "what is this?" (collapse / gas / fire / beam) before flagging.

### 12. Gas vs collapse uses the approach, not one snapshot  (MARK23)
**Why.** At the wall the two look alike (P(gas) ~0.4 for both on some maps). The forward camera's P(gas) during the
last 10 s of approach differs (gas 0.27 vs collapse 0.16-0.17). Final rule: snapshot + 3 x approach ≥ 1.0.
**Caveat.** Fitted on 6 blocked streets; one collapse scored 0.98. To be replaced by a learned model (Phase 3).

### 13. Safety: position hold, slew limits, attitude guard  (MARK4-6, MARK24)
**Why.** Abrupt brake commands flipped the drone (MARK4); a translucent smoke column triggered stacked manoeuvres that
crashed it once (MARK23). Commands are rate-limited, and if roll/pitch exceed 0.5 rad all movement is dropped until the
drone levels.

### 14. Evaluation hygiene
- The drone never sees ground truth; it is used only to score the mission afterwards.
- Thresholds tuned on dev cities (1-5, mostly city 3); results quoted on held-out cities.
- Every flag stores the image it was based on; every VLM call is logged with latency.
- Worlds are generated from seeds, so any course can be rebuilt exactly.

### 15. Hysteresis on avoidance + flight recorder  (Phase 2 working copy)
- **Evidence:** two crashes at the same spot in city 5 (MARK23 and the Phase 1 acceptance run), both at the translucent smoke column next to a fire. No solid object nearby; the depth image flickers through the smoke, so the raw decision can switch descend/left/right every frame.
- **Decision:** a new manoeuvre must persist 3 frames and the previous one must have been held 0.8 s (bypassed under 1.5 m). The flight recorder dumps 10 s of state on any guard trip so the next crash can be diagnosed from data instead of guesswork.
- **Follow-up (recorder data, city 6 no-VLM crash at t = 443 s):** the cause was not smoke flicker. Next to a beam, `decide()` allowed descending only while altitude - 1.6 >= min_alt, so each descent cancelled itself after a few cm and flipped to climb (period ~1.4 s). The drone hovered 0.8-1.2 m from the beam, drifted in at ~6 cm/s and clipped it with zero roll commanded. Fix: once a vertical manoeuvre starts it is kept for the whole encounter, and under 1.2 m the drone backs off before anything else.

### 16. Quadrant re-centre instead of rejecting off-centre targets  (Phase 2 working copy)
- **Evidence:** rejected low-look frames from the city 5 acceptance run. One showed the stranded survivor at the edge of the frame on a car roof (a raised target shrinks the camera footprint); one showed a clearly visible lying person off-centre with P(person) = low; grounding returned no box for either.
- **Decision:** on a failed look, score four overlapping quadrants upscaled to the full token budget; if the best one passes, fly over its centre and look once more. An independent second look keeps false alarms in check; the cost is about 1 s of GPU per failed look.

### 17. Deliveries: fly over, then descend  (Phase 2 working copy)
- **Evidence:** two crashes (city 5 re-run t = 690 s, city 6 t = 774 s), both while delivering water to the stranded survivor on the flooded car. The drone dropped to 1.6 m while flying in from the side-view point 3 m away and hit the car.
- **Decision:** move over the drop point at 2.6 m, then descend vertically to min_altitude (2.2 m) so raised targets keep clearance; abort to climb if depth sees anything under 1.2 m. Reports now carry version `MARK26-p2.1`, and full-system runs made before this fix are re-run so the Phase 2 comparison uses one code version.

### 18. Release commitment at the altitude limit + soft blocks  (Phase 3 working copy)
- **Evidence:** city 7 (full re-run and no-VLM) landed early with 14/19 streets. A committed climb reached the 7.7 m ceiling with the obstacle still ahead (or a descent hit the 2.2 m floor), the drone hovered with no forward motion, and the stuck watchdog marked a passable street blocked. With one real block next to it the planner found nothing reachable and landed in place.
- **Decision:** at the altitude limit the vertical commitment hands over to a side step or stop (never the opposite vertical direction, which was the beam limit cycle). Streets blocked only for "no progress" are soft: before ending the mission or giving up on returning, they are reopened once.

### 19. Linear probes on frozen VLM features (Phase 3)
- **Data:** 8,139 auto-labelled frames (labels from ground truth + pose, checked by eye). Train/select on 10 dev cities (seeds 1-5, 16-20), test on cities 6-10; CIs are cluster bootstraps over cities.
- **Evidence (test cities):** person AUC zero-shot P(yes) 0.951 → probe on layer -1 0.998 (+0.048 [+0.023, +0.073]); biggest gains on trapped (0.92 → 1.00), stranded (0.84 → 1.00) and partly-visible people (0.67 → 0.89). Mobile people on open street are detected at AUC 0.999 and the probe's false-alarm rate does not rise next to rubble, so it is not a rubble shortcut. Hazard frame classification: zero-shot letter probabilities are weak (fire 0.72, gas 0.76, flood 0.40, collapse 0.35 AUC); probes reach 0.95 / 0.995 / 0.98 / 0.94. Zero-shot P(yes) is under-confident (ECE 0.074); Platt scaling 0.016.
- **Sim-to-real:** applied unchanged to real HERIDAL / SARD tiles the probe ranks at least as well as zero-shot (0.980 vs 0.973; 0.790 vs 0.756), but its simulator thresholds do not transfer (67% FPR at scan on HERIDAL). ~300 labelled real tiles recalibrate it (recall 0.92 at precision 0.95). Details: evaluation/results/phase3_sim2real.md.
- **Offline decision:** passed the frame-level gate (CI above zero) → new run mode `probe` (thresholds from out-of-fold dev predictions, tools/train_flight_probes.py; same forward pass, 0.21 s vs 0.16 s).
- **Flight verdict (evaluation/results/phase3_flight.md): REJECTED for flight; zero-shot stays the default.** Hybrid (probe scans, zero-shot close look) 24/40 survivors vs 29/40 for the baseline on cities 6-10 (4 losses, 1 tie; 0 crashes and 0 false alarms in both). Four variants, four lessons: (1) hazard probes: frame-level accuracy ≠ flag-level accuracy (41 false hazard flags/run); (2) a mode-gating bug silently disabled the re-centre in probe mode; (3) the probe under-scores people at the 4 m close look it never saw in training (distribution shift); (4) operating points matched on all frames don't transfer to a multi-stage pipeline whose stages see a selected, harder subset. `probe` mode remains available for future work (collect close-look frames, pick thresholds on dev flights). Cities 11-15 untouched for Phase 6.

### 20. Improvement round: second close look + hazard location agreement + no gas on depth events (MARK29 → working copy)
- **Why:** on cities 6-10, 7 of 11 missed survivors were rejected at the close look; 70 false hazard flags came mostly from forward-camera gas (26) and depth events labelled gas (12, none correct). Duplicates were already merged (only 2), so no work there.
- **Changes (each switchable via --flags):** (1) if the close look fails but the cruise scan saw a person (P >= 0.15), climb back to the scan position, re-box the person within 4 m and descend once more; (2) a forward-camera hazard is flagged only when two independent sightings agree within 4 m; (3) depth events are never labelled gas.
- **Pre-registered gate on dev cities 1-5** (fixed before any result): adopt iff survivors(new) >= survivors(old) - 1, false hazard flags(new) < old, crashes(new) <= old. Result (evaluation/results/imp_dev_gate.md): survivors 29 → 31, correct actions 24 → 28, false hazard flags 38 → 24 (hazard-flag precision 52% → 66%, CI over cities [+6, +24] pts), hazards found 39 → 44, 0 crashes either way, +0.8 min per mission → **ADOPTED**. City 1's first old run shared the GPU with a stray Webots instance and was replaced by a clean repeat (both found 6).
- **Honest note on the second look:** it fired 14 times in 5 runs; the re-box landed within ~0.1 m of the first estimate in most cases and the close look failed again, so most of the survivor gain is not from it (location error is not the main cause of close-look rejections). The hazard changes carry the clear, consistent improvement.
- **Held-out verdict (cities 11-15, 20 runs, evaluation/results/phase6_final.md):** the hazard changes replicate — precision 50% → 66% (CI +7 to +25 pts), false hazard flags 7.2 → 4.3 per run (CI −4.9 to −1.2), hazards found +1.2 of 10. Survivor detection does not improve (5.4 → 5.2 of 8, CI −1.5 to +1.2); the second close look shows no benefit on dev or held-out cities. False survivor alarms 0 → 0.4/run (not linked to second looks). Crashes 1 vs 1, same root cause (blind inspection manoeuvres). **Recommendation:** keep the two hazard changes; the second look is a candidate for removal (simpler, no measured benefit) — not separately validated, so reported as a recommendation, not a result.

### 21. Robustness test design flaw found and fixed: GPS drift model (Phase 4b)
- **Evidence:** all three GPS-drift runs (cities 11-13, sigma 1.5 m) crashed 29-75 s after take-off. Cause in the *test*, not the drone: the drift was added to the GPS fix every 8 ms physics step and the controller differences GPS fixes to get velocity — ~3.5 cm random steps per 8 ms = ~4 m/s of fake velocity noise.
- **Fix:** velocity from the true position change (stands in for GPS Doppler / IMU fusion), drift applied to the navigation position only and updated at 5 Hz like a receiver. The three runs are re-queued; the v1 runs stay in the logs as an invalid test (version MARK29-imp, env gps=1.5).

### 22. Fair trained-detector baseline (Phase 4a)
- YOLOv8n fine-tuned on 8,216 real aerial images (HERIDAL + SARD; val mAP50 0.844). On unseen real tiles it matches the zero-shot VLM on clear HERIDAL photos (AUC 0.985 vs 0.973, diff +0.011 [0.000, +0.024]) and loses clearly on degraded SARD tiles (0.661 vs 0.754, −0.092 [−0.135, −0.048]). Off-the-shelf COCO YOLO: 0.742 / 0.572. Also found and fixed: our detector fed RGB to Ultralytics, which expects BGR — the fix did not change COCO's weakness (0.782 → 0.742, within CI). See evaluation/results/phase4_real_detectors.md.

### 23. Inspection moves look where they go and back away on depth (MARK30-safe)
Four crashes over Phases 6/4 had one cause: inspection manoeuvres were blind PD moves while the depth camera only
looks forward — city 15 old (approach), city 12 new (side_move flew 3 m backwards), city 12 fine-tuned YOLO (descend,
front 0.88 m), city 13 GPS drift (descend; the position hold tracked a drifting fix and slid the drone 4 m into an
obstacle, front 5.2 → 1.1 m with nothing reacting). Fix (`sar.inspect_safe_moves`, default on): turn to face the
direction of travel and translate only when facing it; whenever front depth < 1.2 m during descend / side_move /
reacquire_move, pitch backwards on depth alone (no GPS hold point, which can itself drift) and do the stage from
wherever the drone ends up; near the target turn to the look heading (face the person for the side view, scan yaw for
the second look) before looking. Kinematic mock tests reproduce the old backwards crash and the drift slide and pass
with the fix (tests/test_inspect_safety.py). Old behaviour: `--flags inspect_safe_moves=false`. Verification:
dev cities 1-5 x1 with a gate fixed in advance, then held-out 11-15 x2 — the held-out cities are being used a second
time because the crashes were observed there; reported as such. Snapshot before the change: MARK30.

**Dev gate result (p7_safety_dev, 2026-11-09): FAILED.** Survivors 31 → 30, crashes 0 → 0, but false hazard flags
24 → 37 and correct actions 28 → 22 (evaluation/results/p7_safety_dev_gate.md). Held-out runs cancelled. Two side
effects of turning during inspections, both diagnosed on dev data: navigation resumed facing the inspection heading
(15 spurious "passed on left/right" debris flags within 20 s of an inspection, 0 before) and the side view was placed
along the turned heading (injured → trapped 2 → 7). **MARK31-safe2:** restore the street heading in the climb stage
before navigation resumes, and place the side-view point along the street heading (pre-MARK30 geometry). Same gate
re-run on dev 1-5 (p7b_safety_dev); held-out 11-15 x2 only if it passes. Snapshot before: MARK31.

**MARK31-safe2 dev gate (p7b, 2026-11-09): FAILED** — false hazard flags 24 → 42 (34 after 4 cities), survivors 30,
actions 21, 0 crashes (p7b_safety_dev_gate.md). Post-inspection debris flags remained (13 vs 0): the avoidance filter
carries the manoeuvre committed during the inspection into navigation. **MARK32-safe3** resets the filter when a task
ends and suppresses depth-event flags for 3 s. Pre-committed as the last iteration: if its dev gate fails, the final
system is MARK29-imp behaviour (`inspect_safe_moves: false`) and inspection safety stays a known weakness.
Snapshot before: MARK32.

**MARK32-safe3 dev gate (p7c, 2026-11-09): PASSED** — survivors 31 (= reference), false hazard flags 24 (=), crashes 0,
correct actions 26 (28), post-inspection debris flags 0 (p7c_safety_dev_gate.md). Held-out 11-15 x2 (p7c_safety) running;
verdict follows in evaluation/results/p7_safety.md.

**Held-out verdict (p7c_safety, cities 11-15 x2, 2026-11-09): KEPT — MARK32-safe3 is the final version.** vs the adopted
improvement-round version: crashes 1 → 0 of 10, coverage 93% → 100%, survivors 5.2 → 6.0 (+0.8 [+0.3, +1.4], mostly the
reference's crash run ending early), false hazard flags 4.3 → 5.0 (+0.7 [−0.5, +1.5], not clearly worse), correct actions
4.2 → 4.5, missions ~2 min longer (evaluation/results/p7_safety.md). Final snapshot: MARK33.

### Known weaknesses (honest list)
- ~~Inspection moves ignore depth~~ — fixed in MARK32-safe3 (#23): 0 crashes in 15 runs since (5 dev + 10 held-out); a 1-in-10 crash rate can't be ruled out with this sample. Inspections now take longer (~2 min per mission).
- Hazard-flag precision ~63-66% on held-out cities (≈4-5 false hazard flags per run; 53% before the improvement round).
- Triage (correct action per found survivor) is the weakest stage; the fine-tuned YOLO path triages worse still (39%).
- GPS drift (σ 1.5 m) lowers hazard-flag precision (66% → 49%) and raises false survivor alarms; dusk costs ~1.4 survivors per city.
- Flood water is not detected (down-camera question gives P ≈ 0.5 everywhere).
- Stranded-on-a-car is usually triaged as standing (the action, deliver water, is still acceptable).
- ~1 in 8 survivors missed, usually half-buried.
- Several thresholds are hand-fitted on small samples → Phase 3 replaces them with cross-validated models.
- The drone relies on GPS and a street map; GPS denial is not handled.
