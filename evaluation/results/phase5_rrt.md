# Phase 5 — VLM-biased RRT: does semantic hazard knowledge make detour planning better?

`tools/vlm_rrt.py`. Test cities 6–10, 100 start/goal pairs per city on street centre lines (≥ 25 m
apart, clear of true hazards), identical pairs and RNG streams for every planner. The **planner's
map is what the drone reported in flight** (its own flags, mistakes included); every path is
**scored against ground truth** (generator geometry). 2D planning at cruise height; beams count as
passable only for planners that know they are beams (they can fly under them).

| Planner (belief) | Success | Safe success¹ | Colliding paths | Median length | Median RRT iterations |
|---|---|---|---|---|---|
| Geometry only (no-VLM flight flags, no semantics) | 54% | 51% | 5.5% | 57 m | 535 |
| Geometry + street-corridor sampling | 54% | 52% | 4.1% | 57 m | 365 |
| **VLM semantics** (gas/fire keep-out 6 m, collapse/debris solid, beam/flood passable) | **65%** | **62%** | 3.7% | 65 m | 650 |
| VLM semantics + corridor sampling (streets the VLM reported clear) | 64% | 62% | 3.1% | 65 m | 423 |
| Oracle (true hazards) — ceiling | 99.8% | 99.8% | 0% | 57 m | 398 |

¹ path found and no collision, no gas/fire exposure, no un-planned beam crossing.

**Paired differences (cluster bootstrap over the 5 cities):**
VLM − geometry: success +10.6 pts [−8.2, +28.2], safe success +11.2 pts [−8.2, +28.8] — positive on
3 of 5 cities, not significant with 5 maps. Corridor sampling: −24% RRT iterations (median ratio 0.75),
no change in success or safety.

**Why the gap to the oracle (99.8%) is perception, not planning:**
- geometry-only fails mostly with *no path* (167/500): false "blocked street" walls and generic obstacles
  disconnect the map;
- VLM-semantic fails mostly because the start/goal lies inside a *false gas keep-out zone* (131/500):
  ~7 false hazard flags per run (mostly gas, see Phase 3 hazard-flag precision) fence off whole streets.
- No planner flew through true gas or fire: the gas cloud is visible to depth and the depth run already
  blocks that street; fire sits at the street side.

**Takeaway:** VLM semantics let the planner use streets a geometry-only map closes (beams, floods)
and avoid unflagged dangers, but its false gas flags cost as much as they gain. The improvement round
(hazard location agreement, no gas on depth events) targets exactly those false flags; the planner will
be re-run on held-out cities 11–15 with flags from the old and the new version to measure the effect.
