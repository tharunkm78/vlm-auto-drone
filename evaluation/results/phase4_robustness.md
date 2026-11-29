# Phase 4b — robustness: fog, dusk, GPS drift (new version, held-out cities 11-13)

One run per city per condition (indicative, not a powered comparison). Clean = the same cities' Phase 6
new-version runs (2 per city, averaged). Environment set by the world generator (`--env`): fog = Webots Fog,
visibility 25 m; dusk = background + light luminosity 0.25; GPS drift = Gauss-Markov position error,
sigma 1.5 m, tau 30 s.

| Condition | Survivors (of 8) | Correct actions | Hazards (of 10) | Hazard-flag precision | Coverage | Crashes |
|---|---|---|---|---|---|---|
| Clean | 4.7 | 3.8 | 7.7 | 66% | 89% | 1 of 6 |
| Fog (25 m) | 5.0 | 4.7 | 9.0 | 69% | 100% | 0 of 3 |
| Dusk (25% light) | 3.3 | 3.0 | 9.0 | 62% | 100% | 0 of 3 |
| GPS drift 1.5 m (v1 model) | — invalid test — | | | | | 3 of 3 |
| **GPS drift 1.5 m (v2 model)** | 4.0 | 2.7 | 8.0 | 49% | 89% | 1 of 3 |

- **Fog** does not degrade the mission at this visibility: the down camera at 5 m sees through it, and hazards are
  flagged within 25 m anyway.
- **Dusk** costs ~1.4 survivors per city (person detection in low light); hazard detection holds.
- **GPS drift v1** was a flawed test (drift added every 8 ms before the controller differenced positions into
  velocity → ~4 m/s fake velocity noise, crashes at 29-75 s). Model fixed (position-only drift at 5 Hz; velocity
  from true motion, standing in for Doppler/IMU fusion) and re-run — results below when complete.

**GPS drift v2 result (re-run 2026-11-08, version MARK29-imp-g2, cities 11-13, 1 run each).**
Per city: c11 6 survivors / 8 hazards / full coverage; c12 5 / 9 / full; c13 crashed at t886 (1 survivor, 67% coverage).
- Navigation survives 1.5 m drift: two of three runs covered every street and found as many survivors as clean.
- Costs that do show: false survivor alarms 2 per run on c11-c12 (clean: 1 in 6 runs), hazard-flag precision
  49% vs 66% (more flags placed off the true hazard / duplicated: 13-20 hazard flags per run). Both are
  consistent with projecting detections from a drifting position estimate.
- The c13 crash is the known blind-inspection mechanism, made worse by drift: during the inspect *descend* the
  position hold tracked the drifting GPS fix, so the drone physically slid toward an obstacle (front depth fell
  5.2 m → 1.1 m over 4 s with nothing reacting) and hit it. This is the 4th crash of this type and changes the
  MARK30 fix: the depth guard must back away on depth alone (not only stop at a GPS point), see DECISIONS 23.
