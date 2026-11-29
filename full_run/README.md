# Full run recording — sar_city_11 (2026-11-26)

One complete autonomous search-and-rescue mission, recorded by Webots' own movie recorder (3D view, 1920×1080, 25 fps)
with the on-screen action board. The full-length recordings (24:30, real time) are kept outside the repository because of their size. **Demo run — not part of the evaluation** (tag `demo_full`).

| File | What |
|---|---|
| `sar_city_11_full_run_12x.mp4` | 12× speed, 2:03, 20 MB — the 2-minute demo video |
| `frame_05min.png`, `final_frame.png` | Stills at 5:00 and at the end |
| `sar_report_sar_city_11_20261126_150133.*` | Mission report scored against ground truth |
| `events_20261126_143542.csv`, `vlm_calls_20261126_143542.csv` | Event log and every VLM call with its latency |

**Setup:** held-out city 11 (8 survivors, 10 hazards, 4 blocked streets), mode `full`, version `MARK34-board`
(= final evaluated behaviour MARK32-safe3 + the display-only action board), Webots real-time mode, RTX 5060 Ti,
Qwen2.5-VL-3B 4-bit.

**Result:** survivors 7/8 found (7 correct actions), 0 false survivor alarms, hazards 8/10 found
(hazard-flag precision 64%, 5 false hazard flags), blocked streets 4/4 (0 wrong), streets covered 20/20, no crash.
Mission 1,437 s; 6,846 VLM calls, 0.16 s average latency; safety guard stopped 3 inspection moves near obstacles.
For context, the held-out average for this version is 6.0/8 survivors per city — this is a good run, not a typical one.

Re-record any city: `python tools/generate_city_world.py --seed N --mode full --tag demo_full --record full_run/cityN.mp4`,
then open `worlds/sar_city_N.wbt` in Webots (Real-time mode). Recording stops by itself 6 s after the mission report.
Tip: click empty sky before starting so no object is selected (a selected object shows its move handles in the video).
