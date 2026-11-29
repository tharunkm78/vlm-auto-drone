"""
Merge every mission report into one results table with bootstrapped 95% CIs.

    python tools/aggregate.py                      # all reports
    python tools/aggregate.py --tag phase2         # only runs with this tag
    python tools/aggregate.py --by mode latency_s  # grouping columns (default: version mode latency_s)

Writes evaluation/results/summary.csv, summary.md and runs.csv (one row per mission).
Unit of resampling = one mission (city), so the CI reflects city-to-city variation.
"""

import argparse
import csv
import glob
import json
import math
import os
import random
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "evaluation", "logs")
OUT = os.path.join(ROOT, "evaluation", "results")

METRICS = [  # (column, label, higher_is_better)
    ("recall", "Survivor recall", True),
    ("action_acc", "Correct action (of found)", True),
    ("action_overall", "Correct action (of all)", True),
    ("false_alarms", "False survivor alarms", False),
    ("hazard_rate", "Hazards flagged (type+place)", True),
    ("hazard_precision", "Hazard flag precision", True),
    ("hazard_false", "False hazard flags", False),
    ("blocked_rate", "Blocked streets found", True),
    ("wrong_blocks", "Streets wrongly blocked", False),
    ("coverage", "Street coverage", True),
    ("crashed", "Crash rate", False),
    ("mission_min", "Mission time (min)", False),
    ("fps", "Camera FPS", True),
    ("vlm_latency", "VLM latency (s)", False),
]


HAZARD_MATCH_M = {"flood": 10.0}      # flood water spans ~17 m of street; everything else 7 m (as in scoring)


def hazard_flag_precision(report):
    """Share of hazard flags that land on a ground-truth hazard of the same type.
    Added in Phase 3: recall alone hid a mode that flagged the same flood 28 times."""
    world = os.path.join(ROOT, "worlds", report["mission"] + ".json")
    if not os.path.exists(world):
        return float("nan"), 0
    gt = json.load(open(world, encoding="utf-8"))["ground_truth"]["hazards"]
    flags = [f for f in report.get("flags", []) if f.get("type") == "hazard"]
    if not flags:
        return float("nan"), 0
    ok = sum(1 for f in flags if any(f.get("condition") == h["type"] and
                                     math.hypot(f["x"] - h["x"], f["y"] - h["y"]) < HAZARD_MATCH_M.get(h["type"], 7.0)
                                     for h in gt))
    return ok / len(flags), len(flags) - ok


def load_runs(tag=None):
    runs = []
    for p in sorted(glob.glob(os.path.join(LOGS, "sar_report_*.json"))):
        try:
            r = json.load(open(p, encoding="utf-8"))
        except ValueError:
            continue
        if tag and r.get("tag") != tag:
            continue
        s = r["score_vs_ground_truth"]
        done, total = (int(v) for v in r["coverage_streets"].split("/"))
        found = s["survivors_found"]
        runs.append({
            "file": os.path.basename(p),
            "world": r["mission"],
            "version": r.get("version", "pre-MARK25"),
            "mode": r.get("mode", "full"),
            "tag": r.get("tag", ""),
            "latency_s": float(r.get("latency_s", 0.0)),
            "flags": r.get("config_flags", r.get("flags") if isinstance(r.get("flags"), str) else ""),
            "env": r.get("env", ""),
            "recall": found / s["survivors_total"],
            "action_acc": (s["correct_actions"] / found) if found else 0.0,
            "action_overall": s["correct_actions"] / s["survivors_total"],
            "false_alarms": s["false_positive_flags"],
            "hazard_rate": s["hazards_flagged_correct_type"] / s["hazards_total"],
            "hazard_precision": hazard_flag_precision(r)[0],
            "hazard_false": hazard_flag_precision(r)[1],
            "blocked_rate": s["blocked_streets_detected"] / s["blocked_streets_total"],
            "wrong_blocks": s["streets_wrongly_marked_blocked"],
            "coverage": done / total if total else 0.0,
            "crashed": 1.0 if r.get("crashed") else 0.0,
            "mission_min": r.get("mission_time_s", 0) / 60.0,
            "fps": r.get("avg_camera_fps", 0.0),
            "vlm_latency": r.get("avg_vlm_latency_s", 0.0),
        })
    return runs


def bootstrap_ci(values, n_boot=5000, seed=0):
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def summarise(runs, by):
    groups = defaultdict(list)
    for r in runs:
        groups[tuple(r[k] for k in by)].append(r)
    rows = []
    for key, rs in sorted(groups.items(), key=lambda kv: [str(x) for x in kv[0]]):
        row = dict(zip(by, key))
        row["n_runs"] = len(rs)
        row["worlds"] = " ".join(sorted({r["world"].replace("sar_city_", "c") for r in rs}))
        for col, _, _ in METRICS:
            vals = [r[col] for r in rs if r[col] == r[col]]     # skip NaN (no flags)
            if not vals:
                row[col], row[col + "_ci"] = float("nan"), (float("nan"), float("nan"))
                continue
            m = sum(vals) / len(vals)
            lo, hi = bootstrap_ci(vals)
            row[col] = m
            row[col + "_ci"] = (lo, hi)
        rows.append(row)
    return rows


def fmt(col, v, ci):
    pct = col in ("recall", "action_acc", "action_overall", "hazard_rate", "hazard_precision", "blocked_rate",
                  "coverage", "crashed")
    f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.2f}")
    if ci[0] != ci[0]:          # NaN -> single run
        return f(v)
    return f"{f(v)} [{f(ci[0])}–{f(ci[1])}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None)
    ap.add_argument("--by", nargs="+", default=["version", "mode", "latency_s"])
    a = ap.parse_args()
    runs = load_runs(a.tag)
    if not runs:
        print("no reports found"); return
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "runs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0].keys())); w.writeheader(); w.writerows(runs)
    rows = summarise(runs, a.by)
    with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        cols = a.by + ["n_runs", "worlds"] + [c for c, _, _ in METRICS] + [c + "_lo" for c, _, _ in METRICS] + [c + "_hi" for c, _, _ in METRICS]
        w = csv.writer(f); w.writerow(cols)
        for r in rows:
            w.writerow([r[k] for k in a.by] + [r["n_runs"], r["worlds"]] + [round(r[c], 4) for c, _, _ in METRICS]
                       + [round(r[c + "_ci"][0], 4) for c, _, _ in METRICS] + [round(r[c + "_ci"][1], 4) for c, _, _ in METRICS])
    lines = ["# Results summary", "", f"{len(runs)} missions. Mean [95% bootstrap CI over missions]; "
             "single-run groups show no CI.", ""]
    head = a.by + ["runs", "cities"] + [lab for _, lab, _ in METRICS]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "---|" * len(head))
    for r in rows:
        lines.append("| " + " | ".join([str(r[k]) for k in a.by] + [str(r["n_runs"]), r["worlds"]] +
                                       [fmt(c, r[c], r[c + "_ci"]) for c, _, _ in METRICS]) + " |")
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
