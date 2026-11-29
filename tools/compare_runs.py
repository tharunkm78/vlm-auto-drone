"""
Paired comparison of two configurations on the same cities (improvement round / Phase 6).

Groups sar_report_*.json by tag, then by configuration label:
    old = the three improvements switched off (flags string present), new = defaults (no flags)
Repeats of the same city are averaged first, so each city counts once; CIs are bootstrap over cities,
plus an exact two-sided sign test on per-city survivor differences.

    python tools/compare_runs.py --tag p6_final [--a old --b new] [--mode full] [--exclude file1,file2]
"""
import argparse
import glob
import json
import math
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from aggregate import hazard_flag_precision  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = [("survivors", "Survivors found (of 8)"), ("actions", "Correct actions"), ("false_alarms", "False survivor alarms"),
           ("hazards", "Hazards found (of 10)"), ("haz_prec", "Hazard-flag precision"), ("haz_false", "False hazard flags"),
           ("coverage", "Street coverage"), ("crashed", "Crashes"), ("minutes", "Mission time (min)")]


def label(r):
    cfg = r.get("config_flags", r.get("flags") if isinstance(r.get("flags"), str) else "")
    return "old" if cfg else "new"


def load(tag, mode, exclude):
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "evaluation", "logs", "sar_report_*.json"))):
        if os.path.basename(p) in exclude:
            continue
        r = json.load(open(p, encoding="utf-8"))
        if r.get("tag") != tag or (mode and r.get("mode") != mode):
            continue
        s = r["score_vs_ground_truth"]
        done, total = (int(v) for v in r["coverage_streets"].split("/"))
        hp, hf = hazard_flag_precision(r)
        rows.append({"file": os.path.basename(p), "seed": r["seed"], "cfg": label(r), "survivors": s["survivors_found"],
                     "actions": s["correct_actions"], "false_alarms": s["false_positive_flags"],
                     "hazards": s["hazards_flagged_correct_type"], "haz_prec": hp, "haz_false": hf,
                     "coverage": done / total if total else 0.0, "crashed": 1.0 if r.get("crashed") else 0.0,
                     "minutes": r.get("mission_time_s", 0) / 60})
    return rows


def per_city(rows, cfg):
    g = defaultdict(list)
    for r in rows:
        if r["cfg"] == cfg:
            g[r["seed"]].append(r)
    return {s: {m: sum(x[m] for x in rs if x[m] == x[m]) / max(1, sum(1 for x in rs if x[m] == x[m])) for m, _ in METRICS}
            | {"n": len(rs)} for s, rs in g.items()}


def boot(diffs, n=5000, seed=0):
    if len(diffs) < 2:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    m = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n) - 1]


def sign_test(diffs):
    pos, neg = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n, k = pos + neg, min(pos, neg)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", default="full")
    ap.add_argument("--a", default="old")
    ap.add_argument("--b", default="new")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = load(a.tag, a.mode, set(x for x in a.exclude.split(",") if x))
    A, B = per_city(rows, a.a), per_city(rows, a.b)
    cities = sorted(set(A) & set(B))
    lines = [f"# {a.tag}: {a.b} vs {a.a} ({len(cities)} paired cities, mode {a.mode})", "",
             "Per city (repeats averaged):", "", "| City | runs a/b | " + " | ".join(f"{t} ({a.a} → {a.b})" for _, t in METRICS[:6]) + " |",
             "|" + "---|" * 8]
    for c in cities:
        lines.append(f"| {c} | {A[c]['n']}/{B[c]['n']} | " + " | ".join(f"{A[c][m]:.2f} → {B[c][m]:.2f}" for m, _ in METRICS[:6]) + " |")
    lines += ["", "| Metric | " + a.a + " (mean) | " + a.b + " (mean) | difference [95% CI over cities] | sign test p (cities) |",
              "|---|---|---|---|---|"]
    for m, t in METRICS:
        d = [B[c][m] - A[c][m] for c in cities]
        lo, hi = boot(d)
        ma = sum(A[c][m] for c in cities) / len(cities) if cities else float("nan")
        mb = sum(B[c][m] for c in cities) / len(cities) if cities else float("nan")
        lines.append(f"| {t} | {ma:.2f} | {mb:.2f} | {sum(d) / len(d) if d else float('nan'):+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                     f"{sign_test(d):.2f} |")
    lines += ["", f"Files: {len(rows)} reports ({', '.join(sorted(r['file'] for r in rows))})"]
    text = "\n".join(lines)
    print(text)
    if a.out:
        open(os.path.join(ROOT, a.out), "w").write(text + "\n")


if __name__ == "__main__":
    main()
