"""
Held-out comparison for the inspection-safety fix (MARK32-safe3) vs the adopted improvement-round version.

    python tools/p7_compare.py [--a-tag p6_final --a-cfg new] [--b-tag p7c_safety] [--out evaluation/results/p7_safety.md]

A = MARK29-imp new (p6_final, defaults) ; B = MARK32-safe3 (p7c_safety). Repeats per city are averaged, CIs are a
bootstrap over cities (each city counts once), sign test on per-city differences. Also counts inspect_stop events and
false "passed on the left/right" debris flags within 20 s after an inspection task ended (events_*.csv is named by run
start time, reports by run finish time; each report is paired with the latest events file that started before it).
"""
import argparse, csv, datetime, glob, json, math, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from compare_runs import METRICS, boot, sign_test, label  # noqa: E402
from aggregate import hazard_flag_precision, HAZARD_MATCH_M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "evaluation", "logs")
TASK_END = ("inspect_clear", "respond_abort", "payload_delivered", "call_medic", "call_extraction", "inspect_stop",
            "inspect_second_look")


def events_for(report_path):
    fin = datetime.datetime.strptime(os.path.basename(report_path)[-20:-5], "%Y%m%d_%H%M%S")
    best = None
    for e in glob.glob(os.path.join(LOGS, "events_*.csv")):
        st = datetime.datetime.strptime(os.path.basename(e)[7:22], "%Y%m%d_%H%M%S")
        if st < fin and (fin - st).total_seconds() < 3600 and (best is None or st > best[0]):
            best = (st, e)
    return best[1] if best else None


def event_stats(report_path, r):
    e = events_for(report_path)
    if not e:
        return float("nan"), float("nan")
    gt = json.load(open(os.path.join(ROOT, "worlds", r["mission"] + ".json"), encoding="utf-8"))["ground_truth"]["hazards"]
    stops, post, last = 0, 0, -1e9
    for row in list(csv.reader(open(e, encoding="utf-8")))[1:]:
        t, name = float(row[1]), row[2]
        if name == "inspect_stop":
            stops += 1
        if name in TASK_END:
            last = t
        if name == "flag" and len(row) > 6:
            try:
                f = json.loads(row[6])
            except ValueError:
                continue
            if f.get("type") != "hazard" or "passed on" not in f.get("detail", ""):
                continue
            ok = any(f.get("condition") == h["type"] and
                     math.hypot(f["x"] - h["x"], f["y"] - h["y"]) < HAZARD_MATCH_M.get(h["type"], 7.0) for h in gt)
            if not ok and t - last < 20:
                post += 1
    return stops, post


def load(tag, cfg):
    rows = []
    for p in sorted(glob.glob(os.path.join(LOGS, "sar_report_*.json"))):
        r = json.load(open(p, encoding="utf-8"))
        if r.get("tag") != tag or r.get("mode") != "full" or (cfg and label(r) != cfg):
            continue
        s = r["score_vs_ground_truth"]
        done, total = (int(v) for v in r["coverage_streets"].split("/"))
        hp, hf = hazard_flag_precision(r)
        stops, post = event_stats(p, r)
        rows.append({"file": os.path.basename(p), "seed": r["seed"], "version": r.get("version"),
                     "survivors": s["survivors_found"], "actions": s["correct_actions"],
                     "false_alarms": s["false_positive_flags"], "hazards": s["hazards_flagged_correct_type"],
                     "haz_prec": hp, "haz_false": hf, "coverage": done / total if total else 0.0,
                     "crashed": 1.0 if r.get("crashed") else 0.0, "minutes": r.get("mission_time_s", 0) / 60,
                     "stops": stops, "post_debris": post})
    return rows


EXTRA = [("stops", "inspect_stop events"), ("post_debris", "False debris flags < 20 s after an inspection")]


def per_city(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["seed"]].append(r)
    out = {}
    for s, rs in g.items():
        out[s] = {"n": len(rs)}
        for m, _ in METRICS + EXTRA:
            vals = [x[m] for x in rs if x[m] == x[m]]
            out[s][m] = sum(vals) / len(vals) if vals else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-tag", default="p6_final"); ap.add_argument("--a-cfg", default="new")
    ap.add_argument("--b-tag", default="p7c_safety"); ap.add_argument("--b-cfg", default="")
    ap.add_argument("--a-name", default="MARK29-imp"); ap.add_argument("--b-name", default="MARK32-safe3")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    RA, RB = load(a.a_tag, a.a_cfg), load(a.b_tag, a.b_cfg)
    A, B = per_city(RA), per_city(RB)
    cities = sorted(set(A) & set(B))
    L = [f"# {a.b_tag} ({a.b_name}) vs {a.a_tag} {a.a_cfg} ({a.a_name}) — {len(cities)} paired cities", "",
         f"Runs: {a.a_name} {len(RA)}, {a.b_name} {len(RB)} (versions in B: {sorted(set(r['version'] for r in RB))}).", "",
         "Per city (repeats averaged):", "",
         "| City | runs a/b | " + " | ".join(f"{t} (a → b)" for _, t in METRICS[:6]) + " | Crashes (a → b) |",
         "|" + "---|" * 9]
    for c in cities:
        L.append(f"| {c} | {A[c]['n']}/{B[c]['n']} | " + " | ".join(f"{A[c][m]:.2f} → {B[c][m]:.2f}" for m, _ in METRICS[:6])
                 + f" | {A[c]['crashed'] * A[c]['n']:.0f} → {B[c]['crashed'] * B[c]['n']:.0f} |")
    L += ["", f"| Metric | {a.a_name} (mean) | {a.b_name} (mean) | difference [95% CI over cities] | sign test p (cities) |",
          "|---|---|---|---|---|"]
    for m, t in METRICS + EXTRA:
        d = [B[c][m] - A[c][m] for c in cities if A[c][m] == A[c][m] and B[c][m] == B[c][m]]
        if not d:
            continue
        lo, hi = boot(d)
        ma = sum(A[c][m] for c in cities) / len(cities)
        mb = sum(B[c][m] for c in cities) / len(cities)
        L.append(f"| {t} | {ma:.2f} | {mb:.2f} | {sum(d) / len(d):+.2f} [{lo:+.2f}, {hi:+.2f}] | {sign_test(d):.2f} |")
    ca, cb = sum(r["crashed"] for r in RA), sum(r["crashed"] for r in RB)
    L += ["", f"Crashes in total: {a.a_name} {ca:.0f} of {len(RA)} runs, {a.b_name} {cb:.0f} of {len(RB)} runs.", "",
          f"Files A: {', '.join(r['file'] for r in RA)}", "", f"Files B: {', '.join(r['file'] for r in RB)}"]
    text = "\n".join(L)
    print(text)
    if a.out:
        open(os.path.join(ROOT, a.out), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
