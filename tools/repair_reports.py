"""
Repair reports written by MARK29-imp before the key fix: the config-flags string overwrote the
report's list of detected flags. Moves the string to "config_flags" and rebuilds "flags" from the
run's events CSV (every flag is logged there as JSON). Idempotent.
    python tools/repair_reports.py
"""
import csv
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "evaluation", "logs")


def stamp(p):
    b = os.path.basename(p).rsplit(".", 1)[0].split("_")
    return b[-2] + b[-1][:6]


def main():
    events = sorted(glob.glob(os.path.join(LOGS, "events_*.csv")), key=stamp)
    fixed = 0
    for p in sorted(glob.glob(os.path.join(LOGS, "sar_report_*.json"))):
        r = json.load(open(p, encoding="utf-8"))
        if not isinstance(r.get("flags"), str):
            continue
        t = stamp(p)
        ev = [e for e in events if stamp(e) <= t]
        if not ev:
            continue
        flags = []
        for row in csv.reader(open(ev[-1], encoding="utf-8")):
            if len(row) > 6 and row[2] == "flag":
                try:
                    flags.append(json.loads(row[6]))
                except ValueError:
                    pass
        r["config_flags"] = r["flags"]
        r["flags"] = flags
        r["flags_rebuilt_from"] = os.path.basename(ev[-1])
        json.dump(r, open(p, "w", encoding="utf-8"), indent=2)
        fixed += 1
        print(f"repaired {os.path.basename(p)}: {len(flags)} flags from {os.path.basename(ev[-1])}")
    print(f"{fixed} report(s) repaired")


if __name__ == "__main__":
    main()
