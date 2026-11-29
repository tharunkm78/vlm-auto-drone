"""
Phase 3 — learned decisions on top of the frozen VLM.

Reads the auto-labelled frames (dataset/<run>/labels.csv) and the hidden-state features the
offline GPU job wrote next to them (features_down.npz, features_fwd.npz), then compares, on
cities the probes never saw:

  person (down camera)   zero-shot P(yes)  ->  Platt-calibrated P(yes)  ->  linear probe per layer
  hazards (fwd camera)   zero-shot letter probabilities  ->  one-vs-rest linear probes

Split: dev cities (seeds 1-5, 16-20) for training and model selection (leave-one-city-out CV),
test cities (seeds 6-15) touched once for the final numbers. Confidence intervals are cluster
bootstraps over cities, because frames from one city are not independent.

    python tools/probes.py                 # everything -> evaluation/results/phase3_*
    python tools/probes.py --task person
"""

import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "evaluation", "results")
DEV_SEEDS = set(range(1, 6)) | set(range(16, 21))
TEST_SEEDS = set(range(6, 16))
LAYERS = ("layer-1", "layer-8", "layer18")
HAZARD_CLASSES = {          # hazard-question letter -> ground-truth types it should fire on
    "B": ("fire",),
    "C": ("flood",),
    "D": ("gas",),
    "E": ("collapse", "debris"),
}
HAZARD_MAX_DIST = 20.0
SCAN_THRESHOLD = 0.12       # deployed scan threshold on P(yes) (inspect.py)


# ── metrics ─────────────────────────────────────────────────────────────────
def auc(y, s):
    """ROC AUC via the rank-sum (Mann-Whitney) statistic; ties get average ranks."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y, s):
    y = np.asarray(y).astype(bool)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-np.asarray(s, dtype=float), kind="mergesort")
    yy = y[order]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / yy.sum())


def ece(p, y, bins=10):
    """Expected calibration error with equal-width bins."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reliability(p, y, bins=10):
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return rows


def pr_at(p, y, thr):
    p, y = np.asarray(p), np.asarray(y).astype(bool)
    pred = p >= thr
    tp = (pred & y).sum()
    prec = tp / pred.sum() if pred.sum() else float("nan")
    rec = tp / y.sum() if y.sum() else float("nan")
    return float(prec), float(rec)


def cluster_bootstrap(metric, y, s, groups, n=1000, seed=0):
    """95% CI of metric(y, s) resampling whole cities with replacement."""
    rng = np.random.default_rng(seed)
    y, s, groups = np.asarray(y), np.asarray(s), np.asarray(groups)
    cities = np.unique(groups)
    idx_by = {c: np.where(groups == c)[0] for c in cities}
    vals = []
    for _ in range(n):
        pick = rng.choice(cities, size=len(cities), replace=True)
        idx = np.concatenate([idx_by[c] for c in pick])
        v = metric(y[idx], s[idx])
        if not math.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_city_bootstrap(metric, y, s_a, s_b, groups, n=1000, seed=0):
    """95% CI of metric(b) - metric(a) on the same resampled cities."""
    rng = np.random.default_rng(seed)
    y, s_a, s_b, groups = map(np.asarray, (y, s_a, s_b, groups))
    cities = np.unique(groups)
    idx_by = {c: np.where(groups == c)[0] for c in cities}
    d = []
    for _ in range(n):
        idx = np.concatenate([idx_by[c] for c in rng.choice(cities, size=len(cities), replace=True)])
        a, b = metric(y[idx], s_a[idx]), metric(y[idx], s_b[idx])
        if not (math.isnan(a) or math.isnan(b)):
            d.append(b - a)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def logit(p, eps=1e-4):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


# ── data ────────────────────────────────────────────────────────────────────
def hazard_targets(fwd_hazards_json, max_dist=HAZARD_MAX_DIST):
    """Ground-truth hazard JSON for one frame -> {letter: 0/1} for the hazard-question classes."""
    present = {h["type"] for h in json.loads(fwd_hazards_json or "[]") if h.get("dist", 99) <= max_dist}
    return {L: int(any(t in present for t in types)) for L, types in HAZARD_CLASSES.items()}


def load(root=ROOT, camera="down"):
    """All runs that have features for `camera` -> dict of stacked arrays."""
    out = {"seed": [], "run": [], "frame": [], "y": [], "haz": [], "p_yes": [], "probs": [],
           **{L: [] for L in LAYERS}}
    for lab in sorted(glob.glob(os.path.join(root, "dataset", "*", "labels.csv"))):
        d = os.path.dirname(lab)
        fz = os.path.join(d, f"features_{camera}.npz")
        if not os.path.exists(fz):
            continue
        rows = {r["frame"]: r for r in csv.DictReader(open(lab))}
        z = np.load(fz, allow_pickle=False)
        for i, name in enumerate(z["names"]):
            r = rows.get(str(name))
            if r is None:
                continue
            out["seed"].append(int(r["seed"]))
            out["run"].append(os.path.basename(d))
            out["frame"].append(str(name))
            out["y"].append(int(r["down_person"]))
            out["haz"].append(hazard_targets(r["fwd_hazards"]))
            out["p_yes"].append(float(z["p_yes"][i]) if "p_yes" in z.files else float("nan"))
            out["probs"].append(z["probs"][i] if "probs" in z.files else None)
            for L in LAYERS:
                out[L].append(z[L][i].astype(np.float32))
    for k in ("seed", "y", "p_yes"):
        out[k] = np.array(out[k])
    for L in LAYERS:
        out[L] = np.stack(out[L]) if out[L] else np.zeros((0, 1), np.float32)
    if out["probs"] and out["probs"][0] is not None:
        out["probs"] = np.stack(out["probs"])
    return out


# ── models ──────────────────────────────────────────────────────────────────
def fit_probe(X, y, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
    m.fit(X, y)
    return m


def loco_select_C(X, y, groups, Cs=(1e-3, 1e-2, 1e-1, 1.0)):
    """Leave-one-city-out AUC on dev cities for each C; returns (best C, {C: mean AUC})."""
    scores = {}
    for C in Cs:
        aucs = []
        for g in np.unique(groups):
            tr, te = groups != g, groups == g
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                continue
            aucs.append(auc(y[te], fit_probe(X[tr], y[tr], C).predict_proba(X[te])[:, 1]))
        scores[C] = float(np.mean(aucs)) if aucs else float("nan")
    best = max(scores, key=lambda c: (scores[c] if not math.isnan(scores[c]) else -1))
    return best, scores


def platt(p_dev, y_dev):
    """Logistic recalibration of the zero-shot P(yes) (a, b on logit p), fitted on dev cities."""
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1e4, max_iter=1000)
    lr.fit(logit(p_dev).reshape(-1, 1), y_dev)
    return lambda p: lr.predict_proba(logit(p).reshape(-1, 1))[:, 1]


# ── reports ─────────────────────────────────────────────────────────────────
def row(name, y, s, groups, thr=None):
    lo, hi = cluster_bootstrap(auc, y, s, groups)
    r = {"method": name, "auc": auc(y, s), "auc_lo": lo, "auc_hi": hi,
         "ap": average_precision(y, s), "ece": ece(s, y)}
    if thr is not None:
        r["prec_at_thr"], r["rec_at_thr"] = pr_at(s, y, thr)
    return r


def plot_reliability(curves, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=150)
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="perfect")
    for name, (p, y) in curves.items():
        pts = reliability(p, y)
        ax.plot([a for a, _, _ in pts], [b for _, b, _ in pts], marker="o", ms=3, lw=1.5,
                label=f"{name} (ECE {ece(p, y):.3f})")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def person_task(report):
    D = load(camera="down")
    if len(D["y"]) == 0:
        print("no down-camera features yet"); return
    dev = np.isin(D["seed"], list(DEV_SEEDS))
    test = np.isin(D["seed"], list(TEST_SEEDS))
    y, g = D["y"], D["seed"]
    report.append(f"## Person present (down camera)\n\nframes: dev {dev.sum()} ({y[dev].sum()} positive, "
                  f"{len(np.unique(g[dev]))} cities), test {test.sum()} ({y[test].sum()} positive, "
                  f"{len(np.unique(g[test]))} cities)\n")
    rows = [row("zero-shot P(yes)", y[test], D["p_yes"][test], g[test], SCAN_THRESHOLD)]
    cal = platt(D["p_yes"][dev], y[dev])
    p_cal = cal(D["p_yes"][test])
    rows.append(row("P(yes) + Platt (dev)", y[test], p_cal, g[test]))
    curves = {"zero-shot": (D["p_yes"][test], y[test]), "Platt": (p_cal, y[test])}
    sel_lines, best = [], None
    for L in LAYERS:
        C, cv = loco_select_C(D[L][dev], y[dev], g[dev])
        m = fit_probe(D[L][dev], y[dev], C)
        s = m.predict_proba(D[L][test])[:, 1]
        r = row(f"linear probe {L} (C={C:g})", y[test], s, g[test])
        r["dev_loco_auc"] = cv[C]
        rows.append(r)
        sel_lines.append(f"- {L}: leave-one-city-out dev AUC by C = " +
                         ", ".join(f"{c:g}: {v:.3f}" for c, v in cv.items()))
        if best is None or cv[C] > best[0]:
            best = (cv[C], L, s, m)
    # probe probabilities are trained with balanced classes -> recalibrate on dev for the diagram
    _, Lb, s_best, m_best = best
    s_dev = m_best.predict_proba(D[Lb][dev])[:, 1]
    cal_probe = platt(s_dev, y[dev])
    curves[f"probe {Lb} + Platt"] = (cal_probe(s_best), y[test])
    lo, hi = paired_city_bootstrap(auc, y[test], D["p_yes"][test], s_best, g[test])
    plot_reliability(curves, os.path.join(OUT, "phase3_person_reliability.png"),
                     "Person present, test cities")
    report.append(table(rows))
    report.append("\nModel selection (dev cities only):\n" + "\n".join(sel_lines))
    report.append(f"\n**Best probe ({Lb}, chosen on dev) minus zero-shot, test AUC:** "
                  f"{auc(y[test], s_best) - auc(y[test], D['p_yes'][test]):+.3f} "
                  f"[{lo:+.3f}, {hi:+.3f}] (paired city bootstrap)\n")
    report.append(f"Decision gate: adopt the probe in flight only if this interval is above zero "
                  f"and wider than noise → **{'ADOPT' if lo > 0 else 'KEEP ZERO-SHOT'}**\n")
    save_probe(m_best, cal_probe, Lb, "person")
    return rows


def hazard_task(report):
    D = load(camera="fwd")
    if len(D["seed"]) == 0:
        print("no forward-camera features yet"); return
    dev = np.isin(D["seed"], list(DEV_SEEDS))
    test = np.isin(D["seed"], list(TEST_SEEDS))
    g = D["seed"]
    letters = list(HAZARD_CLASSES)
    zl = ["A", "B", "C", "D", "E"]
    report.append(f"## Hazards in view (forward camera, ≤ {HAZARD_MAX_DIST:.0f} m)\n\n"
                  f"frames: dev {dev.sum()}, test {test.sum()}\n")
    rows = []
    for L in letters:
        y = np.array([h[L] for h in D["haz"]])
        name = "+".join(HAZARD_CLASSES[L])
        if y[test].sum() < 5 or y[dev].sum() < 5:
            report.append(f"- {name}: too few positives (dev {y[dev].sum()}, test {y[test].sum()})")
            continue
        zs = D["probs"][:, zl.index(L)]
        r0 = row(f"{name}: zero-shot letter prob", y[test], zs[test], g[test]); r0["positives"] = int(y[test].sum())
        layer = "layer18"
        C, cv = loco_select_C(D[layer][dev], y[dev], g[dev])
        s = fit_probe(D[layer][dev], y[dev], C).predict_proba(D[layer][test])[:, 1]
        r1 = row(f"{name}: probe {layer} (C={C:g})", y[test], s, g[test]); r1["dev_loco_auc"] = cv[C]
        lo, hi = paired_city_bootstrap(auc, y[test], zs[test], s, g[test])
        r1["delta_auc_ci"] = f"[{lo:+.3f}, {hi:+.3f}]"
        rows += [r0, r1]
    report.append(table(rows))
    return rows


def save_probe(model, cal, layer, name):
    """Weights for in-flight use: standardise -> w·x + b -> Platt (a, b)."""
    sc, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    path = os.path.join(OUT, f"phase3_probe_{name}.npz")
    np.savez(path, layer=layer, mean=sc.mean_, scale=sc.scale_, w=lr.coef_[0], b=lr.intercept_)
    return path


def table(rows):
    cols = ["method", "auc", "auc_lo", "auc_hi", "ap", "ece", "prec_at_thr", "rec_at_thr",
            "dev_loco_auc", "positives", "delta_auc_ci"]
    cols = [c for c in cols if any(c in r for r in rows)]
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["person", "hazard", "all"], default="all")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    report = ["# Phase 3 — learned decisions on frozen VLM features\n",
              "Train/select on dev cities (1-5, 16-20); numbers below are on test cities (6-15) only. "
              "AUC CIs: cluster bootstrap over cities.\n"]
    if a.task in ("person", "all"):
        person_task(report)
    if a.task in ("hazard", "all"):
        hazard_task(report)
    path = os.path.join(OUT, "phase3_probes.md")
    open(path, "w").write("\n".join(report) + "\n")
    print("\n".join(report))
    print("->", path)


if __name__ == "__main__":
    main()
