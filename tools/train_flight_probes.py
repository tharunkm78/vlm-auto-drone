"""
Phase 3 -> flight: train the probes the drone will use and pick their operating thresholds.

Everything here uses dev cities only (seeds 1-5, 16-20). Platt calibration and thresholds are
fitted on *out-of-fold* (leave-one-city-out) probe scores, so they reflect performance on an
unseen city rather than on frames the probe was trained on. Test cities are not loaded.

Writes config/probes/flight_probes.npz:
  person   layer -1 of the person question  -> calibrated P(person)
           scan_threshold    (OOF recall >= 0.98)       starts an inspection
           confirm_threshold (OOF precision >= 0.95)    confirms at the low look
  hazards  layer 18 of the hazard question, one probe per class (fire, flood, gas, collapse)
           threshold per class (OOF precision >= 0.80; flight also requires 2 frames in a row)

    python tools/train_flight_probes.py
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import probes as P  # noqa: E402

OUT = os.path.join(P.ROOT, "config", "probes", "flight_probes.npz")
HAZ = {"fire": ("B", ("fire",)), "flood": ("C", ("flood",)), "gas": ("D", ("gas",)),
       "collapse": ("E", ("collapse",))}


def oof_scores(X, y, g, C):
    s = np.zeros(len(y))
    for c in np.unique(g):
        tr, te = g != c, g == c
        s[te] = P.fit_probe(X[tr], y[tr], C).predict_proba(X[te])[:, 1]
    return s


def platt_params(s, y):
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1e4, max_iter=1000).fit(P.logit(s).reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def apply_platt(s, a, b):
    return 1 / (1 + np.exp(-(a * P.logit(s) + b)))


def thr_for_recall(p, y, target):
    pos = np.sort(p[y == 1])
    k = int(np.floor((1 - target) * len(pos)))
    return float(pos[k]) if len(pos) else 0.5


def thr_for_precision(p, y, target):
    best = None
    for t in np.unique(np.round(p, 4)):
        pred = p >= t
        if pred.sum() < 5:
            continue
        prec = (pred & (y == 1)).sum() / pred.sum()
        if prec >= target:
            best = float(t) if best is None else min(best, float(t))
    return best if best is not None else 0.9


def pack(model, a, b, prefix):
    sc, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    return {f"{prefix}_mean": sc.mean_.astype("float32"), f"{prefix}_scale": sc.scale_.astype("float32"),
            f"{prefix}_w": lr.coef_[0].astype("float32"), f"{prefix}_b": np.float32(lr.intercept_[0]),
            f"{prefix}_platt": np.array([a, b], dtype="float32")}


def main():
    out, meta = {}, {"person": {}, "hazards": {}}
    D = P.load(camera="down")
    dev = np.isin(D["seed"], list(P.DEV_SEEDS))
    X, y, g = D["layer-1"][dev], D["y"][dev], D["seed"][dev]
    C, cv = P.loco_select_C(X, y, g)
    s = oof_scores(X, y, g, C)
    a, b = platt_params(s, y)
    pc = apply_platt(s, a, b)
    scan, conf = thr_for_recall(pc, y, 0.98), thr_for_precision(pc, y, 0.95)
    out.update(pack(P.fit_probe(X, y, C), a, b, "person"))
    meta["person"] = {"layer": -1, "C": C, "oof_auc": P.auc(y, s), "oof_ece_calibrated": P.ece(pc, y),
                      "scan_threshold": scan, "confirm_threshold": conf,
                      "oof_recall_at_scan": float(np.mean(pc[y == 1] >= scan)),
                      "oof_fpr_at_scan": float(np.mean(pc[y == 0] >= scan)),
                      "oof_precision_at_confirm": float(((pc >= conf) & (y == 1)).sum() / max((pc >= conf).sum(), 1)),
                      "oof_recall_at_confirm": float(np.mean(pc[y == 1] >= conf))}
    F = P.load(camera="fwd")
    devf = np.isin(F["seed"], list(P.DEV_SEEDS))
    import csv, glob, json as js
    # collapse only (debris is flagged by depth as its own type in flight)
    lab = {}
    for l in glob.glob(os.path.join(P.ROOT, "dataset", "*", "labels.csv")):
        run = os.path.basename(os.path.dirname(l))
        for r in csv.DictReader(open(l)):
            lab[(run, r["frame"])] = {h["type"] for h in js.loads(r["fwd_hazards"]) if h["dist"] <= P.HAZARD_MAX_DIST}
    present = [lab[(r, f)] for r, f in zip(F["run"], F["frame"])]
    Xf, gf = F["layer18"][devf], F["seed"][devf]
    for kind, (letter, types) in HAZ.items():
        yk = np.array([int(any(t in p for t in types)) for p in present])[devf]
        Ck, cvk = P.loco_select_C(Xf, yk, gf)
        sk = oof_scores(Xf, yk, gf, Ck)
        ak, bk = platt_params(sk, yk)
        pk = apply_platt(sk, ak, bk)
        tk = thr_for_precision(pk, yk, 0.80)
        out.update(pack(P.fit_probe(Xf, yk, Ck), ak, bk, f"haz_{kind}"))
        meta["hazards"][kind] = {"letter": letter, "layer": 18, "C": Ck, "oof_auc": P.auc(yk, sk),
                                 "threshold": tk, "positives": int(yk.sum()),
                                 "oof_recall_at_thr": float(np.mean(pk[yk == 1] >= tk)),
                                 "oof_precision_at_thr": float(((pk >= tk) & (yk == 1)).sum() / max((pk >= tk).sum(), 1))}
    out["meta"] = np.array(json.dumps(meta))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, **out)
    print(json.dumps(meta, indent=2))
    print("->", OUT)


if __name__ == "__main__":
    main()
