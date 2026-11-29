import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import probes  # noqa: E402


def test_auc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.random(300) + 0.4 * y, 2)          # rounding creates ties
    assert abs(probes.auc(y, s) - roc_auc_score(y, s)) < 1e-9


def test_average_precision_matches_sklearn():
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    s = rng.random(200) + 0.3 * y
    assert abs(probes.average_precision(y, s) - average_precision_score(y, s)) < 1e-9


def test_ece_perfect_and_overconfident():
    rng = np.random.default_rng(2)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    assert probes.ece(p, y) < 0.02
    assert probes.ece(np.full(1000, 0.9), np.r_[np.ones(500), np.zeros(500)]) > 0.35


def test_cluster_bootstrap_brackets_point_estimate():
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(8), 100)
    y = rng.integers(0, 2, 800)
    s = rng.random(800) + 0.5 * y
    lo, hi = probes.cluster_bootstrap(probes.auc, y, s, g, n=300)
    assert lo < probes.auc(y, s) < hi


def test_hazard_targets_distance_and_mapping():
    j = json.dumps([{"type": "debris", "dist": 12.0}, {"type": "fire", "dist": 23.0}, {"type": "gas", "dist": 5.0}])
    t = probes.hazard_targets(j)
    assert t == {"B": 0, "C": 0, "D": 1, "E": 1}          # fire too far, debris counts as E
    assert probes.hazard_targets("[]") == {"B": 0, "C": 0, "D": 0, "E": 0}


def test_probe_recovers_linear_signal():
    rng = np.random.default_rng(4)
    g = np.repeat(np.arange(5), 120)
    X = rng.normal(size=(600, 20))
    y = (X[:, 0] + 0.3 * rng.normal(size=600) > 0.8).astype(int)
    C, cv = probes.loco_select_C(X, y, g, Cs=(0.01, 1.0))
    assert cv[C] > 0.9
