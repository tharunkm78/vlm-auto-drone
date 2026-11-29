"""Depth-sensor decisions: beam -> under/over, slab -> side, wall -> stop."""
import numpy as np
from depth_obstacle import analyze, decide


def run(img, alt=5.0):
    return decide(analyze(img.astype(np.float32), 20.0), alt, 2.2, 7.7)


def test_open_street():
    assert run(np.full((32, 64), 15.0))["blocked"] is False


def test_beam_goes_under():
    d = np.full((32, 64), 15.0); d[11:17, :] = 3.0
    assert run(d)["maneuver"] == "descend"


def test_beam_goes_over_when_too_low():
    d = np.full((32, 64), 15.0); d[11:17, :] = 3.0
    assert run(d, alt=3.0)["maneuver"] == "climb"


def test_wall_stops():
    assert run(np.full((32, 64), 2.8))["maneuver"] == "stop"


def test_slab_on_right_goes_left_and_vice_versa():
    d = np.full((32, 64), 15.0); d[:, 30:] = 2.8
    assert run(d)["maneuver"] == "left"
    d = np.full((32, 64), 15.0); d[:, :34] = 2.8
    assert run(d)["maneuver"] == "right"
