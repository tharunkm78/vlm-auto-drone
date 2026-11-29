import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import vlm_rrt as V  # noqa: E402


def test_streets_mask_corridors_and_blocks():
    i, j = V.to_px(-28.5, 0.0)            # on a street line
    assert V.STREETS[i, j]
    i, j = V.to_px(-19.0, -19.0)          # centre of a building block
    assert not V.STREETS[i, j]


def test_beam_crossing_geometry():
    # street along x at y = 9.5, beam across it at x = 0
    assert V.crosses_beam((-5, 9.5), (5, 9.5), 0.0, 9.5, True)
    assert not V.crosses_beam((-5, 9.5), (-1, 9.5), 0.0, 9.5, True)
    assert not V.crosses_beam((-5, 20.0), (5, 20.0), 0.0, 9.5, True)


def test_rrt_finds_path_on_open_streets_and_respects_walls():
    occ = V.inflate(~V.STREETS, V.DRONE_R)
    cost = np.zeros_like(occ, float)
    path, _ = V.rrt(occ, cost, (-28.5, -28.5), (28.5, 28.5), np.random.default_rng(0))
    assert path is not None
    assert all(V.free_seg(occ, a, b) for a, b in zip(path, path[1:]))
