import json
import os

from sar_mission import SARMission


def mission(tmp_path):
    # 2x2 grid: 0_0 (start) - 1_0, 0_0 - 0_1, 1_0 - 1_1, 0_1 - 1_1
    nodes = {"0_0": [0, 0], "1_0": [10, 0], "0_1": [0, 10], "1_1": [10, 10]}
    edges = [["0_0", "1_0"], ["0_0", "0_1"], ["1_0", "1_1"], ["0_1", "1_1"]]
    m = {"map": {"nodes": nodes, "edges": edges, "start": "0_0", "street_width": 7.0,
                 "cruise_altitude": 5.0, "max_altitude": 8.0}, "ground_truth": {}}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(m))
    return SARMission(str(p), {})


def test_soft_blocks_reopened_before_giving_up(tmp_path):
    s = mission(tmp_path)
    # drive to 1_1 and visit everything except 0_1-1_1, then falsely block the streets around 1_1
    s.path = ["1_1"]; s.current = "1_0"; s.visited |= {tuple(sorted(e)) for e in (("0_0", "1_0"), ("1_0", "1_1"), ("0_0", "0_1"))}
    s.arrived()
    if s.path and s.path[0] == "0_1":
        s.mark_blocked("no progress after 3 attempts", (5, 10), soft=True)     # false block
    s.path = ["1_0"]
    s.mark_blocked("depth: obstacle in both lanes", (10, 5))                  # real block
    s._plan()
    assert not s.complete, "drone must retry the stall-only block instead of landing in place"


def test_hard_blocks_still_end_mission(tmp_path):
    s = mission(tmp_path)
    s.current = "1_1"
    s.visited |= {tuple(sorted(e)) for e in (("0_0", "1_0"), ("1_0", "1_1"), ("0_0", "0_1"), ("0_1", "1_1"))}
    s.path = ["1_0"]; s.mark_blocked("depth", (10, 5))
    s.path = ["0_1"]; s.mark_blocked("depth", (5, 10))
    s.returning = True
    s._plan()
    assert s.complete
