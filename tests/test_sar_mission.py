"""Street-coverage planner, replanning, street membership and scoring."""
import os
import pytest
from sar_mission import SARMission, ekey

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORLD = os.path.join(ROOT, "worlds", "sar_city_1.json")


@pytest.fixture
def mission():
    return SARMission(WORLD, {})


def fly(m, blocked):
    steps = 0
    while not m.complete and steps < 300:
        n = m.target_node()
        if n is None:
            break
        if ekey(m.current, n) in blocked:
            m.mark_blocked("test", (0, 0, 0))
        m.arrived()
        steps += 1
    return steps


def test_covers_every_open_street_and_returns_home(mission):
    gt = {ekey(*e) for e in mission.ground_truth["blocked_edges"]}
    fly(mission, gt)
    done, total = mission.coverage()
    assert done == total and mission.current == mission.start and mission.complete
    assert mission.blocked == gt


def test_never_plans_through_a_blocked_street(mission):
    mission.blocked.add(ekey("0_0", "1_0"))
    for _ in range(40):
        n = mission.target_node()
        if n is None:
            break
        assert ekey(mission.current, n) not in mission.blocked
        mission.arrived()


def test_on_street(mission):
    assert mission.on_street(-28.5, -2, 0.8)
    assert not mission.on_street(-19, -19, 0.8)      # inside a building block
    assert not mission.on_street(-33.5, 0, 0.0)      # outside the arena


def test_score_matches_flags(mission):
    s = mission.ground_truth["survivors"][0]
    mission.add_flag("survivor", (s["x"] + 1, s["y"], 4), s["expected_responses"][0], condition=s["condition"])
    mission.add_flag("survivor", (100, 100, 4), "call_medic", condition="injured")
    sc = mission.score()
    assert sc["survivors_found"] == 1 and sc["correct_actions"] == 1 and sc["false_positive_flags"] == 1
