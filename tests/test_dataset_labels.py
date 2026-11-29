"""Auto-labelling: world->pixel must invert pixel->world, and occlusion must respect buildings."""
import math
import os
import pytest
from autopilot.dataset_logger import DatasetLogger
from autopilot.geometry import down_pixel_to_ground
from sar_mission import SARMission

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("u,v,yaw", [(10, 20, 0.0), (160, 120, 1.0), (300, 230, -2.5), (55, 200, math.pi)])
def test_projection_round_trip(u, v, yaw):
    gx, gy = down_pixel_to_ground(u, v, 320, 240, 4.0, -7.0, 5.0, yaw)
    uu, vv = DatasetLogger.world_to_down_pixel(gx, gy, 4.0, -7.0, 5.0, yaw)
    assert uu == pytest.approx(u, abs=1e-6) and vv == pytest.approx(v, abs=1e-6)


def test_line_of_sight_blocked_by_buildings():
    m = SARMission(os.path.join(ROOT, "worlds", "sar_city_1.json"), {})
    lg = DatasetLogger.__new__(DatasetLogger)
    lg.mission = m
    assert lg.visible(-28.5, -28.5, -28.5, -10.0)        # straight down the same street
    assert not lg.visible(-28.5, -28.5, -9.5, -9.5)      # diagonal through a city block
