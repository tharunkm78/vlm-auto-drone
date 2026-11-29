"""Camera geometry: pixel -> ground for the down and forward cameras."""
import math
import pytest
from autopilot.geometry import down_pixel_to_ground, fwd_pixel_to_ground, focal_px

W, H = 320, 240


def test_down_centre_pixel_is_directly_below():
    gx, gy = down_pixel_to_ground(W / 2, H / 2, W, H, 3.0, -2.0, 5.0, 0.7)
    assert gx == pytest.approx(3.0) and gy == pytest.approx(-2.0)


@pytest.mark.parametrize("yaw", [0.0, math.pi / 2, math.pi, -2.3])
def test_down_image_top_is_ahead_and_left_is_left(yaw):
    # a pixel above the centre must lie ahead of the drone along its heading
    gx, gy = down_pixel_to_ground(W / 2, 0, W, H, 0, 0, 5.0, yaw)
    assert gx * math.cos(yaw) + gy * math.sin(yaw) > 0
    # a pixel left of centre must lie to the drone's left
    gx, gy = down_pixel_to_ground(0, H / 2, W, H, 0, 0, 5.0, yaw)
    assert -gx * math.sin(yaw) + gy * math.cos(yaw) > 0


def test_down_scale_matches_field_of_view():
    # left image edge at height h is h*tan(fov/2) to the side
    h = 5.0 - 0.12
    gx, gy = down_pixel_to_ground(0, H / 2, W, H, 0, 0, 5.0, 0.0)
    assert gy == pytest.approx(h * math.tan(0.6), rel=1e-6)


def test_down_matches_real_flight_case():
    # logged case: drone (2.1,-29.6,5.0) yaw 0, person at pixel (35,130); true person (1.33,-27.29)
    gx, gy = down_pixel_to_ground(35, 130, W, H, 2.1, -29.6, 5.0, 0.0)
    assert math.hypot(gx - 1.33, gy + 27.29) < 0.8


def test_forward_horizon_and_above_return_none():
    assert fwd_pixel_to_ground(200, 0, 400, 240, 0, 0, 5.0, 0.0, tilt=0.0) is None


def test_forward_ground_distance_matches_tilt():
    # centre pixel with the camera tilted by t hits the ground at alt / tan(t)
    for tilt in (0.2, 0.5, 0.9):
        g = fwd_pixel_to_ground(200, 120, 400, 240, 0, 0, 5.0, 0.0, tilt)
        assert g[2] == pytest.approx(5.0 / math.tan(tilt), rel=1e-6)
        assert g[1] == pytest.approx(0.0, abs=1e-9)


def test_forward_rotates_with_yaw():
    g = fwd_pixel_to_ground(200, 120, 400, 240, 1.0, 1.0, 5.0, math.pi / 2, 0.5)
    assert g[0] == pytest.approx(1.0, abs=1e-9) and g[1] > 1.0


def test_focal_length():
    assert focal_px(400) == pytest.approx(200 / math.tan(0.6))


def test_location_agreement_needs_two_close_sightings():
    from autopilot.geometry import location_agreement
    c = {}
    p, c = location_agreement(c, "gas", (10.0, 0.0), 1.0)
    assert p is None and len(c["gas"]) == 1
    p, c = location_agreement(c, "gas", (25.0, 0.0), 2.0)          # far away: second candidate
    assert p is None and len(c["gas"]) == 2
    p, c = location_agreement(c, "gas", (12.0, 1.0), 3.0)          # agrees with the first
    assert p == (11.0, 0.5) and len(c["gas"]) == 1
    p, c = location_agreement(c, "fire", (25.0, 0.0), 4.0)         # other type never agrees with gas
    assert p is None


def test_location_agreement_forgets_old_sightings():
    from autopilot.geometry import location_agreement
    p, c = location_agreement({}, "gas", (0.0, 0.0), 0.0)
    p, c = location_agreement(c, "gas", (1.0, 0.0), 30.0, window=20.0)
    assert p is None and len(c["gas"]) == 1


def test_parse_kv_roundtrip():
    from autopilot.common import parse_kv, kv_text
    d = parse_kv("second_look=false, fog=25,mode=x")
    assert d == {"second_look": False, "fog": 25.0, "mode": "x"}
    assert parse_kv(kv_text(d)) == d and parse_kv("") == {}
