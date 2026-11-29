from depth_obstacle import ManeuverFilter


def raw(m, front=5.0):
    return {"maneuver": m, "front": front, "blocked": m != "none"}


def test_single_frame_flicker_is_ignored():
    f = ManeuverFilter(confirm=3, hold_s=0.8)
    seq = ["none", "left", "none", "right", "none", "descend", "none"]
    out = [f.update(raw(m), i * 0.064)["maneuver"] for i, m in enumerate(seq)]
    assert set(out) == {"none"}


def test_persistent_change_is_adopted_after_confirm():
    f = ManeuverFilter(confirm=3, hold_s=0.0)
    out = [f.update(raw("left"), i * 0.064)["maneuver"] for i in range(4)]
    assert out[:2] == ["none", "none"] and out[2] == "left"


def test_hold_time_prevents_fast_switch_back():
    f = ManeuverFilter(confirm=1, hold_s=0.8)
    assert f.update(raw("left"), 1.0)["maneuver"] == "left"
    assert f.update(raw("right"), 1.2)["maneuver"] == "left"
    assert f.update(raw("right"), 1.9)["maneuver"] == "right"


def test_urgent_obstacle_bypasses_hysteresis():
    f = ManeuverFilter(confirm=3, hold_s=0.8, urgent_m=1.5)
    out = f.update(raw("descend", front=1.0), 0.0)
    assert out["maneuver"] == "descend" and out["blocked"] and out["raw_maneuver"] == "descend"


def test_vertical_commitment_survives_feasibility_flip():
    # city 6 crash: descend became "infeasible" a few cm into the descent and decide() said climb
    f = ManeuverFilter()
    assert f.update(raw("descend", front=1.2), 0.0)["maneuver"] == "descend"
    for i in range(1, 40):
        assert f.update(raw("climb" if i % 2 else "stop", front=1.0), i * 0.064)["maneuver"] == "descend"


def test_vertical_commitment_ends_when_clear():
    f = ManeuverFilter(confirm=3, hold_s=0.8)
    f.update(raw("climb", front=1.0), 0.0)
    out = [f.update(raw("none", front=8.0), 1.0 + i * 0.064)["maneuver"] for i in range(4)]
    assert out[-1] == "none"


def test_commitment_released_at_ceiling_without_reversing():
    # city 7: committed climb reached the ceiling with the obstacle still ahead -> froze
    f = ManeuverFilter()
    assert f.update(raw("climb", front=1.0), 0.0, altitude=5.0, min_alt=2.2, max_alt=7.7)["maneuver"] == "climb"
    out = f.update(raw("climb", front=2.0), 3.0, altitude=7.6, min_alt=2.2, max_alt=7.7)
    assert out["maneuver"] == "stop"
    # decide() may now propose the opposite direction: never take it in the same encounter
    for i in range(10):
        assert f.update(raw("descend", front=2.0), 3.1 + i * 0.064, altitude=7.6, min_alt=2.2,
                        max_alt=7.7)["maneuver"] == "stop"


def test_commitment_released_at_floor_allows_side_step():
    f = ManeuverFilter(confirm=1, hold_s=0.0)
    f.update(raw("descend", front=2.0), 0.0, altitude=4.0, min_alt=2.2, max_alt=7.7)
    out = f.update(raw("left", front=2.0), 2.0, altitude=2.3, min_alt=2.2, max_alt=7.7)
    assert out["maneuver"] == "left"


def test_reset_clears_committed_manoeuvre():
    from depth_obstacle import ManeuverFilter
    f = ManeuverFilter()
    raw = {"maneuver": "left", "front": 2.5}
    for i in range(5):
        out = f.update(raw, 0.1 * i)
    assert out["blocked"]
    f.reset()
    out = f.update({"maneuver": "none", "front": 11.0}, 1.0)
    assert not out["blocked"] and out["maneuver"] == "none"
