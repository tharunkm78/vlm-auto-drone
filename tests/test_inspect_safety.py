"""Inspection moves must not fly blind into walls (MARK30 fix).

A crude kinematic drone (velocity follows the pitch/roll command, yaw follows the yaw
command) runs the inspection move controller next to a wall. The forward depth reading is
the distance to the wall along the current heading, like the real forward depth camera.
"""
import math

from autopilot.common import wrap_angle
from autopilot.flight import FlightMixin
from autopilot.inspect import InspectMixin


class FakeDrone(InspectMixin, FlightMixin):
    def __init__(self, safe, wall_x=None):
        self.sar_cfg = {"inspect_safe_moves": safe}
        self.ctrl_cfg = {}
        self.metrics = None
        self.x, self.y, self.yaw = 0.0, 0.0, 0.0
        self._vel = (0.0, 0.0)
        self.wall_x = wall_x
        self.target_yaw = 0.0
        self.events = []

    def event(self, name, state, detail="", t=0.0):
        self.events.append(name)

    def state(self):
        return {"x": self.x, "y": self.y, "yaw": self.yaw, "altitude": 2.6}

    def front(self):
        if self.wall_x is None:
            return 99.0
        c = math.cos(self.yaw)
        dx = self.wall_x - self.x
        if abs(c) < 1e-6 or dx / c <= 0:
            return 99.0
        return dx / c

    def step(self, pitch, roll, yaw_rate, dt=0.032):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        v_fwd, v_left = -2.0 * pitch, 2.0 * roll
        tx, ty = v_fwd * c - v_left * s, v_fwd * s + v_left * c
        a = min(1.0, dt / 0.4)
        self._vel = (self._vel[0] + a * (tx - self._vel[0]), self._vel[1] + a * (ty - self._vel[1]))
        self.x += self._vel[0] * dt
        self.y += self._vel[1] * dt
        self.yaw = wrap_angle(self.yaw + yaw_rate * dt)


def fly_side_move(drone, seconds=20.0):
    """Drone hovers over the person at (0, 0) facing +x; side view point is 3 m behind it."""
    drone.task = {"stage": "side_move", "person_xy": (0.0, 0.0), "side_xy": (-3.0, 0.0)}
    drone.hold_xy = (-3.0, 0.0)
    xs, t = [], 0.0
    while t < seconds:
        st = drone.state()
        drone._depth_dec = {"front": drone.front()}
        if drone.sar_cfg["inspect_safe_moves"]:
            p, r = drone.safe_inspect_move(st, t, "side_move")
        else:
            p, r = drone.goto_position(st)
        yaw_rate, _ = drone.yaw_toward(st)
        drone.step(p, r, yaw_rate)
        xs.append(drone.x)
        t += 0.032
    return xs


def test_old_side_move_flies_backwards_into_wall():
    d = FakeDrone(safe=False, wall_x=-2.0)
    xs = fly_side_move(d)
    assert min(xs) < -2.0, "baseline should reproduce the blind backwards crash"


def test_safe_side_move_stops_short_of_wall_and_faces_person():
    d = FakeDrone(safe=True, wall_x=-2.0)
    xs = fly_side_move(d)
    assert min(xs) > -2.0 + 0.4, f"came within {min(xs) + 2.0:.2f} m of the wall"
    assert "inspect_stop" in d.events
    # ends up looking back at the person (who is at +x from the drone)
    assert abs(wrap_angle(d.yaw - 0.0)) < 0.15
    assert d.inspect_yaw_ready(d.state())


def test_safe_side_move_reaches_view_point_in_open_space():
    d = FakeDrone(safe=True, wall_x=None)
    fly_side_move(d)
    assert math.hypot(d.x + 3.0, d.y) < 0.6
    assert abs(wrap_angle(d.yaw - 0.0)) < 0.15, "must face the person before the side look"
    assert "inspect_stop" not in d.events


def test_safe_move_turns_before_translating():
    d = FakeDrone(safe=True, wall_x=None)
    d.task = {"stage": "side_move", "person_xy": (0.0, 0.0), "side_xy": (-3.0, 0.0)}
    d.hold_xy = (-3.0, 0.0)
    d._depth_dec = {"front": 99.0}
    p, r = d.safe_inspect_move(d.state(), 0.0, "side_move")
    assert abs(p) < 1e-6 and abs(r) < 1e-6, "must rotate in place first, not reverse blind"


def test_backs_away_on_depth_even_when_at_target():
    """GPS-drift case (city 13): the drone thinks it is on target, depth says a wall is 1 m ahead."""
    d = FakeDrone(safe=True, wall_x=1.0)
    d.task = {"stage": "descend"}
    d.hold_xy = (0.0, 0.0)
    d._depth_dec = {"front": d.front()}
    p, r = d.safe_inspect_move(d.state(), 0.0, "descend")
    assert p > 0.2, "must pitch backwards away from the obstacle"
    assert d.events == ["inspect_stop"]


def test_drifting_hold_does_not_slide_into_wall():
    """Position estimate drifts so the hold point creeps toward a wall at 1.2 m/s for 4 s."""
    d = FakeDrone(safe=True, wall_x=2.0)
    d.task = {"stage": "descend"}
    d.hold_xy = (0.0, 0.0)
    xs, t = [], 0.0
    while t < 8.0:
        if t < 4.0:
            d.hold_xy = (d.hold_xy[0] + 1.2 * 0.032, 0.0)   # drifting fix drags the hold point
        st = d.state()
        d._depth_dec = {"front": d.front()}
        p, r = d.safe_inspect_move(st, t, "descend")
        yaw_rate, _ = d.yaw_toward(st)
        d.step(p, r, yaw_rate)
        xs.append(d.x)
        t += 0.032
    assert max(xs) < 2.0 - 0.5, f"came within {2.0 - max(xs):.2f} m of the wall"


def test_climb_restores_street_heading_before_navigation_resumes():
    """MARK31: navigation must not resume while the drone still faces the inspection heading."""
    d = FakeDrone(safe=True, wall_x=None)
    d.cruise_altitude = 5.0
    d.sar_cfg["camera_tilt"] = 0.22
    d.task = {"stage": "side_move", "person_xy": (0.0, 0.0), "side_xy": (-3.0, 0.0)}
    d.hold_xy = (-3.0, 0.0)
    d.target_yaw = 0.0                                     # street heading before the inspection
    d._depth_dec = {"front": 99.0}
    d.safe_inspect_move(d.state(), 0.0, "side_move")      # first move records nav_yaw
    assert d.task["nav_yaw"] == 0.0
    d.yaw = 3.0                                            # inspection left it facing the other way
    d.task["stage"] = "climb"
    st = dict(d.state(), altitude=5.0)
    out = d.run_inspect(st, 1.0)
    assert out is not None, "must keep the task until the street heading is restored"
    assert d.target_yaw == 0.0
    d.yaw = 0.1
    st = dict(d.state(), altitude=5.0)
    assert d.run_inspect(st, 2.0) is None


def test_side_view_point_follows_street_heading():
    d = FakeDrone(safe=True, wall_x=None)
    d.task = {"stage": "look", "nav_yaw": 0.0}
    d.hold_xy = (10.0, 5.0)
    d.yaw = 1.2                     # turned toward the person during the descent
    d.start_side_view(d.task, d.state(), 0.0)
    sx, sy = d.task["side_xy"]
    assert abs(sx - 7.0) < 1e-6 and abs(sy - 5.0) < 1e-6
