"""
Depth-based obstacle analysis for the forward RangeFinder (fast stream).

Between tall buildings, edge detection sees walls everywhere; a depth image
tells us how far the nearest thing actually is, per region:

        top band     |  rows above the drone's flight line
        middle band  |  rows at flight height  <- what we would hit
        bottom band  |  rows below
           left | centre | right  (columns)
"""

import numpy as np


def read_range_image(rf):
    w, h = rf.getWidth(), rf.getHeight()
    arr = None
    try:
        buf = rf.getRangeImage(data_type="buffer")
        if buf is not None and len(buf) >= w * h * 4:
            arr = np.frombuffer(buf, dtype=np.float32, count=w * h)
    except (TypeError, ValueError):
        arr = None
    if arr is None:
        data = rf.getRangeImage()
        if not data:
            return np.full((h, w), rf.getMaxRange(), np.float32), rf.getMaxRange()
        arr = np.asarray(data, dtype=np.float32)
        if arr.size != w * h:
            arr = arr.flatten()[: w * h]
            if arr.size < w * h:
                return np.full((h, w), rf.getMaxRange(), np.float32), rf.getMaxRange()
    arr = arr.reshape((h, w)).copy()
    max_r = rf.getMaxRange()
    arr[~np.isfinite(arr)] = max_r
    arr[arr <= 0] = max_r
    return arr, max_r


def analyze(depth: np.ndarray, max_range: float) -> dict:
    h, w = depth.shape
    r_top, r_mid0, r_mid1, r_bot = int(h * 0.30), int(h * 0.38), int(h * 0.66), int(h * 0.72)
    c0, c1 = int(w * 0.36), int(w * 0.64)

    def lo(region, q=5):
        return float(np.percentile(region, q)) if region.size else max_range

    mid = depth[r_mid0:r_mid1]
    # per-row profile of the centre columns: where (vertically) is there open space?
    profile = np.percentile(depth[:, c0:c1], 10, axis=1)
    return {
        "profile": profile,
        "mid_rows": (r_mid0, r_mid1),
        "front": lo(mid[:, c0:c1]),
        "left": lo(mid[:, : int(w * 0.2)], 10),
        "right": lo(mid[:, int(w * 0.8):], 10),
        "front_left": lo(mid[:, int(w * 0.2):c0]),
        "front_right": lo(mid[:, c1:int(w * 0.8)]),
        "above": lo(depth[:r_top, c0:c1]),
        "below": lo(depth[r_bot:, c0:c1]),
        "max_range": max_range,
    }


def decide(d: dict, altitude: float, min_alt: float, max_alt: float,
           stop_dist: float = 3.2) -> dict:
    """
    Turn depth summary into an avoidance manoeuvre.
    Returns {"blocked": bool, "maneuver": none|descend|climb|left|right|stop, "front": m}
    """
    front = d["front"]
    if front >= stop_dist:
        return {"blocked": False, "maneuver": "none", "front": front}
    # horizontal obstacle (beam / wire): open rows exist above or below the blocked band
    prof = d.get("profile")
    if prof is not None:
        r0, r1 = d["mid_rows"]
        free = (prof > front + 2.0) | (prof >= d["max_range"] * 0.95)
        free_above = int(free[:r0].sum()) >= 2
        free_below = int(free[r1:].sum()) >= 2
        if free_below and altitude - 1.6 >= min_alt:
            return {"blocked": True, "maneuver": "descend", "front": front}
        if free_above and altitude + 1.6 <= max_alt:
            return {"blocked": True, "maneuver": "climb", "front": front}
    # side gap
    best_side = "left" if d["front_left"] >= d["front_right"] else "right"
    if max(d["front_left"], d["front_right"]) > front + 2.5:
        return {"blocked": True, "maneuver": best_side, "front": front}
    return {"blocked": True, "maneuver": "stop", "front": front}


class ManeuverFilter:
    """
    Hysteresis for avoidance decisions. A translucent smoke column makes the depth image
    flicker, so the raw decision can flip every frame (descend/left/right/none); alternating
    commands built an oscillation that flipped the drone twice. A new manoeuvre must be seen
    in `confirm` consecutive frames and the previous one must have been held `hold_s`,
    unless something is closer than `urgent_m`.
    """

    def __init__(self, confirm=3, hold_s=0.8, urgent_m=1.5):
        self.confirm, self.hold_s, self.urgent_m = confirm, hold_s, urgent_m
        self.current = "none"
        self.since = -1e9
        self.cand, self.count = "none", 0

    VERTICAL = ("descend", "climb")

    def reset(self):
        """Forget the current manoeuvre (used when navigation resumes after an inspection)."""
        self.current, self.since = "none", -1e9
        self.cand, self.count = "none", 0
        self.exhausted = None

    def update(self, raw: dict, t: float, altitude=None, min_alt=None, max_alt=None) -> dict:
        m = raw["maneuver"]
        # Commitment ends at the altitude limit: an obstacle taller than the ceiling (or a gap lower
        # than the floor) can't be cleared, and hovering there froze the drone until the stuck
        # watchdog wrongly blocked the street (city 7). Hand over to a side step / stop instead,
        # never the opposite vertical direction (that was the beam limit cycle).
        if altitude is not None and self.current in self.VERTICAL and m != "none":
            at_limit = (self.current == "climb" and max_alt is not None and altitude >= max_alt - 0.3) or \
                       (self.current == "descend" and min_alt is not None and altitude <= min_alt + 0.3)
            if at_limit:
                self.exhausted = self.current
                self.current, self.since = ("stop" if m in self.VERTICAL else m), t
        if getattr(self, "exhausted", None) and m in self.VERTICAL:
            m = "stop" if self.current in ("none", "stop") or self.current in self.VERTICAL else self.current
        if m == "none":
            self.exhausted = None
        # Vertical commitment: once the drone starts going under/over an obstacle it keeps that
        # direction for the whole encounter. decide() judges feasibility from the *current*
        # altitude, so a descent cancels itself after a few cm (alt - 1.6 < min_alt) and flips
        # to climb; that limit cycle hovered the drone next to a beam until it hit it (city 6).
        if self.current in self.VERTICAL and m != "none":
            m = self.current
        if m == self.cand:
            self.count += 1
        else:
            self.cand, self.count = m, 1
        urgent = raw["front"] < self.urgent_m and m != "none"
        if m != self.current and (urgent or (self.count >= self.confirm and t - self.since >= self.hold_s)):
            self.current, self.since = m, t
        out = dict(raw)
        out["maneuver"] = self.current
        out["blocked"] = self.current != "none"
        out["raw_maneuver"] = m
        return out
