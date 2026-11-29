"""
Search-and-rescue mission logic: street-coverage route, replanning around
blocked streets, action flags, and the end-of-mission report with
ground-truth scoring.

The drone knows only the pre-disaster street map (nodes = intersections,
edges = streets). Which streets are blocked it discovers in flight.
"""

import json
import math
import os
import time
from collections import deque

RESPONSE_FALLBACK = {
    "trapped": "call_extraction",
    "injured": "call_medic",
    "stranded": "call_extraction",
    "mobile": "deliver_water",
}
VALID_RESPONSES = {"call_extraction", "call_medic", "deliver_water", "deliver_food",
                   "deliver_medkit", "mark_location"}
HAZARD_ACTIONS = {
    "fire": "avoid_area + notify fire crew",
    "gas": "avoid_area + notify hazmat",
    "flood": "mark_location + check for stranded people",
    "collapse": "street impassable - reroute ground teams",
    "debris": "mark_location",
    "beam": "mark_location - overhead obstruction",
}


def ekey(a, b):
    return tuple(sorted((a, b)))


class SARMission:

    def __init__(self, mission_path: str, cfg: dict):
        with open(mission_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.path = mission_path
        self.name = os.path.splitext(os.path.basename(mission_path))[0]
        self.cfg = cfg
        m = data["map"]
        self.ground_truth = data.get("ground_truth", {})   # scoring only
        self.nodes = {k: tuple(v) for k, v in m["nodes"].items()}
        self.adj = {k: set() for k in self.nodes}
        for a, b in m["edges"]:
            self.adj[a].add(b); self.adj[b].add(a)
        self.all_edges = {ekey(a, b) for a, b in m["edges"]}
        self.start = m["start"]
        self.cruise_alt = m.get("cruise_altitude", 5.0)
        self.max_alt = m.get("max_altitude", 8.0)
        self.street_w = m.get("street_width", 7.0)

        self.current = self.start          # last intersection reached
        self.path: list = []               # intersections still to visit, in order
        self.visited = set()
        self.blocked = set()
        self.soft_blocked = set()      # blocked only because the drone made no progress
        self._soft_cleared = False
        self.returning = False
        self.complete = False
        self.flags: list = []
        self._next_id = 1
        self.t_start = None
        self.t_end = None
        self.checked_spots: list = []      # inspected locations without a person

    # ── route ────────────────────────────────────────────────────────────────

    def xy(self, n):
        return self.nodes[n]

    def target_node(self):
        if not self.path:
            self._plan()
        return self.path[0] if self.path else None

    def target(self):
        n = self.target_node()
        return self.nodes[n] if n else None

    def _open(self, a, b):
        return ekey(a, b) not in self.blocked

    def _bfs(self, src, goal_fn):
        prev = {src: None}
        q = deque([src])
        while q:
            u = q.popleft()
            if goal_fn(u) and u != src:
                out = [u]
                while prev[out[-1]] != src:
                    out.append(prev[out[-1]])
                return out[::-1]
            for v in sorted(self.adj[u]):
                if v not in prev and self._open(u, v):
                    prev[v] = u
                    q.append(v)
        return None

    def _plan(self, heading=None):
        if self.returning:
            if self.current == self.start:
                self.complete = True
                return
            p = self._bfs(self.current, lambda n: n == self.start)
            if not p and self.soft_blocked and not self._soft_cleared:
                # cut off from base only by "no progress" blocks: give those streets one more try
                self._reopen_soft()
                p = self._bfs(self.current, lambda n: n == self.start)
            self.path = p or []
            if not p:
                self.complete = True
            return
        # 1) an unvisited open street right here (prefer going straight on)
        options = [v for v in self.adj[self.current]
                   if self._open(self.current, v) and ekey(self.current, v) not in self.visited]
        if options:
            if heading is not None:
                cx, cy = self.nodes[self.current]
                options.sort(key=lambda v: abs(math.atan2(
                    math.sin(math.atan2(self.nodes[v][1] - cy, self.nodes[v][0] - cx) - heading),
                    math.cos(math.atan2(self.nodes[v][1] - cy, self.nodes[v][0] - cx) - heading))))
            self.path = [options[0]]
            return
        # 2) travel to the nearest intersection that still has an unvisited open street
        def has_work(n):
            return any(self._open(n, v) and ekey(n, v) not in self.visited for v in self.adj[n])
        p = self._bfs(self.current, has_work)
        if p:
            self.path = p
            return
        # 3) everything reachable is covered -> go home (but first retry streets that were only
        #    "blocked" because the drone stalled; a false block can isolate it, city 7)
        if self.soft_blocked and not self._soft_cleared:
            self._reopen_soft()
            p = self._bfs(self.current, has_work)
            if p:
                self.path = p
                return
        self.returning = True
        self._plan()

    def arrived(self, heading=None):
        n = self.path.pop(0)
        if n != self.current:
            self.visited.add(ekey(self.current, n))
        self.current = n
        if not self.path:
            self._plan(heading)

    def _reopen_soft(self):
        self.blocked -= self.soft_blocked
        self.soft_blocked = set()
        self._soft_cleared = True

    def mark_blocked(self, reason, pos, soft=False):
        """Current street is impassable: block it and turn back to the last intersection.
        soft=True: evidence is only a lack of progress, so the block may be retried once."""
        if not self.path:
            return None
        nxt = self.path[0]
        if nxt == self.current:
            return None
        k = ekey(self.current, nxt)
        self.blocked.add(k)
        if soft and not self._soft_cleared:
            self.soft_blocked.add(k)
        self.path = [self.current]          # fly back, then replan from there
        return self.add_flag("blocked_street", pos, action="reroute - street impassable",
                             detail=f"{self.current}<->{nxt}: {reason}")

    def on_street(self, x, y, margin=0.0):
        """Is (x, y) inside a street corridor (minus margin from the building edge)?"""
        half = self.street_w / 2 - margin
        xs = sorted({v[0] for v in self.nodes.values()})
        ys = sorted({v[1] for v in self.nodes.values()})
        in_x = any(abs(x - cx) <= half for cx in xs) and min(ys) - half <= y <= max(ys) + half
        in_y = any(abs(y - cy) <= half for cy in ys) and min(xs) - half <= x <= max(xs) + half
        return in_x or in_y

    def start_return(self):
        self.returning = True
        self.path = []

    def coverage(self):
        reachable = self.all_edges - self.blocked
        return len(self.visited & reachable), len(reachable)

    # ── flags ────────────────────────────────────────────────────────────────

    def near_flag(self, kind, x, y, radius):
        for f in self.flags:
            if f["type"] == kind and math.hypot(f["x"] - x, f["y"] - y) < radius:
                return f
        return None

    def near_checked(self, x, y, radius=3.5):
        return any(math.hypot(cx - x, cy - y) < radius for cx, cy in self.checked_spots)

    def add_flag(self, kind, pos, action, detail="", condition="", confidence=None, sim_t=0.0):
        f = {"id": self._next_id, "type": kind, "x": round(pos[0], 2), "y": round(pos[1], 2),
             "z": round(pos[2], 2) if len(pos) > 2 else 0.0, "condition": condition,
             "action": action, "detail": detail, "confidence": confidence,
             "sim_time_s": round(sim_t, 1)}
        self._next_id += 1
        self.flags.append(f)
        return f

    @staticmethod
    def pick_response(condition, vlm_response):
        r = (vlm_response or "").strip().lower()
        if r in VALID_RESPONSES and r != "mark_location":
            return r
        return RESPONSE_FALLBACK.get(condition, "call_medic")

    # ── report ───────────────────────────────────────────────────────────────

    def score(self):
        gt = self.ground_truth
        out = {}
        surv_flags = [f for f in self.flags if f["type"] == "survivor"]
        found, correct, matched_flags = [], 0, set()
        for s in gt.get("survivors", []):
            best = None
            for f in surv_flags:
                d = math.hypot(f["x"] - s["x"], f["y"] - s["y"])
                if d < 4.5 and (best is None or d < best[0]):
                    best = (d, f)
            if best:
                matched_flags.add(best[1]["id"])
                ok = best[1]["action"] in s["expected_responses"]
                correct += ok
                found.append({"survivor": s["id"], "condition": s["condition"],
                              "flag": best[1]["id"], "flagged_condition": best[1]["condition"],
                              "action": best[1]["action"], "action_correct": ok,
                              "position_error_m": round(best[0], 2)})
        n = len(gt.get("survivors", []))
        out["survivors_total"] = n
        out["survivors_found"] = len(found)
        out["recall"] = round(len(found) / n, 3) if n else None
        out["correct_actions"] = correct
        out["false_positive_flags"] = len([f for f in surv_flags if f["id"] not in matched_flags])
        out["matches"] = found
        haz = [f for f in self.flags if f["type"] == "hazard"]
        hz_found = 0
        for h in gt.get("hazards", []):
            if any(math.hypot(f["x"] - h["x"], f["y"] - h["y"]) < 7 and f["condition"] == h["type"]
                   for f in haz):
                hz_found += 1
        out["hazards_total"] = len(gt.get("hazards", []))
        out["hazards_flagged_correct_type"] = hz_found
        gt_blocked = {ekey(*e) for e in gt.get("blocked_edges", [])}
        out["blocked_streets_total"] = len(gt_blocked)
        out["blocked_streets_detected"] = len(gt_blocked & self.blocked)
        out["streets_wrongly_marked_blocked"] = len(self.blocked - gt_blocked)
        return out

    def write_report(self, log_dir, extra: dict):
        os.makedirs(log_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        cov = self.coverage()
        report = {
            "mission": self.name,
            "flags": self.flags,
            "coverage_streets": f"{cov[0]}/{cov[1]}",
            "blocked_streets_found": [list(e) for e in sorted(self.blocked)],
            "score_vs_ground_truth": self.score(),
            **extra,
        }
        jpath = os.path.join(log_dir, f"sar_report_{self.name}_{ts}.json")
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        s = report["score_vs_ground_truth"]
        lines = [f"# SAR mission report — {self.name}", "",
                 f"- Streets covered: {report['coverage_streets']}",
                 f"- Survivors found: {s['survivors_found']}/{s['survivors_total']} "
                 f"(correct action for {s['correct_actions']}), false alarms: {s['false_positive_flags']}",
                 f"- Hazards flagged with correct type: {s['hazards_flagged_correct_type']}/{s['hazards_total']}",
                 f"- Blocked streets detected: {s['blocked_streets_detected']}/{s['blocked_streets_total']} "
                 f"(wrongly blocked: {s['streets_wrongly_marked_blocked']})"]
        for k, v in extra.items():
            lines.append(f"- {k.replace('_', ' ')}: {v}")
        lines += ["", "## Flags (what the drone says should be done)", "",
                  "| # | Type | Where (x, y) | Condition | Action | Detail | Image |", "|---|---|---|---|---|---|---|"]
        for f in self.flags:
            lines.append(f"| {f['id']} | {f['type']} | ({f['x']}, {f['y']}) | {f['condition']} | "
                         f"{f['action']} | {str(f['detail'])[:80]} | "
                         + (f"[view]({f['image']})" if f.get("image") else "") + " |")
        mpath = jpath[:-5] + ".md"
        with open(mpath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return jpath, mpath
