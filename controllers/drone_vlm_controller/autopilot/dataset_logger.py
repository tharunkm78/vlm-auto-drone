"""
Auto-labelled dataset collection (Phase 3).

While a mission flies, every `period_s` of sim time this saves the down- and forward-camera
frames and labels them from the hidden ground truth + the drone's pose:
  * down frame  : which survivors fall inside the camera footprint (pixel position, condition)
  * forward frame: which hazards are in view and not occluded by buildings (type, distance)
Labels are written to disk only; they never reach the drone's decisions.
"""

import csv
import json
import math
import os
import time

import cv2

from autopilot.geometry import focal_px


class DatasetLogger:

    def __init__(self, project_root, mission, run_args, period_s=2.0):
        self.mission = mission
        self.gt = mission.ground_truth
        self.period = period_s
        self.last_t = -1e9
        run_id = f"{mission.name}_{run_args['mode']}_{time.strftime('%Y%m%d_%H%M%S')}"
        self.dir = os.path.join(project_root, "dataset", run_id)
        os.makedirs(os.path.join(self.dir, "down"), exist_ok=True)
        os.makedirs(os.path.join(self.dir, "fwd"), exist_ok=True)
        self.f = open(os.path.join(self.dir, "labels.csv"), "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.w.writerow(["frame", "sim_t", "x", "y", "z", "yaw", "tilt", "world", "seed",
                         "down_person", "down_people", "fwd_hazards"])
        self.n = 0
        self.world, self.seed = mission.name, run_args.get("seed", -1)

    # ── geometry ────────────────────────────────────────────────────────────
    @staticmethod
    def world_to_down_pixel(px, py, x, y, alt, yaw, w=320, h=240, cam_below=0.12):
        hh = max(alt - cam_below, 0.5)
        f = focal_px(w)
        dx, dy = px - x, py - y
        fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
        left = -dx * math.sin(yaw) + dy * math.cos(yaw)
        return w / 2.0 - left * f / hh, h / 2.0 - fwd * f / hh

    def visible(self, x, y, hx, hy):
        """Line of sight along streets (buildings occlude): sample the segment."""
        d = math.hypot(hx - x, hy - y)
        steps = max(2, int(d / 0.75))
        for i in range(1, steps):
            t = i / steps
            if not self.mission.on_street(x + (hx - x) * t, y + (hy - y) * t, margin=-0.5):
                return False
        return True

    # ── per frame ───────────────────────────────────────────────────────────
    def maybe_log(self, t, state, down_bgr, fwd_bgr, tilt, busy):
        if busy or down_bgr is None or fwd_bgr is None or t - self.last_t < self.period:
            return
        self.last_t = t
        x, y, z, yaw = state["x"], state["y"], state["altitude"], state["yaw"]
        people = []
        for s in self.gt.get("survivors", []):
            u, v = self.world_to_down_pixel(s["x"], s["y"], x, y, z, yaw)
            if -15 <= u <= 335 and -15 <= v <= 255:
                people.append({"id": s["id"], "condition": s["condition"], "u": round(u, 1), "v": round(v, 1),
                               "fully_in": bool(10 <= u <= 310 and 10 <= v <= 230)})
        hazards = []
        for h in self.gt.get("hazards", []):
            dx, dy = h["x"] - x, h["y"] - y
            d = math.hypot(dx, dy)
            bearing = math.atan2(math.sin(math.atan2(dy, dx) - yaw), math.cos(math.atan2(dy, dx) - yaw))
            if 1.0 < d < 25.0 and abs(bearing) < 0.6 and self.visible(x, y, h["x"], h["y"]):
                hazards.append({"type": h["type"], "dist": round(d, 1), "bearing": round(bearing, 2)})
        name = f"{self.n:05d}"
        cv2.imwrite(os.path.join(self.dir, "down", name + ".jpg"), down_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(os.path.join(self.dir, "fwd", name + ".jpg"), fwd_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        self.w.writerow([name, round(t, 1), round(x, 2), round(y, 2), round(z, 2), round(yaw, 3), round(tilt, 3),
                         self.world, self.seed, int(any(p["fully_in"] for p in people)),
                         json.dumps(people), json.dumps(hazards)])
        self.f.flush()
        self.n += 1

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass
