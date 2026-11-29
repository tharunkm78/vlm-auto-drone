"""Hazard pipeline: forward multiple-choice, depth-event classification, blocked-street type, flood."""

from autopilot.common import *  # noqa: F401,F403  (shared imports, constants, helpers)
from autopilot.geometry import fwd_pixel_to_ground, location_agreement


class HazardMixin:

    HAZARD_LETTER = {"B": "fire", "C": "flood", "D": "gas", "E": "collapse"}

    BLOCKER_LETTER = {"A": "collapse", "B": "gas", "C": "fire", "D": "beam"}

    def fwd_pixel_to_ground(self, u, v, w, h, pos, yaw, tilt):
        """Forward-camera pixel -> ground point. See autopilot/geometry.py."""
        return fwd_pixel_to_ground(u, v, w, h, pos[0], pos[1], pos[2], yaw, tilt)

    def hazard_flag(self, kind, hp, t, conf=None, detail="", image=None, radius=8.0):
        if any(f["condition"] == kind and math.hypot(f["x"] - hp[0], f["y"] - hp[1]) < radius
               for f in self.sar.flags if f["type"] == "hazard"):
            return None
        f = self.flag("hazard", (hp[0], hp[1], 0.0), HAZARD_ACTIONS.get(kind, "mark_location"), t,
                      detail=detail, condition=kind, confidence=conf)
        if image is not None:
            f["image"] = self.save_frame(image, f"flag_{f['id']}_{kind}")
        return f

    def log_hazard_probs(self, pos, yaw, t, probs):
        if self._haz_csv is None:
            path = os.path.join(PROJECT_ROOT, "evaluation", "logs",
                                f"hazard_probs_{self.sar.name}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
            self._haz_csv = open(path, "w", encoding="utf-8")
            self._haz_csv.write("sim_t,x,y,z,yaw," + ",".join(sorted(probs)) + "\n")
        self._haz_csv.write(f"{t:.1f},{pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f},{yaw:.3f}," +
                            ",".join(f"{probs[k]:.4f}" for k in sorted(probs)) + "\n")
        self._haz_csv.flush()

    def handle_hazard_choice(self, res, state, t):
        probs = res.get("probs") or {}
        if not probs:
            return
        frame, pos, yaw, tilt = self._haz_ctx
        self.log_hazard_probs(pos, yaw, t, probs)
        self._gas_hist.append((t, probs.get("D", 0.0)))
        self._gas_hist = [(tt, p) for tt, p in self._gas_hist if t - tt <= 12.0]
        # The model answers "collapse" for nearly every street view, so argmax is useless;
        # each hazard has its own threshold calibrated against ground truth (sar_city_3).
        th = self.sar_cfg.get("hazard_thresholds", {"fire": 0.22, "gas": 0.25})
        hits = {k: probs[L] for L, k in self.HAZARD_LETTER.items()
                if k in th and probs.get(L, 0) >= th[k]}
        prev, self._last_haz_hits = self._last_haz_hits, set(hits)
        for kind, p in sorted(hits.items(), key=lambda kv: -kv[1]):
            if kind in prev and self._pending_haz_locate is None:
                self._pending_haz_locate = (frame, kind, pos, yaw, tilt, p)
                break

    def handle_hazard_locate(self, res, state, t):
        frame, kind, pos, yaw, tilt, conf = self._haz_locate_ctx
        boxes = res.get("boxes") or []
        h, w = frame.shape[:2]
        boxes = [b for b in boxes if (b[2] - b[0]) * (b[3] - b[1]) < 0.6 * w * h]
        if not boxes:
            return
        b = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        g = self.fwd_pixel_to_ground((b[0] + b[2]) / 2, b[3], w, h, pos, yaw, tilt)
        if g is None or not (1.5 < g[2] < 30) or not self.sar.on_street(g[0], g[1], 0.0):
            return
        img = frame.copy()
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
        if self.sar_cfg.get("hazard_location_agreement", True):
            # one located sighting is only a candidate; a second one from another frame must land
            # within 4 m (forward-camera gas produced 26 of 70 false hazard flags on cities 6-10)
            agreed, self._haz_cands = location_agreement(getattr(self, "_haz_cands", {}), kind, g, t)
            if agreed is None:
                return
            g = (agreed[0], agreed[1], g[2])
        self.hazard_flag(kind, g, t, conf=round(conf, 3),
                         detail=f"seen {g[2]:.0f} m ahead (2 sightings agree), P={conf:.2f}", image=img)

    def queue_partial(self, default_kind, hp, how):
        """A depth event (go under/over/around): ask what it is before flagging."""
        if self.robot.getTime() - getattr(self, "_nav_resume_t", -1e9) < \
                self.sar_cfg.get("post_task_flag_holdoff_s", 3.0):
            return              # MARK32: depth state right after an inspection is not a route obstacle
        if not self.uses_vlm:           # no_vlm / yolo baselines: depth alone says "beam" / "partial blockage"
            self.hazard_flag(default_kind, hp, self.robot.getTime(), detail=f"{how} (depth only)",
                             image=self._fwd_frame, radius=6.0)
            return
        if self._pending_partial is not None or self._fwd_frame is None:
            return
        if any(math.hypot(f["x"] - hp[0], f["y"] - hp[1]) < 6 for f in self.sar.flags
               if f["type"] == "hazard"):
            return
        if self._partial_ctx is not None and math.hypot(self._partial_ctx[1][0] - hp[0],
                                                        self._partial_ctx[1][1] - hp[1]) < 6:
            return
        self._pending_partial = (self._fwd_frame.copy(), hp, default_kind, how)

    def handle_partial(self, res, state, t):
        frame, hp, default_kind, how = self._partial_ctx
        probs = res.get("probs") or {}
        kind = default_kind
        if probs.get("C", 0) >= 0.30:
            kind = "fire"
        elif probs.get("B", 0) >= 0.30 and not self.sar_cfg.get("no_gas_on_depth_events", True):
            kind = "gas"        # disabled by default: 0 of 12 depth-event gas labels were right (cities 6-10)
        self.hazard_flag(kind, hp, t, conf=probs.get({"fire": "C", "gas": "B"}.get(kind, "D"), None),
                         radius=6.0, image=frame,
                         detail=f"{how}; " + ", ".join(f"{self.BLOCKER_LETTER[k]} {v:.2f}" for k, v in
                                                       sorted(probs.items(), key=lambda kv: -kv[1])))

    def handle_flood(self, res, state, t):
        frame, pos, yaw = self._flood_ctx
        p = float(res.get("p_yes", 0.0))
        if self._flood_csv is None:
            path = os.path.join(PROJECT_ROOT, "evaluation", "logs",
                                f"flood_probs_{self.sar.name}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
            self._flood_csv = open(path, "w", encoding="utf-8")
            self._flood_csv.write("sim_t,x,y,z,yaw,p_flood\n")
        self._flood_csv.write(f"{t:.1f},{pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f},{yaw:.3f},{p:.4f}\n")
        self._flood_csv.flush()
        th = self.sar_cfg.get("hazard_thresholds", {}).get("flood", 0.6)
        self._flood_hits = self._flood_hits + 1 if p >= th else 0
        if self._flood_hits >= 2:
            self._flood_hits = 0
            self.hazard_flag("flood", pos, t, conf=round(p, 3), radius=10.0, image=frame,
                             detail=f"water under the drone, P={p:.2f}")

    def handle_blocker(self, res, state, t):
        probs = res.get("probs") or {}
        frame, hp = self._blocker_ctx
        if not probs:
            return
        # A single snapshot at the wall can't tell gas from collapse (both ~0.4 on some maps);
        # the forward camera's P(gas) during the approach can: gas ~0.27, collapses ~0.17.
        recent = [p for tt, p in self._gas_hist if t - tt <= 10.0]
        approach_gas = sum(recent) / len(recent) if recent else 0.0
        probs = dict(probs, approach_gas=round(approach_gas, 3))
        # combine both weak signals (fitted on 6 blocked streets in cities 3-5; provisional):
        # gas scored 1.07 / 1.18, collapses 0.67-0.95
        gas_score = probs.get("B", 0) + 3.0 * approach_gas
        probs["gas_score"] = round(gas_score, 3)
        if gas_score >= self.sar_cfg.get("gas_score_threshold", 1.0):
            top = "B"
        elif probs.get("C", 0) >= 0.30:
            top = "C"
        else:
            top = "A"
        kind = self.BLOCKER_LETTER[top]
        self.hazard_flag(kind, hp, t, conf=probs[top], radius=6.0,
                         detail="blocking the street: " + ", ".join(
                             f"{self.BLOCKER_LETTER.get(k, k)} {v:.2f}" for k, v in
                             sorted(probs.items(), key=lambda kv: -kv[1])), image=frame)
