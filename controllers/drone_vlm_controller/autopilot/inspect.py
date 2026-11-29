"""Survivor pipeline: scan -> locate -> centre -> confirm -> side-view triage -> flag -> respond."""

from autopilot.common import *  # noqa: F401,F403  (shared imports, constants, helpers)
from autopilot.geometry import down_pixel_to_ground


class InspectMixin:

    def _busy_task(self):
        return self.task is not None and self.task["name"] == "inspect" and \
            self.task["stage"] in ("look", "relocate", "crop_check", "side_move", "side_look", "respond")

    def flag(self, kind, pos, action, t, detail="", condition="", confidence=None):
        f = self.sar.add_flag(kind, pos, action, detail, condition, confidence, t)
        msg = (f"FLAG #{f['id']} {kind.upper()}" + (f" ({condition})" if condition else "") +
               f" at ({f['x']:.1f}, {f['y']:.1f}) -> ACTION: {action}" + (f" | {detail}" if detail else ""))
        logger.info("!" * 8 + " " + msg)
        if self.metrics:
            self.metrics.log_event("flag", pos, json.dumps(f), t)
        if getattr(self, "board", None):
            self.board.note_flag(f, t)
        return f

    def ahead_pos(self, pos, yaw, dist):
        return (pos[0] + dist * math.cos(yaw), pos[1] + dist * math.sin(yaw), pos[2])

    def handle_sar_result(self, res, state, t):
        meta = res.get("_meta", {})
        if meta.get("invalid_output") or meta.get("error"):
            return
        self._vlm_last, self._vlm_last_time = res, time.time()
        conf = float(res.get("confidence", 0) or 0)
        pos = self._inflight_pos or self.pos(state)
        sc = self.sar_cfg
        logger.info(f"VLM {meta.get('latency', 0):.2f}s SAR | below={res.get('survivor_below')} "
                    f"ahead={res.get('survivor_ahead')} hazard={res.get('hazard')} "
                    f"passable={res.get('path_passable')} conf={conf}")

        # hazards (seen in the forward view -> located a few metres ahead)
        haz = str(res.get("hazard", "none")).lower()
        if haz == "collapse" and res.get("path_passable") is not False:
            haz = "debris"                      # a building next to an open street is not a collapse
        prev_haz = self._last_hazard
        self._last_hazard = haz
        if haz == "debris" and haz == prev_haz:
            self.event("debris_noted", state, "street-level debris ahead", t)
        strong = haz in ("fire", "gas", "flood") and conf >= 0.8
        near_beam = haz != "beam" or (self._depth is not None and self._depth["front"] < 10)
        if haz in HAZARD_ACTIONS and haz != "debris" and conf >= sc.get("hazard_confidence", 0.55) \
                and (haz == prev_haz or strong) and near_beam:
            dist = min(self._depth["front"], 10.0) if (haz == "beam" and self._depth) else 6.0
            hp = self.ahead_pos(pos, state["yaw"], dist)
            if not any(f["condition"] == haz and math.hypot(f["x"] - hp[0], f["y"] - hp[1]) < 9
                       for f in self.sar.flags if f["type"] == "hazard"):
                f = self.flag("hazard", hp, HAZARD_ACTIONS[haz], t, condition=haz, confidence=conf)
                if self._last_comp is not None:
                    f["image"] = self.save_frame(cv2.cvtColor(self._last_comp, cv2.COLOR_RGB2BGR),
                                                 f"flag_{f['id']}_{haz}")
            if haz == "gas" and self._depth and self._depth["front"] < 12 and not self.sar.returning:
                f = self.sar.mark_blocked("gas cloud ahead", hp)
                if f:
                    self.flag_announce(f)

        # street passable? two confident "no" votes while something is close -> blocked
        if res.get("path_passable") is False and conf >= 0.65 and self._depth and \
                self._depth["front"] < 9:
            self._vlm_block_votes += 1
            if self._vlm_block_votes >= 2:
                f = self.sar.mark_blocked("VLM: street impassable", self.pos(state))
                if f:
                    self.flag_announce(f)
                self._vlm_block_votes = 0
        elif res.get("path_passable") is True:
            self._vlm_block_votes = 0

        # survivors directly below -> stop and inspect
        if res.get("survivor_ahead") is True and conf >= sc.get("survivor_confidence", 0.5):
            ap = self.ahead_pos(pos, state["yaw"], 7.0)
            self.event("survivor_ahead", state, f"possible person ~({ap[0]:.1f}, {ap[1]:.1f})", t)

    def flag_announce(self, f):
        logger.info("!" * 8 + f" FLAG #{f['id']} BLOCKED STREET -> {f['action']} | {f['detail']}")
        self._blocked_since = None
        if self.metrics:
            self.metrics.log_event("flag", (f["x"], f["y"], 0), json.dumps(f), self.robot.getTime())
        if getattr(self, "board", None):
            self.board.note_flag(f, self.robot.getTime())

    def handle_scan_detector(self, res, state, t):
        """yolo baseline: a detector box on the down camera -> go and confirm it."""
        ctx = getattr(self, "_scan_ctx", None)
        if not ctx or ctx[0] is None:
            return
        frame, spos, syaw = ctx
        thr = self.sar_cfg.get("detector_scan_conf", 0.35)
        cand = [(b, sc) for b, sc in zip(res.get("boxes", []), res.get("scores", [])) if sc >= thr]
        if not cand or self.task is not None or self.phase != "mission":
            return
        (x1, y1, x2, y2), sc = max(cand, key=lambda c: c[1])
        ih, iw = frame.shape[:2]
        px, py = self.pixel_to_world((x1 + x2) / 2, (y1 + y2) / 2, iw, ih, spos, syaw)
        if self.sar.near_flag("survivor", px, py, 3.0) or self.sar.near_checked(px, py, 2.5) \
                or not self.sar.on_street(px, py, margin=0.8):
            return
        boxed = frame.copy()
        cv2.rectangle(boxed, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        self.task = {"name": "inspect", "t0": t, "stage": "descend", "yaw0": state["yaw"],
                     "scan_text": f"detector conf {sc:.2f}", "person_xy": (px, py),
                     "scan_image": boxed, "p_scan": sc}
        self.hold_xy = (px, py)
        self._inspect_result = None
        self.event("inspect_start", state, f"detector box at ({px:.1f}, {py:.1f}) conf {sc:.2f}", t)

    def finish_detector_look(self, task, state, t, res):
        """yolo baseline: confirm with the detector at 4 m; triage only from box shape."""
        hx, hy = self.hold_xy
        thr = self.sar_cfg.get("detector_confirm_conf", 0.30)
        cand = [(b, sc) for b, sc in zip(res.get("boxes", []), res.get("scores", [])) if sc >= thr]
        if not cand:
            self.sar.checked_spots.append((hx, hy))
            self.save_frame(self._inspect_frame, f"rejected_low_{hx:.0f}_{hy:.0f}")
            self.event("inspect_clear", state, f"detector found nobody at ({hx:.1f}, {hy:.1f})", t)
            task["stage"] = "climb"
            return
        (x1, y1, x2, y2), sc = max(cand, key=lambda c: c[1])
        w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        # a lying person seen from above is an elongated box; standing is compact (head+shoulders)
        cond, action = ("injured", "call_medic") if max(w, h) / min(w, h) >= 1.6 else ("mobile", "deliver_water")
        img = self._inspect_frame.copy()
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        f = self.flag("survivor", (hx, hy, state["altitude"]), action, t,
                      detail=f"detector conf {sc:.2f}, box aspect {max(w, h) / min(w, h):.1f}",
                      condition=cond, confidence=round(sc, 3))
        f["image"] = self.save_frame(img, f"flag_{f['id']}_survivor")
        if self.metrics:
            self.metrics.log_people_found(1)
        if self.sar_cfg.get("auto_respond", True):
            task["stage"], task["t1"], task["action"] = "respond", t, action
        else:
            task["stage"] = "climb"

    def handle_scan(self, res, state, t):
        ctx = getattr(self, "_scan_ctx", None)
        if not ctx or ctx[0] is None:
            return
        frame, spos, syaw = ctx
        p = float(res.get("p_yes", 0.0))
        if p < self.sar_cfg.get("scan_threshold", 0.12):
            return
        text = f"scan P(person)={p:.2f}"
        if self.sar.near_flag("survivor", spos[0], spos[1], 4.0) or \
                self.sar.near_checked(spos[0], spos[1], 2.0):
            return
        if self.task is None and self.phase == "mission" and self._pending_locate is None:
            # second opinion: ask the model to box the person in the same frame
            self._pending_locate = (frame, spos, syaw, text)
            self._locate_ctx_p = p

    def handle_tiles(self, task, state, t, res):
        """
        The centred look failed. If one quadrant scores high, the target is probably off-centre
        (projection error, or a raised target such as a car roof that shrinks the footprint):
        move over that quadrant's centre and look again, once. Otherwise reject the spot.
        """
        sc = self.sar_cfg
        hx, hy = self.hold_xy
        best = max(res["tiles"], key=lambda r: r[0])
        p, x1, y1, x2, y2 = best
        task["p_tiles"] = p
        pose = getattr(self, "_inspect_pose", None)
        if p >= sc.get("tile_threshold", 0.30) and task.get("recentred", 0) < 1 \
                and self._inspect_frame is not None and pose is not None:
            ih, iw = self._inspect_frame.shape[:2]
            (px, py, pz), yaw = pose
            gx, gy = self.pixel_to_world((x1 + x2) / 2, (y1 + y2) / 2, iw, ih, (px, py, pz), yaw)
            if math.hypot(gx - hx, gy - hy) < 3.0:
                task["recentred"] = task.get("recentred", 0) + 1
                self.hold_xy = (gx, gy)
                task["stage"], task["t0"] = "descend", t
                self.event("inspect_recentre", state,
                           f"quadrant P(person)={p:.2f}: moving from ({hx:.1f}, {hy:.1f}) to ({gx:.1f}, {gy:.1f})", t)
                return
        if self.try_reacquire(task, state, t, f"{task.get('low_text', '')[:30]}, best quadrant {p:.2f}"):
            return
        self.sar.checked_spots.append((hx, hy))
        self.save_frame(self._inspect_frame, f"rejected_low_{hx:.0f}_{hy:.0f}")
        self.event("inspect_clear", state,
                   f"low look at ({hx:.1f}, {hy:.1f}): {task.get('low_text', '')[:40]}, best quadrant {p:.2f}", t)
        task["stage"] = "climb"

    def try_reacquire(self, task, state, t, why):
        """
        Second look before rejecting. 7 of 11 survivors missed on cities 6-10 were inspected and then
        rejected at the 4 m close look, mostly with P(person) ~0.03-0.13 although the cruise scan had
        seen them (P >= 0.15): the location estimate was off and the narrower 4 m footprint missed
        the person. Go back to where the scan saw them, box them again, and descend once more.
        """
        sc = self.sar_cfg
        if not sc.get("second_look", True) or task.get("reacquired") or "scan_pos" not in task:
            return False
        if float(task.get("p_scan") or 0.0) < sc.get("second_look_min_scan", 0.15):
            return False
        sx, sy, _ = task["scan_pos"]
        task["reacquired"] = 1
        task["stage"], task["t1"] = "reacquire_move", t
        self.hold_xy = (sx, sy)
        self.target_altitude = self.cruise_altitude
        self.event("inspect_second_look", state, f"low look failed ({why}); re-acquiring from the scan "
                                                 f"position ({sx:.1f}, {sy:.1f})", t)
        return True

    def handle_reacquire(self, task, state, t, res):
        sc = self.sar_cfg
        ox, oy = task["person_xy"]
        pose = getattr(self, "_reacq_pose", None)
        frame = getattr(self, "_reacq_frame", None)
        best = None
        if pose is not None and frame is not None:
            ih, iw = frame.shape[:2]
            (px, py, pz), yaw = pose
            for b in (res.get("boxes") or []):
                if (b[2] - b[0]) * (b[3] - b[1]) >= 0.20 * iw * ih:
                    continue
                gx, gy = self.pixel_to_world((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, iw, ih, (px, py, pz), yaw)
                d = math.hypot(gx - ox, gy - oy)
                if d <= sc.get("second_look_radius", 4.0) and self.sar.on_street(gx, gy, margin=0.5) and \
                        (best is None or d < best[2]):
                    best = (gx, gy, d)
        if best is None:
            hx, hy = task["person_xy"]
            self.sar.checked_spots.append((hx, hy))
            self.event("inspect_clear", state, f"second look at ({hx:.1f}, {hy:.1f}): no person re-boxed "
                                               f"within {sc.get('second_look_radius', 4.0):.0f} m", t)
            task["stage"] = "climb"
            return
        self.hold_xy = (best[0], best[1])
        task["person_xy"] = (best[0], best[1])
        task["stage"], task["t0"] = "descend", t
        task.pop("recentred", None)
        self.event("inspect_reacquired", state, f"person re-boxed at ({best[0]:.1f}, {best[1]:.1f}), "
                                                f"{best[2]:.1f} m from the first estimate", t)

    def pixel_to_world(self, u, v, img_w, img_h, pos, yaw):
        """Down-camera pixel -> ground (x, y). See autopilot/geometry.py."""
        return down_pixel_to_ground(u, v, img_w, img_h, pos[0], pos[1], pos[2], yaw)

    def handle_locate(self, res, state, t):
        frame, spos, syaw, text = self._locate_ctx
        boxes = res.get("boxes") or []
        if not boxes:
            self.sar.checked_spots.append((spos[0], spos[1]))
            self.save_frame(frame, f"rejected_{spos[0]:.0f}_{spos[1]:.0f}")
            self.event("scan_rejected", state, f"no person boxed: {text[:70]}", t)
            return
        ih, iw = frame.shape[:2]
        boxes = [b for b in boxes if (b[2] - b[0]) * (b[3] - b[1]) < 0.20 * iw * ih]
        if not boxes:
            self.sar.checked_spots.append((spos[0], spos[1]))
            self.event("scan_rejected", state, f"only oversized boxes: {text[:70]}", t)
            return
        x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        px, py = self.pixel_to_world((x1 + x2) / 2, (y1 + y2) / 2, iw, ih, spos, syaw)
        if self.sar.near_flag("survivor", px, py, 3.0) or self.sar.near_checked(px, py, 2.5):
            return
        if not self.sar.on_street(px, py, margin=0.8):
            self.sar.checked_spots.append((px, py))
            self.event("scan_rejected", state, f"box off the street at ({px:.1f}, {py:.1f})", t)
            return
        boxed = frame.copy()
        cv2.rectangle(boxed, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        if self.task is None and self.phase == "mission":
            self.task = {"name": "inspect", "t0": t, "stage": "descend", "yaw0": state["yaw"],
                         "scan_text": text, "person_xy": (px, py), "scan_image": boxed,
                         "p_scan": self._locate_ctx_p, "scan_pos": tuple(spos), "scan_yaw": syaw}
            self.hold_xy = (px, py)
            self._inspect_result = None
            self.save_frame(boxed, f"scan_hit_{px:.0f}_{py:.0f}")
            self.event("inspect_start", state, f"person boxed at ({px:.1f}, {py:.1f}): {text[:70]}", t)

    def run_inspect(self, state, t):
        task = self.task
        sc = self.sar_cfg
        stage = task["stage"]
        if stage == "descend":
            hx, hy = self.hold_xy
            err = math.hypot(state["x"] - hx, state["y"] - hy)
            speed = math.hypot(*self._vel)
            over = err < 0.5 and speed < 0.3
            if err < 1.5:
                self.target_altitude = sc.get("inspect_altitude", 4.0)
            if (over and state["altitude"] < self.target_altitude + 0.3) or t - task["t0"] > 25:
                task["stage"], task["t1"] = "look", t
                self._pending_inspect = "detect" if self.run_args["mode"] == "yolo" else "pyes"
                self._inspect_result = None
        elif stage == "look":
            res = self._inspect_result
            if res is not None and self.run_args["mode"] == "yolo":
                self._inspect_result = None
                self.finish_detector_look(task, state, t, res)
            elif res is not None:
                self._inspect_result = None
                p = float(res.get("p_yes", 0.0))
                task["p_low"] = p
                p_scan = float(task.get("p_scan") or 0.0)
                if p >= sc.get("confirm_threshold", 0.30) or \
                        (p_scan >= sc.get("combo_scan", 0.15) and p >= sc.get("combo_low", 0.10)):
                    task["low_frame"] = self._inspect_frame
                    self.start_side_view(task, state, t)
                else:
                    task["stage"], task["t1"], task["low_text"] = "relocate", t, f"P(person)={p:.2f}"
                    self._pending_relocate = True
            elif t - task["t1"] > 12:
                self.sar.checked_spots.append(self.hold_xy)
                task["stage"] = "climb"
        elif stage == "reacquire_move":
            sx, sy = self.hold_xy
            err = math.hypot(state["x"] - sx, state["y"] - sy)
            speed = math.hypot(*self._vel)
            if (err < 0.6 and speed < 0.3 and abs(state["altitude"] - self.target_altitude) < 0.4
                    and self.inspect_yaw_ready(state)) or t - task["t1"] > 20:
                if "re_settled" not in task:
                    task["re_settled"] = t
                elif t - task["re_settled"] > 0.8:
                    task["stage"], task["t1"] = "reacquire_look", t
                    self._pending_reacq = True
                    self._inspect_result = None
        elif stage == "reacquire_look":
            res = self._inspect_result
            if res is not None:
                self._inspect_result = None
                self.handle_reacquire(task, state, t, res)
            elif t - task["t1"] > 12:
                self.sar.checked_spots.append(task["person_xy"])
                task["stage"] = "climb"
        elif stage == "side_move":
            sx, sy = task["side_xy"]
            err = math.hypot(state["x"] - sx, state["y"] - sy)
            speed = math.hypot(*self._vel)
            if (err < 0.6 and speed < 0.3 and abs(state["altitude"] - self.target_altitude) < 0.35
                    and self.inspect_yaw_ready(state)) or t - task["t1"] > 20:
                if "settled" not in task:
                    task["settled"] = t
                elif t - task["settled"] > 1.0:          # let the gimbal settle
                    task["stage"], task["t1"] = "side_look", t
                    self._pending_side = True
                    self._inspect_result = None
        elif stage == "side_look":
            res = self._inspect_result
            if res is not None or t - task["t1"] > 10:
                self._inspect_result = None
                res = res or {}
                task["triage_raw"] = res.get("probs")
                self.finish_triage(task, state, t, res.get("calibrated") or res.get("probs"))
        elif stage == "relocate":
            res = self._inspect_result
            if res is not None and "tiles" in res:
                self._inspect_result = None
                self.handle_tiles(task, state, t, res)
            elif res is not None:
                self._inspect_result = None
                hx, hy = self.hold_xy
                ih, iw = (self._inspect_frame.shape[:2] if self._inspect_frame is not None else (240, 320))
                boxes = [b for b in (res.get("boxes") or [])
                         if (b[2] - b[0]) * (b[3] - b[1]) < 0.20 * iw * ih]
                if boxes:
                    # zoom into the box and ask again: grounding boxes *something* even on empty road
                    b = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                    pad = 12
                    x1, y1 = max(0, int(b[0]) - pad), max(0, int(b[1]) - pad)
                    x2, y2 = min(iw, int(b[2]) + pad), min(ih, int(b[3]) + pad)
                    crop = self._inspect_frame[y1:y2, x1:x2]
                    if crop.size:
                        scale = 224.0 / max(crop.shape[:2])
                        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                        img = self._inspect_frame.copy()
                        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
                        task["low_frame"], task["crop"] = img, crop
                        task["stage"], task["t1"] = "crop_check", t
                        self._pending_crop = crop
                    else:
                        task["stage"] = "climb"
                else:
                    self.sar.checked_spots.append((hx, hy))
                    self.save_frame(self._inspect_frame, f"rejected_low_{hx:.0f}_{hy:.0f}")
                    self.event("inspect_clear", state,
                               f"low look at ({hx:.1f}, {hy:.1f}): {task.get('low_text', '')[:80]}", t)
                    task["stage"] = "climb"
            elif t - task["t1"] > 10:
                task["stage"] = "climb"
        elif stage == "crop_check":
            res = self._inspect_result
            if res is not None:
                self._inspect_result = None
                p = float(res.get("p_yes", 0.0))
                task["p_low"] = max(task.get("p_low", 0.0), p)
                if p >= sc.get("confirm_threshold", 0.30):
                    self.start_side_view(task, state, t)
                else:
                    hx, hy = self.hold_xy
                    self.sar.checked_spots.append((hx, hy))
                    self.save_frame(task.get("low_frame"), f"rejected_crop_{hx:.0f}_{hy:.0f}")
                    self.event("inspect_clear", state, f"zoomed box at ({hx:.1f}, {hy:.1f}): P(person)={p:.2f}", t)
                    task["stage"] = "climb"
            elif t - task["t1"] > 10:
                task["stage"] = "climb"
        elif stage == "respond":
            act = task["action"]
            el = t - task["t1"]
            if act.startswith("deliver"):
                # Fly over the drop point at the side-view height first, then descend straight down.
                # Descending while flying in from the side view flew the drone into the flooded car
                # under the stranded survivor (city 6). Drop height stays at min_altitude so a raised
                # target (car roof, rubble) keeps clearance.
                hx, hy = self.hold_xy
                over = math.hypot(state["x"] - hx, state["y"] - hy) < 0.5 and math.hypot(*self._vel) < 0.3
                if "over" not in task:
                    self.target_altitude = max(self.target_altitude, 2.6)
                    if over:
                        task["over"] = t
                drop_alt = self.sar_cfg.get("min_altitude", 2.2)
                if "over" in task:
                    self.target_altitude = drop_alt
                    if state["altitude"] < drop_alt + 0.25 and "dropped" not in task:
                        task["dropped"] = t
                        self.event("payload_delivered", state, act.replace("deliver_", "item="), t)
                dec = self._depth_dec or {}
                if dec.get("front", 99) < 1.2:
                    self.event("respond_abort", state, f"obstacle {dec['front']:.1f} m ahead during delivery", t)
                    task["stage"] = "climb"
                elif ("dropped" in task and t - task["dropped"] > 1.5) or el > 20:
                    task["stage"] = "climb"
            else:
                self.set_leds(True, alternate=(act == "call_medic"), t=t)
                if el > 4.0:
                    self.set_leds(False)
                    task["stage"] = "climb"
        elif stage == "climb":
            self.target_altitude = self.cruise_altitude
            self.cam_tilt = self.sar_cfg.get("camera_tilt", 0.22)
            heading_ok = True
            if task.get("nav_yaw") is not None:
                # MARK31: face the street again before handing back to navigation. Resuming with the
                # inspection heading made navigation yaw back while the depth camera swept building
                # walls -> spurious "passed on the left/right" debris flags (dev cities 1-4, p7).
                self.target_yaw = task["nav_yaw"]
                task.setdefault("climb_t0", t)
                heading_ok = abs(wrap_angle(task["nav_yaw"] - state["yaw"])) < 0.3 or \
                    t - task["climb_t0"] > 8.0
            if state["altitude"] > self.cruise_altitude - 0.35 and heading_ok:
                return None
        if stage in ("descend", "side_move", "respond", "reacquire_move"):
            if self.sar_cfg.get("inspect_safe_moves", False):
                return self.safe_inspect_move(state, t, stage)
            return self.goto_position(state)
        return self.hold_position(state)

    # ---- inspection moves that respect the (forward-only) depth camera -----------------
    # Before MARK30 these stages were blind PD moves: side_move flew 3 m *backwards*, the
    # reacquire move flew back to the scan point, and descend could drift into a wall, all
    # without looking where the drone was going (crashes: city 15 old rep2, city 12 new rep2,
    # city 12 fine-tuned YOLO). Now: turn to face the direction of travel, translate only when
    # roughly facing it, stop short when the front depth is closer than inspect_guard_m, and
    # turn to the look direction once there.
    def safe_inspect_move(self, state, t, stage):
        task = self.task
        sc = self.sar_cfg
        guard = sc.get("inspect_guard_m", 1.2)
        hx, hy = self.hold_xy
        dx, dy = hx - state["x"], hy - state["y"]
        dist = math.hypot(dx, dy)
        front = (self._depth_dec or {}).get("front", 99.0)
        far = dist > sc.get("inspect_turn_dist_m", 1.0)
        task.setdefault("nav_yaw", self.target_yaw)          # street heading, restored in "climb"
        if far:
            self.target_yaw = math.atan2(dy, dx)            # look where we are going
        else:
            look = self.inspect_look_yaw(task, stage, state)
            if look is not None:
                self.target_yaw = look
        yaw_err = abs(wrap_angle(self.target_yaw - state["yaw"]))
        if front < guard and stage != "respond":           # respond has its own abort
            # Something is in the way: back away on depth alone (a GPS hold point can itself drift,
            # city 13 GPS run), then do the stage from wherever the drone ends up.
            if not task.get("backing"):
                task["backing"] = True
                task["move_stopped"] = task.get("move_stopped", 0) + 1
                self.event("inspect_stop", state,
                           f"{stage}: obstacle {front:.1f} m ahead, {dist:.1f} m short of target", t)
            self.hold_xy = (state["x"], state["y"])
            if stage == "side_move":
                task["side_xy"] = self.hold_xy
            task["turn_xy"] = None
            _, roll = self.hold_position(state)
            pitch = min(0.5, 0.25 + 0.5 * (guard - front))   # positive pitch = backwards
            return pitch, roll
        task["backing"] = False
        if far and yaw_err > sc.get("inspect_turn_tol", 0.35):
            if task.get("turn_xy") is None:
                task["turn_xy"] = (state["x"], state["y"])
            return self.hold_position_at(state, task["turn_xy"])          # turn on the spot
        task["turn_xy"] = None
        return self.goto_position(state)

    def inspect_look_yaw(self, task, stage, state):
        """Heading to hold at the end of a move (None = keep the current one)."""
        if stage == "side_move" and task.get("person_xy"):
            px, py = task["person_xy"]
            if math.hypot(px - state["x"], py - state["y"]) > 0.5:
                return math.atan2(py - state["y"], px - state["x"])
        if stage == "reacquire_move" and task.get("scan_yaw") is not None:
            return task["scan_yaw"]
        return None

    def inspect_yaw_ready(self, state):
        """True when not using safe moves, or the drone already faces its look heading."""
        if not self.sar_cfg.get("inspect_safe_moves", False):
            return True
        return abs(wrap_angle(self.target_yaw - state["yaw"])) < self.sar_cfg.get("inspect_look_tol", 0.15)

    TRIAGE = {"A": ("mobile", "deliver_water"), "B": ("injured", "call_medic"),
              "C": ("trapped", "call_extraction"), "D": ("stranded", "call_extraction")}

    def start_side_view(self, task, state, t):
        hx, hy = self.hold_xy
        task["person_xy"] = (hx, hy)
        back = 3.0
        yaw = state["yaw"]
        if task.get("nav_yaw") is not None:
            # MARK31: keep the pre-MARK30 side-view geometry (3 m back along the street heading). With
            # safe moves the drone turns toward the person while descending, and taking the side view
            # along that heading put it on the building side: more oblique views, injured -> trapped
            # 2 -> 7 on dev cities 1-5 (p7).
            yaw = task["nav_yaw"]
        task["side_xy"] = (hx - back * math.cos(yaw), hy - back * math.sin(yaw))
        side_alt = 2.6
        self.target_altitude = side_alt
        self.cam_tilt = math.atan2(side_alt - 0.5, back)     # aim the forward camera at the person
        self.hold_xy = task["side_xy"]
        task["stage"], task["t1"] = "side_move", t

    def finish_triage(self, task, state, t, probs):
        hx, hy = task["person_xy"]
        self.hold_xy = (hx, hy)
        self.cam_tilt = self.sar_cfg.get("camera_tilt", 0.22)
        if probs:
            letter = max(probs, key=probs.get)
            cond, action = self.TRIAGE[letter]
            conf = probs[letter]
            detail = "side view (bias-corrected): " + ", ".join(
                f"{self.TRIAGE[k][0]} {v:.2f}" for k, v in sorted(probs.items(), key=lambda kv: -kv[1]))
        else:
            cond, action, conf, detail = "injured", "call_medic", 0.0, "side view unavailable"
        f = self.flag("survivor", (hx, hy, state["altitude"]), action, t,
                      detail=f"{detail} [P(person)={task.get('p_low', 0):.2f}]",
                      condition=cond, confidence=round(conf, 3))
        f["image"] = self.save_frame(task.get("low_frame"), f"flag_{f['id']}_survivor")
        if task.get("side_frame") is not None:
            f["side_image"] = self.save_frame(task["side_frame"], f"flag_{f['id']}_side")
        if task.get("scan_image") is not None:
            f["scan_image"] = self.save_frame(task["scan_image"], f"flag_{f['id']}_scan")
        self.reward_tracker.record_people_found(action)
        if self.metrics:
            self.metrics.log_people_found(1)
        if self.sar_cfg.get("auto_respond", True):
            task["stage"], task["t1"], task["action"] = "respond", t, action
            self.target_altitude = self.sar_cfg.get("inspect_altitude", 4.0)
            self.event(action, state, "auto-response for flagged survivor", t)
        else:
            task["stage"] = "climb"
