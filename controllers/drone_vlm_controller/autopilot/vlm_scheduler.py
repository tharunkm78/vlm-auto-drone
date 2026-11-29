"""Which VLM request to send next, and routing of finished results."""

from autopilot.common import *  # noqa: F401,F403  (shared imports, constants, helpers)


class VLMSchedulerMixin:

    def poll_vlm(self, now, state, t):
        if not self.vlm:
            return
        for tag, res in self.vlm.poll():
            meta = res.get("_meta", {})
            self._vlm_calls += 1
            self._vlm_lat_sum += meta.get("latency", 0.0)
            if self.metrics:
                self.metrics.log_vlm_call(res)
            if getattr(self, "board", None):
                self.board.note_vlm(tag, res)
            if tag == "scan":
                if self.run_args["mode"] == "yolo":
                    self.handle_scan_detector(res, state, t)
                else:
                    self.handle_scan(res, state, t)
                continue
            if tag == "haz":
                self.handle_hazard_choice(res, state, t)
                continue
            if tag == "haz_locate":
                self.handle_hazard_locate(res, state, t)
                continue
            if tag == "blocker":
                self.handle_blocker(res, state, t)
                continue
            if tag == "partial":
                self.handle_partial(res, state, t)
                continue
            if tag == "flood":
                self.handle_flood(res, state, t)
                continue
            if tag == "locate":
                if self.task and self.task.get("stage") == "relocate":
                    self._inspect_result = res
                else:
                    self.handle_locate(res, state, t)
                continue
            if tag.startswith("low_"):
                self._inspect_result = res
                continue
            if tag == "sar":
                self.handle_sar_result(res, state, t)
                continue
            if tag.startswith("sitrep"):
                detail = json.dumps({k: v for k, v in res.items() if k != "_meta"})
                self.event("sitrep", state, f"{tag.split(':', 1)[-1]} | {detail}", t)
                continue
            self._vlm_last = res
            self._vlm_last_time = now
            people = res.get("people_detected") or []
            if people and t - self._last_survivor_log > 3.0:
                self._last_survivor_log = t
                self.reward_tracker.record_people_found(res.get("recommended_action", "hover"))
                if self.metrics:
                    self.metrics.log_people_found(len(people))
                self.event("survivor_spotted", state, json.dumps(people), t)
            action = res.get("action") or res.get("immediate_action") or res.get("recommended_action")
            logger.info(f"VLM {meta.get('latency', 0):.2f}s | mode={meta.get('mode')} "
                        f"action={action} conf={res.get('confidence', 0)}")

    def build_composite(self, fwd_bgr, down_bgr):
        f = cv2.resize(fwd_bgr, (320, 192), interpolation=cv2.INTER_AREA)
        d = cv2.resize(down_bgr, (256, 192), interpolation=cv2.INTER_AREA)
        for img, label in ((f, "FORWARD"), (d, "DOWN")):
            cv2.putText(img, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(img, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        bar = np.full((192, 4, 3), 255, np.uint8)
        return cv2.cvtColor(np.hstack([f, bar, d]), cv2.COLOR_BGR2RGB)

    def maybe_submit_vlm(self, now, frame_bgr):
        if not self.vlm or self.vlm.state != "ready" or self.vlm.busy:
            return
        if self.sar is not None and self.run_args["mode"] == "yolo":
            self.schedule_detector(frame_bgr)
            return
        if self.sar is not None:
            pos = self._last_pos
            if self._pending_side:
                if self.vlm.submit("low_triage", cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                                   "triage", ""):
                    self._pending_side = False
                    if self.task is not None:
                        self.task["side_frame"] = frame_bgr.copy()
                return
            if self._pending_blocker is not None:
                fr, hp = self._pending_blocker
                if self.vlm.submit("blocker", cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), "blocker", ""):
                    self._blocker_ctx = self._pending_blocker
                    self._pending_blocker = None
                return
            if self._pending_partial is not None:
                fr = self._pending_partial[0]
                if self.vlm.submit("partial", cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), "blocker", ""):
                    self._partial_ctx = self._pending_partial
                    self._pending_partial = None
                return
            if self._pending_haz_locate is not None:
                fr, kind = self._pending_haz_locate[0], self._pending_haz_locate[1]
                if self.vlm.submit("haz_locate", cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), "locate",
                                   LOCATE_OBJECT.get(kind, kind)):
                    self._haz_locate_ctx = self._pending_haz_locate
                    self._pending_haz_locate = None
                return
            if self._pending_crop is not None:
                if self.vlm.submit("low_crop", cv2.cvtColor(self._pending_crop, cv2.COLOR_BGR2RGB),
                                   self.close_look_mode(), ""):
                    self._pending_crop = None
                return
            if self._pending_reacq and self._down_frame is not None:
                if self.vlm.submit("low_reacq", cv2.cvtColor(self._down_frame, cv2.COLOR_BGR2RGB), "locate", ""):
                    self._pending_reacq = False
                    self._reacq_frame = self._down_frame.copy()
                    self._reacq_pose = (self._last_pos, self._last_yaw)
                return
            if self._pending_relocate and self._down_frame is not None:
                # full mode: tile P(person) on the frame that was just judged (pose known);
                # vlm_text baseline keeps the grounding-box relocate
                tiles = self.run_args["mode"] in ("full", "probe")
                frame = self._inspect_frame if (tiles and self._inspect_frame is not None) else self._down_frame
                if self.vlm.submit("low_tiles" if tiles else "locate", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                   "pyes_tiles" if tiles else "locate", ""):
                    self._pending_relocate = False
                    if not tiles:
                        self._inspect_frame = self._down_frame.copy()
                        self._inspect_pose = (self._last_pos, self._last_yaw)
                return
            if self._pending_locate is not None:
                frame = self._pending_locate[0]
                if self.vlm.submit("locate", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "locate", ""):
                    self._locate_ctx = self._pending_locate
                    self._pending_locate = None
                return
            if self._pending_inspect and self._down_frame is not None:
                rgb = cv2.cvtColor(self._down_frame, cv2.COLOR_BGR2RGB)
                mode = self._pending_inspect
                if self.vlm.submit("low_" + mode, rgb, self.close_look_mode() if mode == "pyes" else mode, ""):
                    self._pending_inspect = False
                    self._inflight_pos = pos
                    self._inspect_frame = self._down_frame.copy()
                    self._inspect_pose = (self._last_pos, self._last_yaw)
                return
            # alternate: forward+down composite (navigation/hazards) and a down-camera scan
            if self._next_is_scan and self._down_frame is not None and self.task is None \
                    and self.phase == "mission":
                frame = self._down_frame.copy()
                if self._scans_left == 1 and not self._flood_done:
                    if self.vlm.submit("flood", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "pyes_flood", ""):
                        self._flood_done = True
                        self._flood_ctx = (frame, pos, self._last_yaw)
                    return
                if self.vlm.submit("scan", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "pyes", ""):
                    self._scans_left -= 1
                    self._next_is_scan = self._scans_left > 0
                    self._scan_ctx = (frame, pos, self._last_yaw)
                return
            # forward-camera hazard check (multiple choice), then N down-camera scans
            if not self._busy_task() and self.phase == "mission":
                self._sar_submits = getattr(self, "_sar_submits", 0) + 1
                if self._sar_submits % 25 == 1:      # sample what the model sees
                    self.save_frame(frame_bgr, f"view_fwd_{self._sar_submits:04d}")
                if self.vlm.submit("haz", cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), "hazard", ""):
                    self._haz_ctx = (frame_bgr.copy(), pos, self._last_yaw, self.cam_tilt)
                    self._last_submit = now
                    self._next_is_scan = True
                    self._flood_done = False
                    self._scans_left = int(self.sar_cfg.get("scans_per_nav_call", 4))
            return
        side = self.config["vlm"]["inference"]["image_size"]
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (side, side), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB)
        self._last_frame_rgb = rgb
        if self._pending_sitrep is not None:
            context = self._pending_sitrep
            if self.vlm.submit(f"sitrep:{context}", rgb, "sitrep", context):
                self._pending_sitrep = None
            return
        due = now - self._last_submit >= self._vlm_interval
        urgent = self._vlm_on_obstacle and self._last_cv["is_blocked"]
        if due or urgent:
            mode = self.mission_mode
            if self.task and self.task["name"] == "orbit_and_scan":
                mode = "search_rescue"
            if self.vlm.submit("nav", rgb, mode, self.current_command):
                self._last_submit = now

    def fresh_vlm(self, now):
        if self._vlm_last is None or now - self._vlm_last_time > self._vlm_hold:
            return None
        meta = self._vlm_last.get("_meta", {})
        if meta.get("invalid_output") or meta.get("error"):
            return None
        if float(self._vlm_last.get("confidence", 0) or 0) < self._conf_threshold:
            return None
        return self._vlm_last

    def save_frame(self, bgr, name):
        """Save the image behind a decision so it can be reviewed later."""
        if bgr is None:
            return ""
        if self._frames_dir is None:
            self._frames_dir = os.path.join(PROJECT_ROOT, "evaluation", "logs", "frames",
                                            f"{self.sar.name}_{time.strftime('%Y%m%d_%H%M%S')}")
            os.makedirs(self._frames_dir, exist_ok=True)
        path = os.path.join(self._frames_dir, name + ".jpg")
        cv2.imwrite(path, bgr)
        return os.path.relpath(path, os.path.join(PROJECT_ROOT, "evaluation", "logs"))

    # ── yolo baseline: the detector replaces scan + locate + confirm; no VLM semantics ──
    def schedule_detector(self, frame_bgr):
        pos = self._last_pos
        if self._pending_inspect and self._down_frame is not None:
            if self.vlm.submit("low_detect", cv2.cvtColor(self._down_frame, cv2.COLOR_BGR2RGB), "detect", ""):
                self._pending_inspect = False
                self._inspect_frame = self._down_frame.copy()
            return
        if self._down_frame is not None and self.task is None and self.phase == "mission":
            frame = self._down_frame.copy()
            if self.vlm.submit("scan", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "detect", ""):
                self._scan_ctx = (frame, pos, self._last_yaw)

    def close_look_mode(self):
        """Probe mode is a hybrid: the probe was trained on 5 m cruise frames, so it scores the scan;
        the 4 m close look and zoomed crops (outside its training distribution - real people scored
        0.6-0.7 there) keep the zero-shot readout."""
        return "pyes_zs" if self.run_args["mode"] == "probe" else "pyes"

    def apply_probe_thresholds(self):
        """Operating points chosen on dev cities (tools/train_flight_probes.py), not hand-tuned."""
        import json as _json
        import numpy as _np
        z = _np.load(os.path.join(PROJECT_ROOT, "config", "probes", "flight_probes.npz"), allow_pickle=False)
        meta = _json.loads(str(z["meta"]))
        p = meta["person"]
        self.sar_cfg = dict(self.sar_cfg)
        self.sar_cfg["scan_threshold"] = p["scan_threshold"]
        # close look stays zero-shot -> zero-shot confirm rule; only the scan-evidence term of the
        # combined rule changes units: probe threshold with the same dev-city recall as zero-shot 0.15
        self.sar_cfg["combo_scan"] = p.get("combo_scan_matched", 0.92)
        logger.info(f"Probe (hybrid): scan threshold {p['scan_threshold']:.3f} on the probe, combined-rule "
                    f"scan term {self.sar_cfg['combo_scan']:.3f}; close look + hazards stay zero-shot")

