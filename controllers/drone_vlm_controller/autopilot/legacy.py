"""Original single-course mode (disaster_course_1): operator commands, goal seeking, assist tasks."""

from autopilot.common import *  # noqa: F401,F403  (shared imports, constants, helpers)


class LegacyMixin:

    def poll_commands(self, now, state, t):
        # keyboard (3D view must have focus)
        key = self.keyboard.getKey()
        while key > 0:
            if key in KEY_COMMANDS and key != self._last_key:
                self.handle_command(KEY_COMMANDS[key], "keyboard", state, t)
            self._last_key = key
            key = self.keyboard.getKey()
        if key <= 0:
            self._last_key = -1
        # inbox file
        if now - self._last_inbox_check < 0.5:
            return
        self._last_inbox_check = now
        try:
            size = os.path.getsize(self.inbox_path)
            if size < self._inbox_offset:
                self._inbox_offset = 0
            if size > self._inbox_offset:
                with open(self.inbox_path, "r", encoding="utf-8") as f:
                    f.seek(self._inbox_offset)
                    chunk = f.read()
                    self._inbox_offset = f.tell()
                for line in chunk.splitlines():
                    line = line.strip()
                    if line and not line.startswith("#"):
                        self.handle_command(line, "inbox", state, t)
        except OSError:
            pass

    def handle_command(self, text, source, state, t):
        r = self.command_parser.parse(text)
        mode, p = r["mode"], r["params"]
        self.event("command", state, f"{source}: '{text}' -> {mode} {p}", t)
        if self.phase == "crashed" and p.get("task") != "report_status":
            self.event("command_rejected", state, "drone has crashed", t)
            return
        if self.phase == "landed" and mode == "assist" and p.get("task") not in (
                "report_status", "mark_location"):
            self.event("command_rejected", state, "drone is landed — send 'take off' first", t)
            return

        if mode == "assist":
            self.start_task(p, state, t)
            return
        self.task = None
        if mode == "navigate":
            self.manual_action = None
            self.mission_mode = "navigate"
            self.current_command = ""
            if p.get("return_home"):
                if self.sar:
                    self.sar.start_return()
                else:
                    self.returning_home = True
            elif "target_description" in p:
                self.returning_home = False
                self.goal_reached = False
            if self.phase == "at_goal":
                self.phase = "mission"
            self.hold_xy = None
        elif mode == "search_rescue":
            self.mission_mode = "search_rescue"
            self.manual_action = None
        elif mode == "command":
            ia = p.get("immediate_action")
            if p.get("needs_vlm_interpretation"):
                self.mission_mode = "command"
                self.current_command = text
                self.manual_action = None
            elif ia == "land":
                self.phase = "landing"
            elif ia == "takeoff":
                if self.phase in ("landed", "landing"):
                    self.phase, self._phase_t0 = "takeoff", t
            elif ia == "hover":
                self.manual_action, self.manual_until = "hover", float("inf")
            elif ia:
                self.manual_action, self.manual_until = ia, time.time() + 2.0
            if p.get("speed_change") == "increase":
                self.speed_factor = min(self.speed_factor * 1.3, 2.0)
            elif p.get("speed_change") == "decrease":
                self.speed_factor = max(self.speed_factor / 1.3, 0.4)

    def start_task(self, p, state, t):
        name = p["task"]
        if name == "mark_location":
            self.event("marker", state, "operator marked location", t)
            self.reward_tracker.record_action("command_mark", name, self.reward_tracker.command_success_reward)
            return
        if name == "report_status":
            dist = math.dist((state["x"], state["y"]), self.active_goal())
            lat = self._vlm_lat_sum / self._vlm_calls if self._vlm_calls else 0.0
            self.event("status", state,
                       f"phase={self.phase} mode={self.mission_mode} alt={state['altitude']:.2f}m "
                       f"dist_to_goal={dist:.2f}m camera_fps={self.camera_fps:.1f} "
                       f"rtf={self.rtf:.2f} vlm_calls={self._vlm_calls} avg_vlm={lat:.2f}s", t)
            return
        self.task = {"name": name, "t0": t, "stage": "start", "item": p.get("item", ""),
                     "yaw0": state["yaw"], "alt0": self.target_altitude}
        self.hold_xy = (state["x"], state["y"])
        self.manual_action = None
        if name == "request_extraction":
            self.event("extraction_requested", state, "hovering with beacon; sitrep queued", t)
            self._pending_sitrep = "extraction requested: is there a safe landing zone for a helicopter?"
        elif name == "request_medic":
            self.event("medic_requested", state, "hovering with beacon; sitrep queued", t)
            self._pending_sitrep = "medic requested: how many injured people and what access route?"
        elif name == "survey_damage":
            self._pending_sitrep = "damage assessment of structures and hazards in view"
        elif name == "deliver_payload":
            self.event("delivery_started", state, f"item={self.task['item']}", t)

    def run_task(self, state, t):
        """Returns (pitch_dist, roll_dist) while a task runs, or None when finished."""
        task, name = self.task, self.task["name"]
        el = t - task["t0"]
        if name in ("request_extraction", "request_medic", "survey_damage"):
            dur = self.assist_cfg.get("hover_seconds", 5.0)
            self.set_leds(True, alternate=(name == "request_medic"), t=t)
            if el >= dur:
                self.set_leds(False)
                self.reward_tracker.record_action("command_" + name, name,
                                                  self.reward_tracker.command_success_reward)
                return None
            return self.hold_position(state)
        if name == "deliver_payload":
            drop_alt = self.assist_cfg.get("drop_altitude", 0.6)
            if task["stage"] == "start":
                self.target_altitude = drop_alt
                if state["altitude"] < drop_alt + 0.15 or el > 8.0:
                    task["stage"], task["t1"] = "release", t
                    self.event("payload_delivered", state, f"item={task['item']}", t)
                    self.reward_tracker.record_action("command_deliver", task["item"],
                                                      self.reward_tracker.command_success_reward)
            elif task["stage"] == "release":
                self.set_leds(True, t=t)
                if t - task["t1"] >= self.assist_cfg.get("drop_hold_seconds", 2.0):
                    task["stage"] = "climb"
                    self.set_leds(False)
                    self.target_altitude = self.cruise_altitude
            elif task["stage"] == "climb":
                if state["altitude"] > self.cruise_altitude - 0.2:
                    return None
            return self.hold_position(state)
        if name == "orbit_and_scan":
            dur = self.assist_cfg.get("orbit_seconds", 10.0)
            self.target_yaw = task["yaw0"] + 2 * math.pi * min(el / dur, 1.0)
            if el >= dur + 1.0:
                self.event("orbit_complete", state, "", t)
                return None
            return self.hold_position(state)
        return None

    def active_goal(self):
        return self.home if self.returning_home else self.goal

    def cv_action(self):
        cv = self._last_cv
        if not cv["is_blocked"]:
            return "forward"
        d = self.cv_detector.suggest_safe_direction(cv)
        return {"forward": "forward", "left": "left", "right": "right", "up": "up"}.get(d, "hover")

    def decide(self, state, now, t):
        """Return (pitch_dist, roll_dist, yaw_dist)."""
        if self.task:
            out = self.run_task(state, t)
            if out is not None:
                yaw_dist, _ = self.yaw_toward(state)
                return out[0], out[1], yaw_dist
            self.task = None
            self.hold_xy = None
            self.target_altitude = self.cruise_altitude

        if self.manual_action and now < self.manual_until:
            out = self.action_to_disturbance(self.manual_action)
            if out is None:
                out = self.hold_position(state)
            else:
                self.hold_xy = None
            yaw_dist, _ = self.yaw_toward(state)
            return out[0], out[1], yaw_dist
        self.manual_action = None

        # head toward the active goal
        gx, gy = self.active_goal()
        dx, dy = gx - state["x"], gy - state["y"]
        dist = math.hypot(dx, dy)
        if dist < self.goal_radius:
            if self.returning_home:
                self.event("home_reached", state, "landing", t)
                self.returning_home = False
                self.phase = "landing"
            elif not self.goal_reached:
                self.goal_reached = True
                self.reward_tracker.record_action("mission", "goal", self.reward_tracker.mission_complete_reward)
                self.event("goal_reached", state, f"in {t:.1f}s sim time", t)
                self.phase = "at_goal"
                self.hold_xy = (gx, gy)
            pd, rd = self.hold_position(state)
            return pd, rd, 0.0
        self.target_yaw = math.atan2(dy, dx)
        yaw_dist, yaw_err = self.yaw_toward(state)

        vlm = self.fresh_vlm(now)
        action = None
        if vlm is not None:
            action = (vlm.get("action") or vlm.get("immediate_action")
                      or vlm.get("recommended_action") or "hover")
            if action in ("circle",) and not self.task:
                self.start_task({"task": "orbit_and_scan"}, state, t)
            if action == "mark_location":
                self.event("marker", state, "VLM marked survivor location", t)
                action = "hover"
            # safety: the fast CV stream overrides a VLM "go" if the path is now blocked
            if action in ("proceed", "forward", "approach") and self._last_cv["is_blocked"]:
                action = self.cv_action()
            if action in ("avoid", "mark_location"):
                action = self.cv_action()
        if action is None:
            action = self.cv_action()
        # don't charge forward while still turning toward the goal
        if action in ("proceed", "forward", "approach") and abs(yaw_err) > 0.6:
            action = "hover"
        if action not in ("climb", "up") and self.target_altitude > self.cruise_altitude:
            self.target_altitude = max(self.cruise_altitude, self.target_altitude - 0.005)
        self._last_action = action
        out = self.action_to_disturbance(action)
        if out is None:
            out = self.hold_position(state)      # brake instead of drifting
        else:
            self.hold_xy = None
        return out[0], out[1], yaw_dist
