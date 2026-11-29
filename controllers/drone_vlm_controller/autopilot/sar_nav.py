"""Search-and-rescue flight decisions: street route, depth avoidance, lanes, stuck recovery, report."""

from autopilot.common import *  # noqa: F401,F403  (shared imports, constants, helpers)


class SARNavMixin:

    def decide_sar(self, state, now, t):
        sc = self.sar_cfg
        if self.task:
            out = self.run_inspect(state, t) if self.task["name"] == "inspect" else self.run_task(state, t)
            if out is not None:
                yaw_dist, _ = self.yaw_toward(state)
                return out[0], out[1], yaw_dist
            self.task = None
            self.hold_xy = None
            self.target_altitude = self.cruise_altitude
            if sc.get("inspect_safe_moves", False):
                # MARK32: the avoidance filter state built up during the inspection (low, close to
                # walls) must not carry over into navigation: it produced bursts of "passed on the
                # left/right" debris flags right after inspections (dev p7/p7b).
                self._man_filter.reset()
                self._nav_resume_t = t

        if not self.sar.returning and self._sar_t0 is not None and \
                t - self._sar_t0 > sc.get("mission_time_limit_s", 1200):
            self.sar.start_return()
            self.event("time_limit", state, "returning to base", t)

        tgt = self.sar.target()
        if self.sar.complete or tgt is None:
            if self.sar.returning or self.sar.complete:
                self.event("mission_complete", state, "back at base - landing", t)
                self.phase = "landing"
            pd, rd = self.hold_position(state)
            return pd, rd, 0.0

        dx, dy = tgt[0] - state["x"], tgt[1] - state["y"]
        dist = math.hypot(dx, dy)
        if dist < sc.get("arrive_radius", 1.8):
            was = self.sar.current
            self.sar.arrived(state["yaw"])
            self._blocked_since = None
            self._side_tries = 0
            self._lat_offset = 0.0
            self._alt_hold_from = None
            if self.sar.current != was:
                cov = self.sar.coverage()
                self.event("intersection", state, f"{self.sar.current} streets {cov[0]}/{cov[1]}", t)
            tgt = self.sar.target()
            if tgt is None:
                pd, rd = self.hold_position(state)
                return pd, rd, 0.0
            dx, dy = tgt[0] - state["x"], tgt[1] - state["y"]
            dist = math.hypot(dx, dy)

        self.target_yaw = math.atan2(dy, dx)
        yaw_dist, yaw_err = self.yaw_toward(state)
        if abs(yaw_err) > 0.5:                       # turning at an intersection
            pd, rd = self.hold_position(state)
            return pd, rd, yaw_dist
        self.hold_xy = None

        min_alt = sc.get("min_altitude", 2.2)
        max_alt = self.sar.max_alt - 0.3
        d = self._depth
        dec = self._depth_dec or {"blocked": False, "maneuver": "none", "front": 99}
        fwd = sc.get("forward_pitch", -1.4) * self.speed_factor
        pitch, roll = 0.0, 0.0

        # ── lateral position from the street map: stay on the centre line (+ offset) ──
        cn = self.sar.current
        tn = self.sar.target_node()
        lat_err_cmd = None
        if tn and tn != cn:
            (ax, ay), (bx, by) = self.sar.xy(cn), self.sar.xy(tn)
            L = math.hypot(bx - ax, by - ay) or 1.0
            ux, uy = (bx - ax) / L, (by - ay) / L            # street direction
            left_of_line = -(state["x"] - ax) * uy + (state["y"] - ay) * ux
            half = self.sar.street_w / 2 - 1.1
            if now > self._offset_until:
                self._lat_offset *= 0.995                       # drift back to the centre
            desired = clamp(self._lat_offset, -half, half)
            v_left = -self._vel[0] * uy + self._vel[1] * ux
            # convert world "left of line" error into body roll (drone faces along the street)
            lat_err_cmd = clamp(0.5 * (desired - left_of_line) - 0.9 * v_left, -0.45, 0.45)

        # ── stuck watchdog: no progress toward the target -> back off and try the other side ──
        if self._prog_ref is None or self._prog_ref[2] != tn:
            self._prog_ref = (t, dist, tn)
        elif t - self._prog_ref[0] > 15.0:
            if self._prog_ref[1] - dist < 1.0:
                self._stuck_count += 1
                self.event("stuck", state, f"no progress toward {tn} (attempt {self._stuck_count})", t)
                if self._stuck_count >= 3 and not self.sar.returning:
                    f = self.sar.mark_blocked("no progress after 3 attempts", self.pos(state), soft=True)
                    if f:
                        self.flag_announce(f)
                    self._stuck_count = 0
                else:
                    self._recover_until = now + 3.0
                    self._lat_offset = -self._lat_offset if abs(self._lat_offset) > 0.5 else \
                        (2.0 if (d and d["left"] > d["right"]) else -2.0)
                    self._offset_until = now + 10.0
            else:
                self._stuck_count = 0
            self._prog_ref = (t, dist, tn)
        if now < self._recover_until:
            return -fwd * 0.5, (lat_err_cmd or 0.0), yaw_dist        # back away
        if dec["blocked"]:
            m = dec["maneuver"]
            if self._blocked_since is None:
                self._blocked_since = t
            ahead = self.ahead_pos(self.pos(state), state["yaw"], dec["front"] + 0.3)
            if m in ("descend", "climb"):
                if m == "descend":
                    self.target_altitude = max(min_alt, state["altitude"] - 1.8)
                else:
                    self.target_altitude = min(max_alt, state["altitude"] + 1.8)
                # stay at this height until well past the obstacle (not on a timer)
                self._alt_hold_from = (state["x"], state["y"])
                self._alt_hold_dist = dec["front"] + 3.0
                self._alt_hold_until = now + 40.0
                self.queue_partial("beam", ahead, f"passed {'under' if m == 'descend' else 'over'}")
            elif m in ("left", "right"):
                self.queue_partial("debris", ahead, f"passed on the {m}")
                self._lat_offset = 2.2 if m == "left" else -2.2
                self._offset_until = now + 8.0
                roll = lat_err_cmd if lat_err_cmd is not None else (0.5 if m == "left" else -0.5)
                pitch = fwd * 0.15
            if dec["front"] < sc.get("retreat_distance", 1.2):
                pitch = -fwd * 0.4          # too close for any manoeuvre: back off first, never drift in
            # only a dead stop counts toward "street blocked"; side-steps and altitude changes don't
            if m != "stop":
                self._blocked_since = None
            elif t - self._blocked_since > sc.get("blocked_timeout_s", 7.0):
                self._blocked_since = None
                if self._side_tries < 2:
                    # try the left lane, then the right lane, before giving up
                    self._side_tries += 1
                    self._lat_offset = 2.3 if self._side_tries == 1 else -2.3
                    self._offset_until = now + 12.0
                    self._recover_until = now + 1.5
                    self.event("lane_change", state, f"blocked ahead, trying "
                               f"{'left' if self._side_tries == 1 else 'right'} lane", t)
                elif not self.sar.returning or self._side_tries >= 2:
                    f = self.sar.mark_blocked(f"depth: obstacle {dec['front']:.1f} m ahead in both lanes",
                                              self.pos(state))
                    if f:
                        self.flag_announce(f)
                        if self._fwd_frame is not None and self.uses_vlm:
                            self._pending_blocker = (self._fwd_frame.copy(), ahead)
                    self._side_tries = 0
        else:
            self._blocked_since = None
            slow = clamp((dec["front"] - 3.0) / 5.0, 0.35, 1.0)
            pitch = fwd * slow
            if lat_err_cmd is not None:
                roll = lat_err_cmd
            elif d and dist > 6 and min(d["left"], d["right"]) < 9:
                roll = clamp(0.08 * (d["left"] - d["right"]), -0.3, 0.3)
            holding = (self._alt_hold_from is not None and now < self._alt_hold_until and
                       math.hypot(state["x"] - self._alt_hold_from[0],
                                  state["y"] - self._alt_hold_from[1]) < self._alt_hold_dist)
            if not holding and abs(self.target_altitude - self.cruise_altitude) > 0.05:
                self.target_altitude += clamp(self.cruise_altitude - self.target_altitude, -0.01, 0.01)
        return pitch, roll, yaw_dist

    def finish_sar(self, t, advance=False):
        if not self.sar or self._report_written:
            return
        self._report_written = True
        fps = sum(self._fps_samples) / len(self._fps_samples) if self._fps_samples else 0.0
        extra = {
            "mission_time_s": round(t - (self._sar_t0 or 0), 1),
            "vlm_calls": self._vlm_calls,
            "avg_vlm_latency_s": round(self._vlm_lat_sum / self._vlm_calls, 2) if self._vlm_calls else 0,
            "avg_camera_fps": round(fps, 1),
            "crashed": self.crashed,
            "mode": self.run_args["mode"],
            "seed": self.run_args["seed"],
            "tag": self.run_args["tag"],
            "latency_s": self.run_args["latency"],
            "version": VERSION,
            # NOT "flags": that key holds the list of detected flags in the report
            "config_flags": kv_text(self.run_args.get("flags")),
            "env": kv_text(self.run_args.get("env")),
        }
        jp, mp = self.sar.write_report(os.path.join(PROJECT_ROOT, "evaluation", "logs"), extra)
        self._report_path = jp
        if getattr(self, "_recording", False):
            self._rec_stop_at = t + 6.0             # keep the final board on screen for a few seconds
        logger.info(f"SAR report written: {mp}")
        s = self.sar.score()
        logger.info(f"SAR SCORE: survivors {s['survivors_found']}/{s['survivors_total']} "
                    f"(correct action {s['correct_actions']}), false alarms {s['false_positive_flags']}, "
                    f"hazards {s['hazards_flagged_correct_type']}/{s['hazards_total']}, blocked streets "
                    f"{s['blocked_streets_detected']}/{s['blocked_streets_total']}")

    # ── benchmark queue: chain to the next run without human help ─────────────
    def advance_queue(self):
        q = self.run_args.get("queue")
        if not q or not hasattr(self.robot, "worldLoad"):
            return
        path = q if os.path.isabs(q) else os.path.join(PROJECT_ROOT, q)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            logger.error(f"Benchmark queue unreadable ({e}); stopping here")
            return
        ra = self.run_args
        key = (ra["seed"], ra["mode"], ra["tag"], float(ra["latency"]), kv_text(ra.get("flags")), kv_text(ra.get("env")))
        pending = data.get("runs", [])
        for i, r in enumerate(pending):
            if (int(r["seed"]), r.get("mode", "full"), r.get("tag", ""), float(r.get("latency", 0)),
                    kv_text(parse_kv(r.get("flags", ""))), kv_text(parse_kv(r.get("env", "")))) == key:
                pending.pop(i)
                break
        data.setdefault("done", []).append({
            "seed": ra["seed"], "mode": ra["mode"], "tag": ra["tag"], "latency": ra["latency"],
            "report": (os.path.relpath(self._report_path, PROJECT_ROOT)
                       if getattr(self, "_report_path", "") else ""),
            "crashed": self.crashed, "error": getattr(self, "_run_error", ""),
            "flags": kv_text(ra.get("flags")), "env": kv_text(ra.get("env")),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        data["runs"] = pending
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        if not pending:
            logger.info("Benchmark queue complete - pausing the simulation.")
            self.robot.simulationSetMode(self.robot.SIMULATION_MODE_PAUSE)
            return
        nxt = pending[0]
        if "world" in nxt:
            # a plain world (e.g. the offline GPU job runner) ends the chain: record and load it
            pending.pop(0)
            data.setdefault("done", []).append(dict(nxt, launched=time.strftime("%Y-%m-%d %H:%M:%S")))
            data["runs"] = pending
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            if self.vlm:
                self.vlm.stop()
            logger.info(f"Next queued world: {nxt['world']}")
            self.robot.worldLoad(os.path.join(PROJECT_ROOT, nxt["world"]))
            return
        sys.path.insert(0, os.path.join(PROJECT_ROOT, "tools"))
        import generate_city_world as gen
        wbt, _, _ = gen.generate(int(nxt["seed"]), os.path.join(PROJECT_ROOT, "worlds"),
                                 nxt.get("mode", "full"), nxt.get("tag", ""), q, float(nxt.get("latency", 0)),
                                 bool(nxt.get("collect", False)), nxt.get("flags", ""), nxt.get("env", ""))
        logger.info(f"Next queued run: seed {nxt['seed']} mode {nxt.get('mode', 'full')} -> {wbt} "
                    f"({len(pending)} left)")
        if self.vlm:
            self.vlm.stop()             # free the GPU before the next world starts its own worker
        self.robot.worldLoad(wbt)
