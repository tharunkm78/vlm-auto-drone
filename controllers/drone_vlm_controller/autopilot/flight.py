"""Flight control: sensors, stabiliser, position hold, LEDs, perf meter."""

from autopilot.common import *  # noqa: F401,F403  (shared imports, constants, helpers)


class FlightMixin:

    def get_state(self) -> dict:
        roll, pitch, yaw = self.imu.getRollPitchYaw()
        gx, gy, gz = self.gyro.getValues()
        x, y, z = self.gps.getValues()
        dt = self.timestep / 1000.0
        # velocity from the true position change (a real drone gets velocity from GPS Doppler / IMU
        # fusion, not by differencing noisy fixes)
        if self._prev_xy is not None:
            vx, vy = (x - self._prev_xy[0]) / dt, (y - self._prev_xy[1]) / dt
            self._vel = (0.8 * self._vel[0] + 0.2 * vx, 0.8 * self._vel[1] + 0.2 * vy)
        self._prev_xy = (x, y)
        if getattr(self, "_gps_rng", None) is not None:
            # robustness test: consumer-GPS-like drifting position error (Gauss-Markov, tau 30 s,
            # sigma from --env gps=), updated at 5 Hz like a real receiver, applied to position only.
            # v1 added it every 8 ms step *before* differencing -> ~4 m/s fake velocity noise -> crashes.
            self._gps_t = getattr(self, "_gps_t", 0.0) + dt
            if self._gps_t >= 0.2:
                sigma, tau, step = float(self.run_args["env"]["gps"]), 30.0, self._gps_t
                self._gps_t = 0.0
                a = math.exp(-step / tau)
                for i in (0, 1):
                    self._gps_bias[i] = a * self._gps_bias[i] + sigma * math.sqrt(1 - a * a) * self._gps_rng.gauss(0, 1)
            x, y = x + self._gps_bias[0], y + self._gps_bias[1]
        return {"roll": roll, "pitch": pitch, "yaw": yaw, "gyro_x": gx, "gyro_y": gy,
                "gyro_z": gz, "x": x, "y": y, "altitude": z}

    def get_camera_frame(self):
        raw = self.camera.getImage()
        if raw is None:
            return None
        img = np.frombuffer(raw, dtype=np.uint8).reshape((self.camera_height, self.camera_width, 4))
        return img[:, :, :3].copy()   # BGRA -> BGR

    def motors_off(self):
        for m in self.motors:
            m.setVelocity(0.0)

    def fly(self, state, pitch_dist=0.0, roll_dist=0.0, yaw_dist=0.0):
        """Stabilize and apply movement disturbances (Webots reference law)."""
        roll_input = K_ROLL_P * clamp(state["roll"], -1.0, 1.0) + state["gyro_x"] + roll_dist
        # attitude guard: if the drone is tilting far more than normal flight (<0.2 rad),
        # drop all movement commands and let the stabiliser level it first
        if abs(state["roll"]) > 0.5 or abs(state["pitch"]) > 0.5:
            pitch_dist, roll_dist = 0.0, 0.0
            self._pd, self._rd = 0.0, 0.0
            if not getattr(self, "_guard_active", False):
                self._guard_active = True
                logger.warning(f"Attitude guard: roll {state['roll']:.2f} pitch {state['pitch']:.2f} - levelling")
                if self.metrics and self.sar:
                    self.metrics.log_event("attitude_guard", self.pos(state),
                                           f"roll {state['roll']:.2f} pitch {state['pitch']:.2f}",
                                           self.robot.getTime())
                self.dump_blackbox(self.robot.getTime(), "guard")
        else:
            self._guard_active = False
        # rate-limit movement commands so brake/turn transitions can't flip the drone
        max_d = 2.5 * self.timestep / 1000.0          # disturbance units per step
        pitch_dist = clamp(pitch_dist, self._pd - max_d, self._pd + max_d)
        roll_dist = clamp(roll_dist, self._rd - max_d, self._rd + max_d)
        self._pd, self._rd = pitch_dist, roll_dist
        pitch_input = K_PITCH_P * clamp(state["pitch"], -1.0, 1.0) + state["gyro_y"] + pitch_dist
        yaw_input = yaw_dist
        diff = clamp(self.target_altitude - state["altitude"] + K_VERTICAL_OFFSET, -1.0, 1.0)
        vertical_input = K_VERTICAL_P * diff ** 3

        fl = K_VERTICAL_THRUST + vertical_input - roll_input + pitch_input - yaw_input
        fr = K_VERTICAL_THRUST + vertical_input + roll_input + pitch_input + yaw_input
        rl = K_VERTICAL_THRUST + vertical_input - roll_input - pitch_input + yaw_input
        rr = K_VERTICAL_THRUST + vertical_input + roll_input - pitch_input - yaw_input
        self.motors[0].setVelocity(fl)
        self.motors[1].setVelocity(-fr)
        self.motors[2].setVelocity(-rl)
        self.motors[3].setVelocity(rr)

        # keep the camera level so CV/VLM see a steady image
        self.cam_roll_motor.setPosition(-0.115 * state["gyro_x"])
        self.cam_pitch_motor.setPosition(self.cam_tilt - 0.1 * state["gyro_y"])

    def yaw_toward(self, state):
        err = wrap_angle(self.target_yaw - state["yaw"])
        lim = self.ctrl_cfg.get("max_yaw_rate", 1.3)
        return clamp(self.ctrl_cfg.get("kp_yaw", 1.5) * err, -lim, lim), err

    def hold_position(self, state):
        """PD position hold around self.hold_xy -> (pitch_dist, roll_dist)."""
        if self.hold_xy is None:
            self.hold_xy = (state["x"], state["y"])
        ex, ey = self.hold_xy[0] - state["x"], self.hold_xy[1] - state["y"]
        c, s_ = math.cos(state["yaw"]), math.sin(state["yaw"])
        e_fwd, e_left = ex * c + ey * s_, -ex * s_ + ey * c
        v_fwd = self._vel[0] * c + self._vel[1] * s_
        v_left = -self._vel[0] * s_ + self._vel[1] * c
        kp, kd = 0.6, 1.0
        pitch = -clamp(kp * e_fwd - kd * v_fwd, -0.7, 0.7)   # negative pitch = forward
        roll = clamp(kp * e_left - kd * v_left, -0.45, 0.45) # positive roll = left
        return pitch, roll

    def hold_position_at(self, state, xy):
        """hold_position around xy without changing self.hold_xy."""
        saved, self.hold_xy = self.hold_xy, xy
        try:
            return self.hold_position(state)
        finally:
            self.hold_xy = saved

    def goto_position(self, state):
        """Firmer PD move to self.hold_xy (used to get over a located person)."""
        ex, ey = self.hold_xy[0] - state["x"], self.hold_xy[1] - state["y"]
        c, s_ = math.cos(state["yaw"]), math.sin(state["yaw"])
        e_fwd, e_left = ex * c + ey * s_, -ex * s_ + ey * c
        v_fwd = self._vel[0] * c + self._vel[1] * s_
        v_left = -self._vel[0] * s_ + self._vel[1] * c
        pitch = -clamp(0.9 * e_fwd - 1.1 * v_fwd, -1.0, 1.0)
        roll = clamp(0.9 * e_left - 1.1 * v_left, -0.7, 0.7)
        return pitch, roll

    def action_to_disturbance(self, action: str):
        """Map a high-level action to (pitch_dist, roll_dist)."""
        fwd = self.ctrl_cfg.get("forward_pitch", -1.0) * self.speed_factor
        side = self.ctrl_cfg.get("strafe_roll", 0.6) * self.speed_factor
        if action in ("proceed", "forward", "approach"):
            return fwd, 0.0
        if action in ("turn_left", "left"):
            return fwd * 0.3, side
        if action in ("turn_right", "right"):
            return fwd * 0.3, -side
        if action in ("reverse", "backward"):
            return -fwd * 0.6, 0.0
        if action in ("climb", "up"):
            self.target_altitude = min(self.target_altitude + 0.02, 3.5)
            return 0.0, 0.0
        if action == "down":
            self.target_altitude = max(self.target_altitude - 0.02, 0.8)
            return 0.0, 0.0
        if action == "rotate_left":
            self.target_yaw += 0.01
        elif action == "rotate_right":
            self.target_yaw -= 0.01
        return None       # hover / unknown -> caller holds position

    def set_leds(self, on: bool, alternate: bool = False, t: float = 0.0):
        if alternate:
            phase = int(t * 4) % 2
            self.leds[0].set(int(on and phase == 0)); self.leds[1].set(int(on and phase == 1))
        else:
            blink = int(t * 4) % 2 == 0
            for led in self.leds:
                led.set(int(on and blink))

    def pos(self, state):
        return (state["x"], state["y"], state["altitude"])

    def event(self, name, state, detail="", t=0.0):
        logger.info(f"[EVENT] {name} @ ({state['x']:.2f}, {state['y']:.2f}, "
                    f"{state['altitude']:.2f}) {detail}")
        if self.metrics:
            self.metrics.log_event(name, self.pos(state), detail, t)
        if getattr(self, "board", None):
            self.board.note_event(name, detail, t)

    def update_perf(self, now, t):
        self._perf_steps += 1
        el = now - self._perf_wall0
        if el < 2.0:
            return
        self.camera_fps = self._perf_frames / el
        self._fps_samples.append(self.camera_fps)
        control_hz = self._perf_steps / el
        self.rtf = (t - self._perf_sim0) / el
        lat = self.vlm.last_latency if self.vlm else 0.0
        state_s = self.vlm.state if self.vlm else "disabled"
        logger.info(f"[PERF] camera {self.camera_fps:5.1f} fps | control {control_hz:5.0f} Hz | "
                    f"real-time x{self.rtf:.2f} | VLM {state_s} last {lat:.2f}s | phase {self.phase}")
        if self.metrics:
            self.metrics.log_perf(t, self.camera_fps, control_hz, self.rtf, lat, state_s)
        self._perf_wall0, self._perf_sim0 = now, t
        self._perf_frames = self._perf_steps = 0

    # ---- demo recording (MARK34): Webots' own movie recorder, 3D view incl. the action board ----
    def start_recording(self):
        path = self.run_args.get("record")
        if not path or not hasattr(self.robot, "movieStartRecording"):
            return
        path = path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rc = self.sar_cfg.get("record", {}) if isinstance(self.sar_cfg.get("record"), dict) else {}
        self.robot.movieStartRecording(path, int(rc.get("width", 1920)), int(rc.get("height", 1080)), 0,
                                       int(rc.get("quality", 90)), int(rc.get("acceleration", 1)), False)
        self._recording = True
        logger.info(f"Recording the run to {path}")

    def stop_recording(self):
        if self._recording:
            self.robot.movieStopRecording()
            self._recording = False
            logger.info("Recording stopped - Webots is encoding the movie")
        self._rec_stop_at = None

    def dump_blackbox(self, t, reason="crash"):
        """Write the last 10 s of flight (state, commands, depth decisions) for crash analysis."""
        if not self._blackbox:
            return
        name = (self.sar.name if self.sar else "course") + f"_{reason}_t{t:.0f}" + time.strftime("_%Y%m%d_%H%M%S")
        path = os.path.join(PROJECT_ROOT, "evaluation", "logs", f"blackbox_{name}.csv")
        with open(path, "w", encoding="utf-8") as f:
            f.write("t,x,y,z,roll,pitch,yaw,pitch_cmd,roll_cmd,yaw_cmd,target_alt,raw_maneuver,"
                    "maneuver,front_m,phase,task_stage\n")
            for row in self._blackbox:
                f.write(",".join(str(v) for v in row) + "\n")
        logger.error(f"Flight recorder written: {path}")
