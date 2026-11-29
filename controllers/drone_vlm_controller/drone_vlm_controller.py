"""
Drone VLM Controller — Webots controller for the DJI Mavic 2 Pro.  (MARK25+: modular)

Dual-stream autopilot, now actually parallel:
  * Context stream (fast, main process): OpenCV obstacle detection on every
    camera frame (~15 fps, camera renders every 64 ms instead of every 8 ms step).
  * Semantic stream (slow, separate GPU process): Qwen2.5-VL-3B. Requests are
    sent without waiting; results are applied when they arrive and stay valid
    for `decision_hold_s`. The sim loop never blocks on the model.

GPU-only: the drone does not take off until the VLM reports READY on CUDA.
If the GPU is unavailable it stays grounded and the console says why.

Operator commands (navigate / search & rescue / assistance tasks) arrive from
  1. the command inbox file  <project>/commands.txt  (append one line per command)
  2. the keyboard (click the 3D view first):  see KEY_COMMANDS below

Code layout (MARK25 refactor; behaviour unchanged):
    autopilot/common.py         shared imports, constants, helpers
    autopilot/flight.py         stabiliser, position hold, perf meter
    autopilot/vlm_scheduler.py  what to ask the VLM next + result routing
    autopilot/inspect.py        survivor pipeline (scan, locate, confirm, triage, respond)
    autopilot/hazards.py        hazard detection / classification / localisation
    autopilot/sar_nav.py        search-and-rescue flight decisions + report
    autopilot/legacy.py         original single-course mode and operator commands
    autopilot/geometry.py       pure camera geometry (unit-tested)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from autopilot.common import *  # noqa: F401,F403
from autopilot.flight import FlightMixin
from autopilot.vlm_scheduler import VLMSchedulerMixin
from autopilot.inspect import InspectMixin
from autopilot.hazards import HazardMixin
from autopilot.sar_nav import SARNavMixin
from autopilot.legacy import LegacyMixin
from autopilot.dataset_logger import DatasetLogger
from autopilot.board import ActionBoard


class DroneVLMController(FlightMixin, VLMSchedulerMixin, InspectMixin, HazardMixin,
                         SARNavMixin, LegacyMixin):

    def __init__(self):
        config_path = os.path.join(PROJECT_ROOT, "config", "model_config.yaml")
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        self.config_path = config_path

        drone_cfg = self.config.get("drone", {})
        self.ctrl_cfg = drone_cfg.get("control", {})
        sem_cfg = self.config.get("streams", {}).get("semantic", {})
        mis_cfg = self.config.get("missions", {})
        self.assist_cfg = self.config.get("assist", {})

        if Robot is None:
            logger.error("Webots controller module not found — run this inside Webots.")
            sys.exit(1)

        self.run_args = run_args()
        if self.run_args["mode"] not in MODES:
            logger.error(f"Unknown mode {self.run_args['mode']!r}; expected one of {MODES}")
            sys.exit(1)
        # queued benchmark runs need supervisor rights to load the next world; the on-screen action
        # board needs them to draw labels (display only, MARK34)
        self._board_on = bool(self.config.get("display", {}).get("action_board", True))
        self.robot = Supervisor() if ((self.run_args["queue"] or self._board_on) and Supervisor) else Robot()
        self.timestep = int(self.robot.getBasicTimeStep())

        # ── Sensors ──────────────────────────────────────────────────────────
        cam_period = int(drone_cfg.get("camera", {}).get("sample_period_ms", 64))
        cam_period = max(self.timestep, (cam_period // self.timestep) * self.timestep)
        self.cam_period = cam_period
        self.cam_every_n_steps = cam_period // self.timestep

        self.camera = self.robot.getDevice("camera")
        self.camera.enable(cam_period)
        self.camera_width = self.camera.getWidth()
        self.camera_height = self.camera.getHeight()

        self.imu = self.robot.getDevice("inertial unit"); self.imu.enable(self.timestep)
        self.gyro = self.robot.getDevice("gyro"); self.gyro.enable(self.timestep)
        self.gps = self.robot.getDevice("gps"); self.gps.enable(self.timestep)
        self.compass = self.robot.getDevice("compass"); self.compass.enable(self.timestep)

        # ── SAR mode: second (down) camera + forward depth sensor ─────────────
        self.sar_cfg = dict(self.config.get("sar", {}))
        if self.run_args["flags"]:
            self.sar_cfg.update(self.run_args["flags"])        # ablation switches from controllerArgs
            logger.info(f"Config overrides: {self.run_args['flags']}")
        self._gps_bias, self._gps_rng = [0.0, 0.0], None
        if self.run_args["env"].get("gps"):
            import random as _random
            self._gps_rng = _random.Random(self.run_args["seed"] * 7919 + 1)
        mpath = mission_arg()
        self.sar = SARMission(mpath, self.sar_cfg) if mpath else None
        self.down_camera = None
        self.range_finder = None
        if self.sar:
            names = {self.robot.getDeviceByIndex(i).getName()
                     for i in range(self.robot.getNumberOfDevices())}
            if "down camera" in names:
                self.down_camera = self.robot.getDevice("down camera")
                dp = int(self.sar_cfg.get("down_camera_period_ms", 128))
                dp = max(self.timestep, (dp // self.timestep) * self.timestep)
                self.down_camera.enable(dp)
                self.down_every_n = dp // self.timestep
            if "range finder" in names:
                self.range_finder = self.robot.getDevice("range finder")
                self.range_finder.enable(cam_period)
        self.cam_tilt = self.sar_cfg.get("camera_tilt", 0.22) if self.sar else 0.0
        self._depth = None
        self._down_frame = None
        self._last_fwd_frame = None
        self._inflight_pos = None
        self._pending_inspect = False
        self._inspect_result = None
        self._blocked_since = None
        self._alt_hold_until = 0.0
        self._vlm_block_votes = 0
        self._sar_t0 = None
        self._depth_dec = None
        self._man_filter = ManeuverFilter()
        self._blackbox = collections.deque(maxlen=1250)   # flight recorder: last 10 s at 8 ms
        self._last_hazard = "none"
        self._next_is_scan = False
        self._pending_locate = None
        self._locate_ctx = None
        self._scans_left = 0
        self._lat_offset = 0.0
        self._offset_until = 0.0
        self._recover_until = 0.0
        self._prog_ref = None
        self._stuck_count = 0
        self._side_tries = 0
        self._pending_relocate = False
        self._pending_reacq = False
        self._locate_ctx_p = 0.0
        self._pending_side = False
        self._pending_crop = None
        self._flood_done = False
        self._flood_ctx = None
        self._pending_blocker = None
        self._blocker_ctx = None
        self._pending_haz_locate = None
        self._haz_locate_ctx = None
        self._haz_ctx = None
        self._last_haz_choice = None
        self._last_haz_hits = set()
        self._gas_hist = []
        self._pending_partial = None
        self._partial_ctx = None
        self._flood_hits = 0
        self._flood_csv = None
        self._haz_csv = None
        self._fwd_frame = None
        self._alt_hold_from = None
        self._alt_hold_dist = 0.0
        self._last_yaw = 0.0
        self._scan_ctx = (None, (0.0, 0.0, 0.0))
        self._last_below = False
        self._last_comp = None
        self._inspect_frame = None
        self._frames_dir = None
        self._last_pos = (0.0, 0.0, 0.0)
        self._report_written = False
        self._fps_samples = []

        self.dataset = (DatasetLogger(PROJECT_ROOT, self.sar, self.run_args,
                                      self.sar_cfg.get("dataset_period_s", 2.0))
                        if (self.sar and self.run_args.get("collect")) else None)

        self.keyboard = self.robot.getKeyboard()
        self.keyboard.enable(self.timestep)

        self.cam_roll_motor = self.robot.getDevice("camera roll")
        self.cam_pitch_motor = self.robot.getDevice("camera pitch")
        self.leds = [self.robot.getDevice("front left led"), self.robot.getDevice("front right led")]

        self.motors = []
        for name in ("front left propeller", "front right propeller",
                     "rear left propeller", "rear right propeller"):
            m = self.robot.getDevice(name)
            m.setPosition(float("inf"))
            m.setVelocity(0.0)
            self.motors.append(m)

        # ── Subsystems ───────────────────────────────────────────────────────
        self.cv_detector = CVObstacleDetector(self.config.get("streams", {}).get("context", {}))
        self.rrt_planner = RRTPlanner()
        self.command_parser = CommandParser()
        self.reward_tracker = RewardTracker(self.config.get("reward", {}))
        try:
            from evaluation.metrics_logger import MetricsLogger
            self.metrics = MetricsLogger(os.path.join(PROJECT_ROOT, "evaluation", "logs"))
        except Exception as e:
            self.metrics = None
            logger.warning(f"MetricsLogger not available: {e}")

        # ── VLM worker (separate GPU process) ─────────────────────────────────
        self._vlm_enabled = sem_cfg.get("enabled", True) and self.run_args["mode"] != "no_vlm"
        mode = self.run_args["mode"]
        self.uses_vlm = mode in ("full", "vlm_text", "probe")
        self._vlm_interval = sem_cfg.get("call_interval", 0.5)
        self._vlm_on_obstacle = sem_cfg.get("call_on_obstacle", True)
        self._vlm_hold = sem_cfg.get("decision_hold_s", 1.5)
        self._vlm_timeout = sem_cfg.get("startup_timeout_s", 600)
        self._conf_threshold = self.config.get("vlm", {}).get("confidence_threshold", 0.4)
        if not self._vlm_enabled:
            self.vlm = None
        elif mode == "yolo":          # baseline: classic person detector instead of the VLM
            w = self.sar_cfg.get("detector_weights")
            if w:                      # e.g. the YOLOv8n fine-tuned on SARD + HERIDAL (Phase 4a)
                os.environ["DRONE_DET_WEIGHTS"] = w if os.path.isabs(w) else os.path.join(PROJECT_ROOT, w)
            self.vlm = AsyncVLMWorker(self.config_path, latency=self.run_args["latency"], backend="detector")
        elif mode == "vlm_text":      # baseline: same pipeline, but read generated answers
            self.vlm = AsyncVLMWorker(self.config_path, latency=self.run_args["latency"], mode_map={
                k: k + "_text" for k in ("pyes", "pyes_flood", "triage", "hazard", "blocker")})
        elif mode == "probe":         # Phase 3: linear probes on the VLM's hidden states
            # person probe only: hazard probes failed the flight gate (city 6: 51 hazard flags, 18%
            # on target vs 56% zero-shot) - a frame-level "hazard in view" probe is not a flag locator
            self.vlm = AsyncVLMWorker(self.config_path, latency=self.run_args["latency"], mode_map={
                "pyes": "pyes_probe"})
            self.apply_probe_thresholds()
        else:
            self.vlm = AsyncVLMWorker(self.config_path, latency=self.run_args["latency"])
        self._vlm_last = None
        self._vlm_last_time = 0.0
        self._last_submit = 0.0
        self._pending_sitrep = None      # context string for a queued situation report
        self._vlm_lat_sum = 0.0
        self._vlm_calls = 0

        # ── Mission / flight state ───────────────────────────────────────────
        self.phase = "waiting_vlm" if self.vlm else "takeoff"
        self._rec_stop_at, self._recording = None, False
        self.board = ActionBoard(self.robot, self._board_on, VERSION.split()[0], self.run_args["mode"])
        self.mission_mode = mis_cfg.get("default_mode", "navigate")
        self.current_command = ""
        self.goal = tuple(mis_cfg.get("goal_xy", [9.0, 0.0]))
        self.home = tuple(mis_cfg.get("home_xy", [0.0, 0.0]))
        self.goal_radius = mis_cfg.get("goal_radius", 0.7)
        self.returning_home = False
        self.goal_reached = False
        self.target_altitude = self.ctrl_cfg.get("takeoff_altitude", 1.5)
        self.cruise_altitude = self.ctrl_cfg.get("cruise_altitude", 2.0)
        self.target_yaw = 0.0
        self.speed_factor = 1.0
        self.manual_action = None
        self.manual_until = 0.0
        self.task = None
        self.crashed = False
        self._phase_t0 = 0.0
        self._last_cv = {"is_blocked": False, "obstacle_direction": "none", "contours": []}
        self._last_frame_rgb = None
        self._last_survivor_log = -99.0
        self._last_action = "hover"
        self.hold_xy = None          # (x, y) to hold, or None
        self._pd = 0.0               # last applied pitch / roll disturbance (slew limiter)
        self._rd = 0.0
        self._prev_xy = None
        self._vel = (0.0, 0.0)

        # ── Command inbox ─────────────────────────────────────────────────────
        self.inbox_path = os.path.join(PROJECT_ROOT, mis_cfg.get("command_inbox", "commands.txt"))
        if not os.path.exists(self.inbox_path):
            with open(self.inbox_path, "w", encoding="utf-8") as f:
                f.write("# Append one command per line while the simulation runs, e.g.\n"
                        "# call for extraction | call a medic | deliver food | mark this location\n")
        self._inbox_offset = os.path.getsize(self.inbox_path)   # ignore old lines
        self._last_inbox_check = 0.0
        self._last_key = -1

        # ── Performance meter ────────────────────────────────────────────────
        self._perf_wall0 = time.time()
        self._perf_sim0 = 0.0
        self._perf_frames = 0
        self._perf_steps = 0
        self.camera_fps = 0.0
        self.rtf = 0.0

        logger.info(
            f"Controller ready | step {self.timestep} ms | camera {self.camera_width}x"
            f"{self.camera_height} every {cam_period} ms (~{1000/cam_period:.1f} fps) | "
            f"mode {self.mission_mode} | VLM {'GPU worker' if self.vlm else 'disabled'}"
        )

    def run(self):
        if self.metrics:
            self.metrics.start_mission()
        if self.vlm:
            self.vlm.start()
        step = 0
        last_err_log = -99.0
        while self.robot.step(self.timestep) != -1:
            step += 1
            now, t = time.time(), self.robot.getTime()
            state = self.get_state()
            self.update_perf(now, t)
            self.poll_vlm(now, state, t)
            self.board.render(t, self)
            if step == 1:
                self.start_recording()
            if self._rec_stop_at is not None and t >= self._rec_stop_at:
                self.stop_recording()

            new_frame = step % self.cam_every_n_steps == 0
            frame = self.get_camera_frame() if new_frame else None
            self._last_pos = self.pos(state)
            self._last_yaw = state["yaw"]
            if frame is not None:
                self._perf_frames += 1
                self._fwd_frame = frame
                if self.range_finder is not None:
                    depth, max_r = read_range_image(self.range_finder)
                    self._depth = depth_analyze(depth, max_r)
                    self._depth_dec = self._man_filter.update(depth_decide(
                        self._depth, state["altitude"], self.sar_cfg.get("min_altitude", 2.2),
                        (self.sar.max_alt - 0.3) if self.sar else 8.0,
                        self.sar_cfg.get("stop_distance", 3.2)), t, state["altitude"],
                        self.sar_cfg.get("min_altitude", 2.2), (self.sar.max_alt - 0.3) if self.sar else 8.0)
                    self._last_cv = {"is_blocked": self._depth_dec["blocked"],
                                     "obstacle_direction": "center" if self._depth_dec["blocked"] else "none",
                                     "contours": []}
                else:
                    self._last_cv = self.cv_detector.detect(frame)
            if self.down_camera is not None and step % self.down_every_n == 0:
                raw = self.down_camera.getImage()
                if raw is not None:
                    self._down_frame = np.frombuffer(raw, np.uint8).reshape(
                        (self.down_camera.getHeight(), self.down_camera.getWidth(), 4))[:, :, :3].copy()

            # ── ground phases ────────────────────────────────────────────────
            if self.phase == "waiting_vlm":
                self.motors_off()
                if self.vlm.state == "ready":
                    logger.info("VLM ready on GPU — taking off.")
                    self.phase, self._phase_t0 = "takeoff", t
                elif self.vlm.state == "error" or t > self._vlm_timeout:
                    self.phase = "grounded_error"
                elif step % 1250 == 0:
                    logger.info("Waiting for the VLM to load on the GPU (first run downloads ~7 GB)...")
                continue
            # watchdog for unattended runs: never let one mission hang the whole queue
            if self.sar and self._sar_t0 is not None and not self._report_written and \
                    t - self._sar_t0 > self.sar_cfg.get("mission_time_limit_s", 1800) + 600:
                self.event("watchdog", state, "mission overran its time limit by 10 min", t)
                self.finish_sar(t)
                self.advance_queue()
            if self.phase == "grounded_error":
                self.motors_off()
                if t - last_err_log > 10.0:
                    last_err_log = t
                    logger.error("=" * 70)
                    logger.error("GPU VLM UNAVAILABLE — drone stays grounded (no CPU fallback).")
                    logger.error(f"Reason: {self.vlm.error or 'startup timeout'}")
                    logger.error("Fix the CUDA/PyTorch setup, then reload the world.")
                    logger.error("=" * 70)
                    if self.run_args.get("queue") and not getattr(self, "_err_advanced", False):
                        # unattended benchmark: record the failure and move on instead of hanging
                        self._err_advanced = True
                        self._run_error = f"model unavailable: {self.vlm.error or 'startup timeout'}"
                        self.advance_queue()
                continue

            self.poll_commands(now, state, t)

            if self.phase == "landed":
                self.motors_off()
                continue
            if self.phase == "landing":
                self.target_altitude = -0.5
                pd, rd = self.hold_position(state)
                self.fly(state, pd, rd)
                if state["altitude"] < 0.25:
                    self.phase = "landed"
                    self.event("landed", state, "", t)
                    self.finish_sar(t)
                    self.advance_queue()
                continue
            if self.phase == "takeoff":
                self.target_altitude = (self.sar.cruise_alt if self.sar
                                        else self.ctrl_cfg.get("takeoff_altitude", 1.5))
                self.target_yaw = state["yaw"] if t - self._phase_t0 < 0.1 else self.target_yaw
                yaw_dist, _ = self.yaw_toward(state)
                pd, rd = self.hold_position(state) if state["altitude"] > 0.5 else (0.0, 0.0)
                self.fly(state, pd, rd, yaw_dist)
                if state["altitude"] > self.target_altitude - 0.15 or \
                        t - self._phase_t0 > (14.0 if self.sar else 6.0):
                    self.hold_xy = None
                    if self.sar:
                        self.cruise_altitude = self.sar.cruise_alt
                        self._sar_t0 = t
                    self.phase = "mission"
                    self.target_altitude = self.cruise_altitude
                    self.event("airborne", state, "", t)
                continue

            # ── airborne ─────────────────────────────────────────────────────
            if self.dataset is not None and frame is not None and self.phase == "mission":
                self.dataset.maybe_log(t, state, self._down_frame, frame, self.cam_tilt,
                                       busy=self.task is not None)
            if frame is not None:
                self.maybe_submit_vlm(now, frame)
                if self.metrics:
                    self.metrics.log_position(self.pos(state))

            if not self.crashed and (abs(state["roll"]) > 1.2 or abs(state["pitch"]) > 1.2):
                self.crashed = True
                if self.metrics:
                    self.metrics.log_collision(self.pos(state), self._last_cv["obstacle_direction"],
                                               self._last_action)
                self.event("crash", state, "attitude limit exceeded — motors cut", t)
                self.dump_blackbox(t)
                self.phase = "crashed"
                self.task = None
                self.finish_sar(t)
                self.advance_queue()
            if self.phase == "crashed":
                self.motors_off()
                continue

            if self.phase == "at_goal" and not self.task:
                if self.hold_xy is None:
                    self.hold_xy = self.goal
                yaw_dist, _ = self.yaw_toward(state)
                pd, rd = self.hold_position(state)
                self.fly(state, pd, rd, yaw_dist)
                continue

            if self.sar is not None:
                pd, rd, yd = self.decide_sar(state, now, t)
            else:
                pd, rd, yd = self.decide(state, now, t)
            self.fly(state, pd, rd, yd)
            dd = self._depth_dec or {}
            self._blackbox.append((round(t, 3), round(state["x"], 3), round(state["y"], 3),
                                   round(state["altitude"], 3), round(state["roll"], 4),
                                   round(state["pitch"], 4), round(state["yaw"], 4), round(self._pd, 3),
                                   round(self._rd, 3), round(yd, 3), round(self.target_altitude, 2),
                                   dd.get("raw_maneuver", ""), dd.get("maneuver", ""),
                                   round(dd.get("front", 0), 2), self.phase,
                                   (self.task or {}).get("stage", "")))

        # ── Cleanup ──────────────────────────────────────────────────────────
        logger.info("Simulation ended. Cleaning up...")
        self.finish_sar(self.robot.getTime())
        if self.vlm:
            self.vlm.stop()
        summary = self.reward_tracker.end_episode()
        logger.info(f"Episode summary: {summary}")
        if self.metrics:
            stats = self.metrics.end_mission(planner_type="vlm_guided" if self.vlm else "cv_only",
                                             course_id=(self.sar.name if self.sar else "disaster_course_1"),
                                             success=self.goal_reached and not self.crashed)
            logger.info(f"Mission stats: {stats}")
            self.metrics.close()
        self.reward_tracker.save(os.path.join(PROJECT_ROOT, "evaluation", "reward_data.json"))


if __name__ == "__main__":
    DroneVLMController().run()
