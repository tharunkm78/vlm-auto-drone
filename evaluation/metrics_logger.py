"""
Metrics Logger — Logs all VLM calls, collisions, path data, and mission
outcomes to CSV for evaluation and comparison across planners.
"""

import csv
import time
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class MetricsLogger:
    """
    Centralized metrics logger for experiment evaluation.
    Writes timestamped CSV logs for VLM calls, collisions, and mission stats.
    """

    def __init__(self, log_dir: str = "evaluation/logs"):
        """
        Args:
            log_dir: Directory to write CSV log files.
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # VLM call log
        self.vlm_log_path = self.log_dir / f"vlm_calls_{timestamp}.csv"
        self._vlm_file = open(self.vlm_log_path, "w", newline="", encoding="utf-8")
        self._vlm_writer = csv.writer(self._vlm_file)
        self._vlm_writer.writerow([
            "timestamp", "mode", "model", "latency_s", "confidence",
            "action", "safe_direction", "path_clear", "is_fallback",
            "raw_response_preview",
        ])

        # Collision log
        self.collision_log_path = self.log_dir / f"collisions_{timestamp}.csv"
        self._col_file = open(self.collision_log_path, "w", newline="", encoding="utf-8")
        self._col_writer = csv.writer(self._col_file)
        self._col_writer.writerow([
            "timestamp", "drone_x", "drone_y", "drone_z",
            "obstacle_direction", "action_at_collision",
        ])

        # Mission log
        self.mission_log_path = self.log_dir / f"missions_{timestamp}.csv"
        self._mission_file = open(self.mission_log_path, "w", newline="", encoding="utf-8")
        self._mission_writer = csv.writer(self._mission_file)
        self._mission_writer.writerow([
            "timestamp", "planner_type", "course_id", "success",
            "total_time_s", "path_length_m", "collisions",
            "vlm_calls", "avg_vlm_latency_s", "people_found",
        ])

        # Event log (assistance tasks, sitreps, markers, mission milestones)
        self.event_log_path = self.log_dir / f"events_{timestamp}.csv"
        self._event_file = open(self.event_log_path, "w", newline="", encoding="utf-8")
        self._event_writer = csv.writer(self._event_file)
        self._event_writer.writerow(["timestamp", "sim_time_s", "event", "x", "y", "z", "detail"])

        # Performance log (frame rate, real-time factor, VLM latency)
        self.perf_log_path = self.log_dir / f"perf_{timestamp}.csv"
        self._perf_file = open(self.perf_log_path, "w", newline="", encoding="utf-8")
        self._perf_writer = csv.writer(self._perf_file)
        self._perf_writer.writerow(["timestamp", "sim_time_s", "camera_fps", "control_hz",
                                    "real_time_factor", "vlm_latency_s", "vlm_state"])

        # Counters for current mission
        self._mission_start = None
        self._vlm_call_count = 0
        self._vlm_latency_sum = 0.0
        self._collision_count = 0
        self._path_positions: list[tuple] = []
        self._people_found = 0

        logger.info(f"Metrics logging to: {self.log_dir}")

    def log_vlm_call(self, vlm_response: dict):
        """Log a VLM inference call."""
        meta = vlm_response.get("_meta", {})
        self._vlm_writer.writerow([
            time.time(),
            meta.get("mode", "unknown"),
            meta.get("model", "unknown"),
            meta.get("latency", 0.0),
            vlm_response.get("confidence", 0.0),
            vlm_response.get("action", vlm_response.get("recommended_action", "")),
            vlm_response.get("safe_direction", ""),
            vlm_response.get("path_clear", ""),
            meta.get("fallback", meta.get("invalid_output", False)),
            meta.get("raw_response", "")[:200],
        ])
        self._vlm_file.flush()

        self._vlm_call_count += 1
        self._vlm_latency_sum += meta.get("latency", 0.0)

    def log_collision(
        self,
        position: tuple,
        obstacle_direction: str = "unknown",
        action: str = "unknown",
    ):
        """Log a collision event."""
        self._col_writer.writerow([
            time.time(),
            position[0] if len(position) > 0 else 0,
            position[1] if len(position) > 1 else 0,
            position[2] if len(position) > 2 else 0,
            obstacle_direction,
            action,
        ])
        self._col_file.flush()
        self._collision_count += 1

    def log_event(self, event: str, position: tuple, detail: str = "", sim_time: float = 0.0):
        """Log an assistance / mission event (extraction, medic, drop, marker...)."""
        self._event_writer.writerow([
            time.time(), round(sim_time, 2), event,
            round(position[0], 2), round(position[1], 2), round(position[2], 2), detail,
        ])
        self._event_file.flush()

    def log_perf(self, sim_time, camera_fps, control_hz, rtf, vlm_latency, vlm_state):
        """Log a performance sample."""
        self._perf_writer.writerow([
            time.time(), round(sim_time, 2), round(camera_fps, 2), round(control_hz, 1),
            round(rtf, 3), round(vlm_latency, 3), vlm_state,
        ])
        self._perf_file.flush()

    def log_position(self, position: tuple):
        """Log a drone position for path length calculation."""
        self._path_positions.append(position)

    def log_people_found(self, count: int = 1):
        """Log people/survivors found."""
        self._people_found += count

    def start_mission(self):
        """Start timing a mission."""
        self._mission_start = time.time()
        self._vlm_call_count = 0
        self._vlm_latency_sum = 0.0
        self._collision_count = 0
        self._path_positions = []
        self._people_found = 0

    def end_mission(
        self,
        planner_type: str,
        course_id: str,
        success: bool,
    ) -> dict:
        """
        End a mission and write summary.

        Args:
            planner_type: "plain_rrt"|"cv_only"|"vlm_guided"
            course_id: Identifier for the test course.
            success: Whether the mission was completed successfully.

        Returns:
            dict with mission statistics.
        """
        total_time = time.time() - self._mission_start if self._mission_start else 0.0

        # Calculate path length
        path_length = 0.0
        for i in range(1, len(self._path_positions)):
            p1 = self._path_positions[i - 1]
            p2 = self._path_positions[i]
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            dz = p2[2] - p1[2] if len(p1) > 2 and len(p2) > 2 else 0
            path_length += (dx**2 + dy**2 + dz**2) ** 0.5

        avg_vlm_latency = (
            self._vlm_latency_sum / self._vlm_call_count
            if self._vlm_call_count > 0
            else 0.0
        )

        stats = {
            "planner_type": planner_type,
            "course_id": course_id,
            "success": success,
            "total_time_s": round(total_time, 2),
            "path_length_m": round(path_length, 2),
            "collisions": self._collision_count,
            "vlm_calls": self._vlm_call_count,
            "avg_vlm_latency_s": round(avg_vlm_latency, 3),
            "people_found": self._people_found,
        }

        self._mission_writer.writerow([
            time.time(),
            planner_type,
            course_id,
            success,
            stats["total_time_s"],
            stats["path_length_m"],
            stats["collisions"],
            stats["vlm_calls"],
            stats["avg_vlm_latency_s"],
            stats["people_found"],
        ])
        self._mission_file.flush()

        logger.info(f"Mission ended: {stats}")
        return stats

    def close(self):
        """Close all log files."""
        self._vlm_file.close()
        self._col_file.close()
        self._mission_file.close()
        self._event_file.close()
        self._perf_file.close()
        logger.info("Metrics logger closed")
