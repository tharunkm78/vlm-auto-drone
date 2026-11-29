"""
OpenCV Obstacle Detector — Fast, CPU-based obstacle detection for the
context stream. Runs every frame with near-zero GPU cost.

Uses edge detection + contour analysis to identify blocked paths and
estimate obstacle direction.
"""

import logging
import numpy as np
import cv2

logger = logging.getLogger(__name__)


class CVObstacleDetector:
    """
    Lightweight obstacle detector using OpenCV.
    Designed to run every simulation frame on CPU.
    """

    def __init__(self, config: dict = None):
        """
        Args:
            config: streams.context section from model_config.yaml
        """
        cfg = config or {}
        self.min_obstacle_area = cfg.get("min_obstacle_area", 500)
        self.blocked_threshold = cfg.get("blocked_threshold", 0.15)
        self._frame_count = 0

    def detect(self, frame: np.ndarray) -> dict:
        """
        Analyze a camera frame for obstacles.

        Args:
            frame: BGR image (numpy array) from the drone camera.

        Returns:
            dict with keys:
                - is_blocked: bool — True if significant obstacle detected
                - obstacle_direction: "left"|"center"|"right"|"none"
                - obstacle_fraction: float — fraction of frame occupied
                - obstacle_count: int — number of distinct obstacles
                - contours: list — obstacle contour bounding boxes
        """
        self._frame_count += 1
        h, w = frame.shape[:2]

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Edge detection (Canny)
        edges = cv2.Canny(blurred, 50, 150)

        # Dilate edges to connect nearby contours
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        dilated = cv2.dilate(edges, kernel, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Filter by minimum area
        obstacles = []
        total_obstacle_area = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= self.min_obstacle_area:
                x, y, cw, ch = cv2.boundingRect(cnt)
                obstacles.append({
                    "bbox": [x, y, cw, ch],
                    "area": area,
                    "center_x": x + cw // 2,
                    "center_y": y + ch // 2,
                })
                total_obstacle_area += area

        # Calculate fraction of frame blocked
        frame_area = h * w
        obstacle_fraction = total_obstacle_area / frame_area if frame_area > 0 else 0.0

        # Determine if path is blocked
        is_blocked = obstacle_fraction >= self.blocked_threshold

        # Determine obstacle direction (where most obstacle mass is)
        obstacle_direction = "none"
        if obstacles:
            # Weight by area
            left_mass = sum(
                o["area"] for o in obstacles if o["center_x"] < w // 3
            )
            center_mass = sum(
                o["area"]
                for o in obstacles
                if w // 3 <= o["center_x"] < 2 * w // 3
            )
            right_mass = sum(
                o["area"] for o in obstacles if o["center_x"] >= 2 * w // 3
            )

            masses = {"left": left_mass, "center": center_mass, "right": right_mass}
            obstacle_direction = max(masses, key=masses.get)

        return {
            "is_blocked": is_blocked,
            "obstacle_direction": obstacle_direction,
            "obstacle_fraction": round(obstacle_fraction, 4),
            "obstacle_count": len(obstacles),
            "contours": obstacles,
        }

    def suggest_safe_direction(self, detection: dict) -> str:
        """
        Given a detection result, suggest a safe direction to move.

        Args:
            detection: Result from detect().

        Returns:
            "left", "right", "up", or "forward" (if path clear).
        """
        if not detection["is_blocked"]:
            return "forward"

        direction = detection["obstacle_direction"]
        if direction == "left":
            return "right"
        elif direction == "right":
            return "left"
        elif direction == "center":
            # Check which side has fewer obstacles
            contours = detection.get("contours", [])
            if not contours:
                return "up"
            left_count = sum(1 for o in contours if o["center_x"] < 213)
            right_count = sum(1 for o in contours if o["center_x"] >= 427)
            return "left" if left_count <= right_count else "right"
        return "up"

    def draw_debug(self, frame: np.ndarray, detection: dict) -> np.ndarray:
        """
        Draw detection results on the frame for debugging/dashboard.

        Args:
            frame: Original BGR frame.
            detection: Result from detect().

        Returns:
            Frame with drawn bounding boxes and status text.
        """
        debug_frame = frame.copy()
        h, w = debug_frame.shape[:2]

        # Draw obstacle bounding boxes
        for obs in detection.get("contours", []):
            x, y, cw, ch = obs["bbox"]
            color = (0, 0, 255) if detection["is_blocked"] else (0, 255, 255)
            cv2.rectangle(debug_frame, (x, y), (x + cw, y + ch), color, 2)

        # Draw thirds guide lines
        cv2.line(debug_frame, (w // 3, 0), (w // 3, h), (128, 128, 128), 1)
        cv2.line(debug_frame, (2 * w // 3, 0), (2 * w // 3, h), (128, 128, 128), 1)

        # Status text
        status = "BLOCKED" if detection["is_blocked"] else "CLEAR"
        color = (0, 0, 255) if detection["is_blocked"] else (0, 255, 0)
        cv2.putText(
            debug_frame, f"Path: {status}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
        )
        cv2.putText(
            debug_frame,
            f"Dir: {detection['obstacle_direction']} | "
            f"Obs: {detection['obstacle_count']}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
        )

        return debug_frame
