"""Shared imports, constants and helpers for the autopilot modules."""


import sys
import collections
import os
import math
import time
import json
import logging

import numpy as np
import cv2
import yaml

try:
    from controller import Robot, Keyboard, Supervisor
except ImportError:  # also hit inside the spawned GPU worker — harmless there
    Robot = None
    Keyboard = None
    Supervisor = None

VERSION = "MARK34-board"   # = MARK32-safe3 (final evaluated) + on-screen action board (display only)
MODES = ("full", "no_vlm", "yolo", "vlm_text", "probe")   # probe = full + Phase 3 linear probes

CONTROLLER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.abspath(os.path.join(CONTROLLER_DIR, "..", ".."))
sys.path.insert(0, CONTROLLER_DIR)
sys.path.insert(0, PROJECT_ROOT)

from cv_obstacle import CVObstacleDetector
from rrt_planner import RRTPlanner
from command_parser import CommandParser
from reward_tracker import RewardTracker
from vlm_worker import AsyncVLMWorker
from vlm_engine_consts import LOCATE_OBJECT
from depth_obstacle import read_range_image, analyze as depth_analyze, decide as depth_decide, ManeuverFilter
from sar_mission import SARMission, HAZARD_ACTIONS
from survivor_text import mentions_person, triage

SURVIVOR_CONDITIONS = {"trapped", "injured", "stranded", "mobile"}


def run_args():
    """Experiment settings from the robot's controllerArgs (written by the world generator)."""
    def val(flag, default=None):
        if flag in sys.argv:
            i = sys.argv.index(flag)
            if i + 1 < len(sys.argv):
                return sys.argv[i + 1]
        return default
    return {
        "mode": val("--mode", "full"),
        "seed": int(val("--seed", -1)),
        "tag": val("--tag", ""),
        "latency": float(val("--latency", 0.0)),
        "queue": val("--queue", None),
        "collect": "--collect" in sys.argv,
        "flags": parse_kv(val("--flags", "")),     # config overrides, e.g. second_look=false (ablations)
        "env": parse_kv(val("--env", "")),         # environment, e.g. fog=30,dusk=1,gps=1.5 (robustness)
        "record": val("--record", None),           # demo: save a movie of the whole run to this .mp4 (MARK34)
    }


def parse_kv(text):
    """"a=1,b=false,c=x" -> {"a": 1.0, "b": False, "c": "x"} (empty -> {})."""
    out = {}
    for part in (text or "").split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def kv_text(d):
    return ",".join(f"{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in sorted((d or {}).items()))


def mission_arg():
    """--mission <file>.json from the robot's controllerArgs (resolved against worlds/)."""
    if "--mission" in sys.argv:
        i = sys.argv.index("--mission")
        if i + 1 < len(sys.argv):
            name = sys.argv[i + 1]
            path = name if os.path.isabs(name) else os.path.join(PROJECT_ROOT, "worlds", name)
            return path if os.path.exists(path) else None
    return None

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("DroneController")

# ── Flight constants (from the official Webots Mavic 2 Pro controller) ─────────
K_VERTICAL_THRUST = 68.5   # with this thrust, the drone lifts
K_VERTICAL_OFFSET = 0.6    # vertical offset where the robot actually targets to stabilize
K_VERTICAL_P = 3.0         # P constant of the vertical controller
K_ROLL_P = 50.0            # P constant of the roll controller
K_PITCH_P = 30.0           # P constant of the pitch controller

# Keyboard shortcuts → the same text commands the inbox accepts
KEY_COMMANDS = {
    ord("E"): "call for extraction",
    ord("M"): "call a medic",
    ord("F"): "deliver food",
    ord("W"): "deliver water",
    ord("K"): "deliver medkit",
    ord("L"): "mark this location",
    ord("S"): "status report",
    ord("O"): "orbit",
    ord("D"): "assess the damage",
    ord("H"): "hover",
    ord("R"): "return to base",
    ord("P"): "find survivors",
    ord("N"): "navigate to goal",
    ord("G"): "take off",
    ord("X"): "land",
}


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


