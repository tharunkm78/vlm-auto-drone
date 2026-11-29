"""
Command Parser — Translates natural language operator commands into
mission mode + action parameters for the drone autopilot.
"""

import re
import logging

logger = logging.getLogger(__name__)

# ── Command Patterns ──────────────────────────────────────────────────────────

# Each pattern maps a regex to a (mission_mode, action_params) tuple
COMMAND_PATTERNS = [
    # ── Disaster-response assistance tasks (checked first) ──────────────────
    (
        r"(?:call|request|need|get|send)\s+(?:for\s+|an?\s+)?(?:extraction|evac(?:uation)?|pick ?up|airlift|rescue team)",
        "assist",
        lambda m: {"task": "request_extraction"},
    ),
    (
        r"(?:call|request|need|get|send)\s+(?:for\s+|an?\s+)?(?:medic|medical|doctor|ambulance|paramedic|first aid)",
        "assist",
        lambda m: {"task": "request_medic"},
    ),
    (
        r"(?:deliver|drop|bring|send)\s+(?:some\s+|the\s+)?(food|water|medkit|med kit|medicine|first aid kit|supplies|radio|blanket)s?",
        "assist",
        lambda m: {"task": "deliver_payload",
                   "item": m.group(1).replace(" ", "").replace("firstaidkit", "medkit")
                                     .replace("medicine", "medkit")},
    ),
    (
        r"(?:mark|flag|pin|tag)\s+(?:this\s+|the\s+)?(?:location|spot|position|survivor|victim|here)",
        "assist",
        lambda m: {"task": "mark_location"},
    ),
    (
        r"(?:status|sitrep|report)(?:\s+report)?$|(?:give|send)\s+(?:me\s+)?(?:a\s+)?(?:status|report|sitrep)",
        "assist",
        lambda m: {"task": "report_status"},
    ),
    (
        r"(?:orbit|circle|scan around|look around|360)",
        "assist",
        lambda m: {"task": "orbit_and_scan"},
    ),
    (
        r"(?:assess|survey|inspect)\s+(?:the\s+)?(?:damage|area|scene|structure|building)",
        "assist",
        lambda m: {"task": "survey_damage"},
    ),
    # Navigation commands
    (
        r"(?:go|fly|move|navigate|head)\s+(?:to|toward|towards)\s+(.+)",
        "navigate",
        lambda m: {"target_description": m.group(1).strip()},
    ),
    (
        r"(?:reach|get to)\s+(.+)",
        "navigate",
        lambda m: {"target_description": m.group(1).strip()},
    ),
    # Search & Rescue commands
    (
        r"(?:find|search|look for|locate|scan for)\s+(?:people|survivors|humans|victims|person)",
        "search_rescue",
        lambda m: {"search_type": "people"},
    ),
    (
        r"(?:search|scan|sweep)\s+(?:this|the)?\s*(?:area|zone|region|building)",
        "search_rescue",
        lambda m: {"search_type": "area_sweep"},
    ),
    (
        r"(?:check for|look for)\s+(?:signs of life|survivors|anyone)",
        "search_rescue",
        lambda m: {"search_type": "people"},
    ),
    # Directional commands
    (
        r"(?:go|move|turn|fly)\s+(left|right|forward|backward|up|down)",
        "command",
        lambda m: {"immediate_action": m.group(1).strip()},
    ),
    (
        r"(?:rotate|spin|yaw)\s+(left|right|clockwise|counterclockwise)",
        "command",
        lambda m: {
            "immediate_action": (
                "rotate_left"
                if m.group(1) in ("left", "counterclockwise")
                else "rotate_right"
            )
        },
    ),
    # Control commands
    (
        r"(?:stop|halt|hover|hold|stay|wait)",
        "command",
        lambda m: {"immediate_action": "hover"},
    ),
    (
        r"(?:return|come back|rtb|go home|return to base)",
        "navigate",
        lambda m: {"target_description": "home_base", "return_home": True},
    ),
    (
        r"(?:land|touchdown|set down)",
        "command",
        lambda m: {"immediate_action": "land"},
    ),
    (
        r"(?:take off|launch|lift off)",
        "command",
        lambda m: {"immediate_action": "takeoff"},
    ),
    # Avoidance commands
    (
        r"(?:avoid|steer clear of|stay away from)\s+(.+)",
        "navigate",
        lambda m: {"avoid_description": m.group(1).strip()},
    ),
    # Speed commands
    (
        r"(?:speed up|go faster|faster)",
        "command",
        lambda m: {"speed_change": "increase"},
    ),
    (
        r"(?:slow down|go slower|slower|careful)",
        "command",
        lambda m: {"speed_change": "decrease"},
    ),
]


class CommandParser:
    """Parse natural language operator commands into structured mission actions."""

    def __init__(self):
        self.command_history: list[dict] = []

    def parse(self, command: str) -> dict:
        """
        Parse a natural language command.

        Args:
            command: Free-text command from the operator.

        Returns:
            dict with:
                - mode: "navigate"|"search_rescue"|"command"|"assist"
                - params: dict of action-specific parameters
                - raw_command: original text
                - matched: bool — whether a pattern was matched
        """
        command_lower = command.strip().lower()

        for pattern, mode, extractor in COMMAND_PATTERNS:
            match = re.search(pattern, command_lower)
            if match:
                params = extractor(match)
                result = {
                    "mode": mode,
                    "params": params,
                    "raw_command": command,
                    "matched": True,
                }
                self.command_history.append(result)
                logger.info(f"Command parsed: '{command}' → mode={mode}, params={params}")
                return result

        # No pattern matched — pass to VLM for interpretation
        result = {
            "mode": "command",
            "params": {"raw_command": command, "needs_vlm_interpretation": True},
            "raw_command": command,
            "matched": False,
        }
        self.command_history.append(result)
        logger.info(f"Command unmatched, forwarding to VLM: '{command}'")
        return result

    def get_history(self) -> list[dict]:
        """Return command history."""
        return self.command_history.copy()
