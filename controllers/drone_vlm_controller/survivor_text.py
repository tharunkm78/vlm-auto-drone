"""
Turn the VLM's one-sentence descriptions into decisions.

Small VLMs caption far more reliably than they answer yes/no or fill JSON
fields, so detection and condition triage are done on the caption with
transparent keyword rules (easy to explain and to audit in the report).
"""

import re

PERSON = re.compile(r"\b(person|people|man|men|woman|women|human|humans|body|bodies|someone|"
                    r"individual|child|children|figure|victim|survivor|pedestrian|adult)\b", re.I)
NEGATED = re.compile(r"\b(no|without|not any)\s+(visible\s+)?(person|people|humans?|one)\b", re.I)

RULES = [  # (condition, pattern) checked in priority order
    ("trapped", re.compile(r"\b(under|underneath|beneath|pinned|buried|trapped|stuck|"
                           r"crushed|caught|partially covered|covered by|covered with debris)\b", re.I)),
    ("injured", re.compile(r"\b(lying|laying|lies|prone|motionless|unconscious|"
                           r"collapsed|sprawled|on (his|her|their) (back|side|stomach))\b", re.I)),
    ("stranded", re.compile(r"\b(on top of (a|the) (red |white |blue )?(car|vehicle)|"
                            r"on (a|the) (red |white |blue )?(car|vehicle)|roof|"
                            r"surrounded by water|in (the )?water|flood(ed|water)?|submerged)\b", re.I)),
    ("mobile", re.compile(r"\b(standing|walking|upright|waving|running)\b", re.I)),
]

RESPONSE = {"trapped": "call_extraction", "injured": "call_medic",
            "stranded": "call_extraction", "mobile": "deliver_water"}


def mentions_person(text: str) -> bool:
    if not text:
        return False
    if NEGATED.search(text) and len(PERSON.findall(text)) <= 1:
        return False
    return bool(PERSON.search(text))


def triage(text: str):
    """Return (condition, response) from an assessment sentence."""
    for cond, pat in RULES:
        if pat.search(text or ""):
            return cond, RESPONSE[cond]
    return "injured", RESPONSE["injured"]     # unknown state -> send a medic
