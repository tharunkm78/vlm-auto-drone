"""On-screen action board: what the drone is doing and deciding, drawn over the Webots 3D view.

Display only. It reads state the autopilot already has and never feeds back into any decision.
Uses Supervisor.setLabel (one label id per line); silently disabled when the controller has no
supervisor rights or `display.action_board` is false in config/model_config.yaml.
"""
import collections
import time

BLOCK = "\u2588"
WHITE, GREY, GREEN, RED, ORANGE, YELLOW, CYAN = 0xFFFFFF, 0xB0B0B0, 0x3CFF6E, 0xFF4040, 0xFFA020, 0xFFE040, 0x40E0FF

# friendly text + colour for autopilot events (others are ignored by the board)
EVENT_STYLE = {
    "inspect_start": ("INSPECT", YELLOW), "inspect_second_look": ("2ND LOOK", YELLOW),
    "inspect_clear": ("NO PERSON", GREY), "inspect_stop": ("SAFETY STOP", CYAN),
    "call_medic": ("RESPOND: call medic", GREEN), "call_extraction": ("RESPOND: call extraction", GREEN),
    "deliver_water": ("RESPOND: drop water", GREEN), "payload_delivered": ("DROPPED", GREEN),
    "respond_abort": ("ABORT DROP", ORANGE), "lane_change": ("NAV", GREY), "stuck": ("NAV", GREY),
    "time_limit": ("TIME LIMIT", ORANGE), "mission_complete": ("MISSION COMPLETE", WHITE),
    "landed": ("LANDED", WHITE), "crash": ("CRASH", RED), "attitude_guard": ("ATTITUDE GUARD", RED),
}


# answer letters of the multiple-choice prompts (hazards.py HAZARD_LETTER / BLOCKER_LETTER, inspect.py TRIAGE)
_BLOCKER = {"A": "collapse", "B": "gas", "C": "fire", "D": "beam"}
LETTER_NAMES = {"haz": {"A": "clear", "B": "fire", "C": "flood", "D": "gas", "E": "collapse"},
                "blocker": _BLOCKER, "partial": _BLOCKER,
                "low_triage": {"A": "mobile", "B": "injured", "C": "trapped", "D": "stranded"}}


def _short(text, n):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "~"


class ActionBoard:
    FEED = 7            # number of recent actions shown
    X, Y0, DY = 0.006, 0.715, 0.022
    TITLE_SIZE, LINE_SIZE = 0.048, 0.040
    BACK_ID, TEXT_ID, BACK_W, BACK_ALPHA = 0, 40, 60, 0.30   # higher label ids are drawn on top

    def __init__(self, robot, enabled=True, version="", mode=""):
        self.robot = robot
        self.on = bool(enabled) and hasattr(robot, "setLabel")
        self.version, self.mode = version, mode
        self.feed = collections.deque(maxlen=self.FEED)
        self.vlm_text = "waiting for first answer"
        self._next = -1.0
        if self.on:
            try:
                self.robot.setLabel(0, "", 0, 0, 0.1, WHITE, 0, "Arial")
            except Exception:           # not a supervisor after all
                self.on = False

    # ---- inputs ---------------------------------------------------------------------------
    def note_event(self, name, detail, t):
        style = EVENT_STYLE.get(name)
        if style:
            label, colour = style
            self._push(t, f"{label}: {detail}" if detail and name not in ("landed",) else label, colour)

    def note_flag(self, f, t):
        if f.get("type") == "survivor":
            cond = f.get("condition") or "?"
            self._push(t, f"SURVIVOR #{f['id']} ({cond}) -> {f.get('action')}", GREEN)
        elif f.get("type") == "hazard":
            self._push(t, f"HAZARD #{f['id']} {f.get('condition')} -> {f.get('action')}", RED)
        else:
            self._push(t, f"FLAG #{f['id']} {f.get('type')} -> {f.get('action')}", ORANGE)

    def note_vlm(self, tag, res):
        meta = res.get("_meta", {}) or {}
        lat = meta.get("latency")
        what = {"scan": "down-camera scan", "haz": "hazard check", "haz_locate": "hazard locate",
                "blocker": "what blocks the street", "flood": "flood check", "partial": "obstacle type",
                "locate": "locate person", "nav": "navigation", "low_crop": "zoomed close look",
                "low_detect": "close look (detector)", "low_reacq": "second look", "low_tiles": "re-centre",
                "low_triage": "triage (side view)"}.get(tag, "close look" if str(tag).startswith("low_") else tag)
        if "p_yes" in res:
            ans = f"{'P(water)' if tag == 'flood' else 'P(person)'}={float(res['p_yes']):.2f}"
        elif res.get("calibrated") or res.get("probs"):
            probs = res.get("calibrated") or res.get("probs")
            names = LETTER_NAMES.get(tag, {})
            top = sorted(probs.items(), key=lambda kv: -kv[1])[:2]
            ans = ", ".join(f"{names.get(k, k)} {v:.2f}" for k, v in top)
        elif "boxes" in res:
            ans = f"{len(res.get('boxes') or [])} box(es)"
        else:
            ans = "answered"
        self.vlm_text = f"{what}: {ans}" + (f"  ({lat:.2f}s)" if isinstance(lat, (int, float)) else "")

    def _push(self, t, text, colour):
        m, s = divmod(int(t), 60)
        self.feed.appendleft((f"{m:02d}:{s:02d}  {_short(text, 62)}", colour))

    # ---- drawing --------------------------------------------------------------------------
    def render(self, t, ap):
        """Redraw at most 4x per simulated second. `ap` is the autopilot (read-only use)."""
        if not self.on or t < self._next:
            return
        self._next = t + 0.25
        try:
            self._draw(t, ap)
        except Exception:
            pass                        # the board must never stop the drone

    def _draw(self, t, ap):
        sar = getattr(ap, "sar", None)
        flags = sar.flags if sar else []
        surv = sum(1 for f in flags if f.get("type") == "survivor")
        haz = sum(1 for f in flags if f.get("type") == "hazard")
        blk = sum(1 for f in flags if f.get("type") not in ("survivor", "hazard"))
        cov = sar.coverage() if sar and hasattr(sar, "coverage") else (0, 0)
        task = ap.task["stage"].replace("_", " ") if getattr(ap, "task", None) else "search streets"
        vlm = ap.vlm
        calls = getattr(ap, "_vlm_calls", 0)
        avg = ap._vlm_lat_sum / calls if calls else 0.0
        m, s = divmod(int(t), 60)
        lines = [
            (f"VLM SEARCH & RESCUE DRONE   {self.version}   mode: {self.mode}", WHITE, self.TITLE_SIZE),
            (f"time {m:02d}:{s:02d}   phase: {ap.phase}   doing: {task}   streets {cov[0]}/{cov[1]}", WHITE, self.LINE_SIZE),
            (f"survivors flagged {surv}    hazards {haz}    blocked streets {blk}", GREEN, self.LINE_SIZE),
            (f"VLM ({vlm.state if vlm else 'off'}): {self.vlm_text}   calls {calls}, avg {avg:.2f}s", CYAN, self.LINE_SIZE),
            ("recent actions:", GREY, self.LINE_SIZE),
        ]
        lines += [(txt, col, self.LINE_SIZE) for txt, col in self.feed]
        lines += [("", WHITE, self.LINE_SIZE)] * (5 + self.FEED - len(lines))
        for i, (txt, col, size) in enumerate(lines):
            # dark translucent strip behind each line so text stays readable over bright buildings/smoke
            self.robot.setLabel(self.BACK_ID + i, BLOCK * self.BACK_W if txt else "", self.X - 0.004,
                                self.Y0 + i * self.DY, self.LINE_SIZE, 0x101418, self.BACK_ALPHA, "Lucida Console")
            self.robot.setLabel(self.TEXT_ID + i, txt, self.X, self.Y0 + i * self.DY, size, col, 0.0, "Arial")
