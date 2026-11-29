"""Action board (display only): draws labels via setLabel, never raises, ignores robots without supervisor rights."""
from autopilot.board import ActionBoard


class FakeSupervisor:
    def __init__(self):
        self.labels = {}

    def setLabel(self, i, text, x, y, size, colour, transparency, font):
        self.labels[i] = (text, colour)


class FakeSar:
    flags = [{"id": 1, "type": "survivor", "condition": "injured", "action": "call_medic"},
             {"id": 2, "type": "hazard", "condition": "fire", "action": "avoid"}]

    def coverage(self):
        return 3, 20


class FakeVLM:
    state = "ready"


class FakeAutopilot:
    sar, vlm, task, phase = FakeSar(), FakeVLM(), {"stage": "side_move"}, "mission"
    _vlm_calls, _vlm_lat_sum = 4, 0.6


def test_board_draws_status_and_feed():
    r = FakeSupervisor()
    b = ActionBoard(r, True, "MARK34-board", "full")
    b.note_flag(FakeSar.flags[0], 61.0)
    b.note_event("inspect_stop", "side_move: obstacle 1.1 m ahead", 62.0)
    b.note_event("intersection", "ignored", 63.0)
    b.note_vlm("scan", {"p_yes": 0.44, "_meta": {"latency": 0.13}})
    b.render(64.0, FakeAutopilot())
    text = " | ".join(t for t, _ in r.labels.values())
    assert "survivors flagged 1" in text and "hazards 1" in text and "streets 3/20" in text
    assert "side move" in text and "P(person)=0.44" in text
    assert "SAFETY STOP" in r.labels[45][0] and "SURVIVOR #1" in r.labels[46][0]   # newest first
    assert "ignored" not in text


def test_board_off_without_supervisor_and_never_raises():
    class PlainRobot:
        pass
    b = ActionBoard(PlainRobot(), True)
    assert not b.on
    b.render(1.0, None)                              # no exception
    r = FakeSupervisor()
    b2 = ActionBoard(r, True)
    b2.render(1.0, object())                         # broken autopilot object: swallowed
