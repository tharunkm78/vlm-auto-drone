"""Command parser and caption keyword rules."""
from command_parser import CommandParser
from survivor_text import mentions_person, triage


def test_commands():
    p = CommandParser()
    assert p.parse("call for extraction")["params"]["task"] == "request_extraction"
    assert p.parse("deliver water")["params"] == {"task": "deliver_payload", "item": "water"}
    assert p.parse("return to base")["params"]["return_home"] is True


def test_person_mentions_and_negation():
    assert mentions_person("A person lying on the road")
    assert not mentions_person("There is no person; grey asphalt.")
    assert not mentions_person("A street with cars and rubble")


def test_triage_priority():
    assert triage("a person lying partially covered by a concrete slab")[0] == "trapped"
    assert triage("a person lying on the ground next to water")[0] == "injured"
    assert triage("a person standing on top of a red car surrounded by water")[0] == "stranded"
    assert triage("a person standing on the street")[0] == "mobile"
