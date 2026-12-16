"""What Fahdon's local model is given: persona, memory, facts and the plain conversation, within its context."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.facts.recipes import Evidence  # noqa: E402
from companion.memory import WINDOW  # noqa: E402
from companion.prompting.messages import CTX_TOKENS, HISTORY_TURNS, REPLY_TOKENS, _tokens, build_messages  # noqa: E402


def evidence(n: int = 3) -> Evidence:
    ev = Evidence()
    for i in range(n):
        ev.add(f"Fact number {i}: the player has walked a long road through Skyrim.")
    return ev


def test_persona_memory_and_facts_are_all_there():
    msgs = build_messages("who are u", evidence(), 1, [("hi", "Hello there.")],
                          memory=["The player named their sword Gutripper."])
    system = msgs[0]["content"]
    assert "Nord scholar of the College of Winterhold" in system
    assert "The player named their sword Gutripper." in system and "Fact number 0" in system
    assert "[F1]" not in system and "<facts>" not in system
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[-1]["content"] == "who are u"                    # the plain question, nothing wrapped around it


def test_spoiler_level_reaches_the_persona():
    for level, name in enumerate(("none", "hints", "directions", "full")):
        assert f"spoiler setting is: {name}." in build_messages("?", Evidence(), level, [])[0]["content"]


def test_window_matches_the_memory():
    assert HISTORY_TURNS == WINDOW


def test_long_talks_stay_within_the_context():
    msgs = build_messages("Where was I?", evidence(60), 1, [("question " * 200, "answer " * 100)] * 20)
    assert sum(_tokens(m["content"]) for m in msgs) <= CTX_TOKENS - REPLY_TOKENS
