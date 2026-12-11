"""Lore question handling: spelling correction, filler words, discovery mode (no Groq calls)."""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import pytest

os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.facts.recipes import EvidenceBuilder  # noqa: E402
from companion.nlu.speller import Speller  # noqa: E402

GAME_DATA = Path(r"D:\Games\TES - Skyrim - Anniversary Edition\Data")


def test_speller_on_a_small_vocabulary():
    sp = Speller({"elder": 50, "scrolls": 40, "schools": 3, "dwemer": 30, "falmer": 20, "tell": 90, "me": 99})
    assert sp.correct("elderscrools") == "elder scrolls"       # split + tie goes to the more common word
    assert sp.correct("dwemr") == "dwemer"
    assert sp.correct("falmers") == "falmers"                   # plural of a known word is left alone
    assert sp.correct("tellme") == "tell me"
    assert sp.correct("Who is it?") == "Who is it?"            # short / known words untouched


def test_topic_of_discovery_requests():
    assert EvidenceBuilder.topic_of("Tell me a cool fact about Elder Scrolls lore") == ""
    assert EvidenceBuilder.topic_of("surprise me") == ""
    assert EvidenceBuilder.topic_of("tell me a cool fact about vampires") == "vampires"


@lru_cache(maxsize=1)
def session():
    from companion.discovery import discover
    from companion.orchestrator.session import Session
    return Session(discover(), progress=lambda m: None)


needs_game = pytest.mark.skipif(not GAME_DATA.is_dir(), reason="game data not present")


@needs_game
@pytest.mark.parametrize("question, intent", [
    ("surprise me", "DISCOVERY"),
    ("Tell me a cool fact about elderscrools lore", "DISCOVERY"),
    ("what happend to the dwemr", "LORE"),
])
def test_routing_after_spelling_correction(question, intent):
    s = session()
    u = s.router.understand(s.speller.correct(question))
    assert intent in u.intents
    if intent == "DISCOVERY":
        assert not set(u.intents) & {"PROGRESS_OVERVIEW", "CHITCHAT"}


@needs_game
def test_discovery_gives_written_lore_and_does_not_repeat():
    s = session()
    u = s.router.understand("surprise me")
    first = s.builder.build(u).lore
    second = s.builder.build(u).lore
    assert first and second
    assert all(h.chunk.kind in ("loading_screen", "book") for h in first)
    assert not {h.chunk.id for h in first} & {h.chunk.id for h in second}


@needs_game
def test_typo_question_finds_dwemer_books():
    s = session()
    q = s.speller.correct("what happend to the dwemr")
    ev = s.builder.build(s.router.understand(q))
    titles = " ".join(h.chunk.title for h in ev.lore)
    assert "Dwarves" in titles or "Dwemer" in titles
