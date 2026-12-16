"""Unit tests for the streaming guard (no game files or API needed)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.guards.streaming import SPOILER_PLACEHOLDER, StreamGuard  # noqa: E402


def run(guard: StreamGuard, text: str, step: int = 3) -> str:
    return "".join(guard.filter(text[i:i + step] for i in range(0, len(text), step)))


def test_citation_tags_are_stripped():
    g = StreamGuard([])
    out = run(g, "You are level 31 [F1]. Dwemer vanished [L2, L9]. Keep [this] though.")
    assert out.strip() == "You are level 31. Dwemer vanished. Keep [this] though." and g.removed_tags == 2


def test_spoiler_sentence_replaced_once():
    g = StreamGuard(["Alduin's Bane", "The Fallen"])
    out = run(g, "Go to Solitude. Later you will do Alduin's Bane. Then The Fallen happens. Good luck.")
    assert "Alduin's Bane" not in out and "The Fallen" not in out
    assert out.count(SPOILER_PLACEHOLDER) == 1
    assert "Go to Solitude." in out and "Good luck." in out


def test_spoiler_match_is_case_sensitive():
    g = StreamGuard(["Awakening"])
    out = run(g, "Your awakening as Dragonborn began at Helgen.")
    assert "awakening" in out


def test_zero_width_and_odd_bracket_citations_are_stripped():
    # gpt-oss writes 【L5】, "[ L2]" and zero-width characters inside tags
    g = StreamGuard([])
    out = run(g, "It is late [\u200bF2\u200b]. They vanished overnight【L5】. Time broke [ L2].")
    assert out.strip() == "It is late. They vanished overnight. Time broke."


def test_markdown_is_removed():
    assert run(StreamGuard([]), "The **Dwemer** vanished.").strip() == "The Dwemer vanished."


def test_trailing_text_without_punctuation_is_flushed():
    assert run(StreamGuard([]), "Level 31") == "Level 31"
