"""Unit tests for the streaming guard (no game files or API needed)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.guards.streaming import SPOILER_PLACEHOLDER, StreamGuard  # noqa: E402


def run(guard: StreamGuard, text: str, step: int = 3) -> str:
    return "".join(guard.filter(text[i:i + step] for i in range(0, len(text), step)))


def test_invalid_citations_removed_valid_kept():
    g = StreamGuard({"F1", "L2"}, [])
    out = run(g, "You are level 31 [F1]. Dwemer vanished [L2, L9]. Made up [F7].")
    assert "[F1]" in out and "[L2]" in out
    assert "L9" not in out and "F7" not in out
    assert g.used_tags == ["F1", "L2"] and g.removed_tags == 2


def test_spoiler_sentence_replaced_once():
    g = StreamGuard(set(), ["Alduin's Bane", "The Fallen"])
    out = run(g, "Go to Solitude. Later you will do Alduin's Bane. Then The Fallen happens. Good luck.")
    assert "Alduin's Bane" not in out and "The Fallen" not in out
    assert out.count(SPOILER_PLACEHOLDER) == 1
    assert "Go to Solitude." in out and "Good luck." in out


def test_spoiler_match_is_case_sensitive():
    g = StreamGuard(set(), ["Awakening"])
    out = run(g, "Your awakening as Dragonborn began at Helgen.")
    assert "awakening" in out


def test_zero_width_characters_inside_citations_are_removed():
    g = StreamGuard({"F2"}, [])
    out = run(g, "It is late [​F2​].")
    assert out.strip() == "It is late [F2]." and g.used_tags == ["F2"]


def test_in_game_text_hides_citations_but_remembers_them():
    g = StreamGuard({"F1", "L2"}, [], hide_citations=True)
    out = run(g, "You're in Bloodskal Barrow [F1]. The Dwemer vanished [L2, F1].")
    assert out.strip() == "You're in Bloodskal Barrow. The Dwemer vanished."
    assert g.used_tags == ["F1", "L2"]


def test_trailing_text_without_punctuation_is_flushed():
    g = StreamGuard({"F1"}, [])
    assert run(g, "Level 31 [F1]") == "Level 31 [F1]"


def test_gpt_oss_citation_styles_are_normalised():
    # found by eval/answers: gpt-oss cites as 【L5】 or "[ L2]", which used to slip past the guard
    g = StreamGuard({"L2", "L5"}, [])
    out = run(g, "They vanished overnight【L5】. Time broke [ L2]. Invented 【L9】.")
    assert "[L5]" in out and "[L2]" in out and "L9" not in out and "【" not in out
    assert g.used_tags == ["L5", "L2"] and g.removed_tags == 1
