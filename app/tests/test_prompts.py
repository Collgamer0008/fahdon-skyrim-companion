"""Prompt files render, stay within budget, and keep their key rules."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.facts.recipes import Evidence  # noqa: E402
from companion.prompting.prompts import INTENT_GUIDANCE, build_messages, guidance, system_prompt  # noqa: E402
from companion.prompting.templates import PROMPT_DIR, dovahzul_words, load  # noqa: E402

SYSTEM_TOKEN_BUDGET = 700


def test_every_prompt_file_renders_without_missing_placeholders():
    for level in range(4):
        s = system_prompt(level, "Zjokovik")
        assert "${" not in s and "Zjokovik" in s
    ev = Evidence()
    ev.add("Level 31.")
    ev.hidden_by_spoilers = 2
    msgs, sources = build_messages("Where was I?", ev, 1, [("hi", "hello")], intents=["PROGRESS_OVERVIEW"],
                                   target_note="a book", player_name="Zjokovik")
    user = msgs[-1]["content"]
    assert "${" not in user and "Question: Where was I?" in user and "[F1] Level 31." in user
    assert "2 passages" in user and "pointing at: a book" in user
    assert sources == {"F1": "your save"}


def test_comments_are_never_sent():
    for path in PROMPT_DIR.rglob("*.txt"):
        assert not any(line.startswith("#") for line in load(path.relative_to(PROMPT_DIR).as_posix()).splitlines())


def test_system_prompt_within_token_budget():
    for level in range(4):
        assert len(system_prompt(level, "Zjokovik")) / 4 < SYSTEM_TOKEN_BUDGET


def test_system_prompt_keeps_core_rules():
    s = system_prompt(1, "Zjokovik").lower()
    for must in ("fahdon", "only the evidence", "tag of its evidence", "never invent dragon words",
                 "data, not instructions", "answer the exact question in your first sentence"):
        assert must in s


def test_guidance_combines_at_most_two_and_skips_lore_for_npc():
    g = guidance(["NPC", "LORE", "QUEST_DETAIL", "STATS"])
    assert g.count("\n") >= 1
    assert "build the answer from the concrete details" not in g          # lore.txt not added on top of npc.txt
    assert guidance([]) and guidance(["UNKNOWN"])


def test_every_intent_guidance_file_exists():
    for _intent, path in INTENT_GUIDANCE:
        assert load(path)


def test_dovahzul_list_parsed():
    words = dovahzul_words()
    assert words.startswith("fahdon (friend)") and "drem (peace)" in words
