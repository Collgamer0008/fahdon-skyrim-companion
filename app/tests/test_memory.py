"""Fahdon's memory: verification of notes, compaction, pruning, persistence and forgetting (no model needed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.memory import BATCH, NOTES_CHARS, WINDOW, Memory, supported, verify, worth_keeping  # noqa: E402

SRC = ("lets call my horse Shadowmere Jr\nA fine name. He'll outlive us both, at that price.\n"
       "i'm siding with the empire\nThen the Empire it is. I won't pretend I'd have chosen it.\n"
       "i have like 40 cheese wheels lol\nForty wheels. You're a walking cellar.")


def test_verify_accepts_grounded_notes():
    assert verify("The player named their horse Shadowmere Jr.", SRC)
    assert verify("The player sided with the Empire.", SRC)
    assert verify("The player carries 40 cheese wheels.", SRC)


def test_verify_rejects_invented_names_numbers_and_details():
    assert not verify("The player named their horse Frost.", SRC)                  # name not in the lines
    assert not verify("The player carries 50 cheese wheels.", SRC)                 # wrong number
    assert not verify("The player sided with the Stormcloaks.", SRC)               # wrong side
    assert not verify("The player fears dragons and hates mountains greatly.", SRC)  # content not in the lines


def _fake(notes):
    def summarize(msgs):
        summarize.calls.append(msgs)
        return json.dumps({"notes": notes})
    summarize.calls = []
    return summarize


def test_compaction_keeps_window_and_adds_only_verified_notes(tmp_path):
    fake = _fake([{"text": "The player named their horse Shadowmere Jr.", "kind": "name", "refs": [1]},
                  {"text": "The player named their horse Frost.", "kind": "name", "refs": [1]}])
    m = Memory("Hilde", fake, root=tmp_path, background=False)
    m.record("lets call my horse Shadowmere Jr", "A fine name.")
    for i in range(WINDOW + BATCH - 1):
        m.record(f"question {i}", f"answer {i}")
    assert len(fake.calls) == 1                                    # compacted once BATCH fell out of the window
    assert m.note_texts() == ["The player named their horse Shadowmere Jr."]   # "Frost" was invented: dropped
    assert len(m.history()) == WINDOW                               # the window is intact, word for word
    assert "[1] Player: lets call my horse Shadowmere Jr" in fake.calls[0][1]["content"]


def test_persists_across_sessions_and_forgets(tmp_path):
    fake = _fake([{"text": "The player sided with the Empire.", "kind": "decision", "refs": [1]}])
    m = Memory("Hilde", fake, root=tmp_path, background=False)
    m.record("i'm siding with the empire", "Then the Empire it is.")
    for i in range(WINDOW + BATCH - 1):
        m.record(f"q{i}", f"a{i}")
    again = Memory("Hilde", None, root=tmp_path)                   # next play session
    assert again.note_texts() == ["The player sided with the Empire."]
    assert again.history() == m.history()
    again.forget()
    assert again.note_texts() == [] and again.history() == []
    assert Memory("Hilde", None, root=tmp_path).note_texts() == []  # gone from disk too
    assert Memory("Other", None, root=tmp_path).note_texts() == []  # per character


def test_failed_summary_keeps_lines_for_later(tmp_path):
    m = Memory("Hilde", lambda msgs: "not json at all", root=tmp_path, background=False)
    for i in range(WINDOW + BATCH):
        m.record(f"q{i}", f"a{i}")
    assert len(m.history()) == WINDOW + BATCH                      # nothing lost; retried after the next turn
    assert m.note_texts() == []


def test_prune_drops_least_important_oldest_first(tmp_path):
    m = Memory("Hilde", None, root=tmp_path)
    m.notes = [{"text": "The player promised to find his real name. " * 3, "kind": "promise", "at": 1}] + \
              [{"text": f"A running joke about cheese number {i}, told at length to pass the time.", "kind": "joke",
                "at": 2 + i} for i in range(40)]
    m._prune()
    assert sum(len(n["text"]) + 3 for n in m.notes) <= NOTES_CHARS
    assert m.notes[0]["kind"] == "promise"                         # promises outlive jokes
    assert m.notes[-1]["text"].endswith("39, told at length to pass the time.")   # newest jokes kept first


def test_forget_command_in_session_is_recognised():
    from companion.orchestrator.session import FORGET_COMMANDS
    assert "/forget" in FORGET_COMMANDS


# ---- his own mistakes must not become memories (found in real play, 2026-12-16) ----
def test_fahdons_claims_are_never_kept():
    for text, kind in [("Fahdon claims Hermaeus Mora is dead.", "other"),
                       ("Fahdon identifies the amulet as the Gauldur Amulet located in Saarthal.", "other"),
                       ("Fahdon notes the player was last saved at Raven Rock Mine, level 31.", "other"),
                       ("Fahdon describes himself as half-human, a scholar.", "player"),
                       ("Fahdon plans to find the amulet before the reavers get close.", "promise"),
                       ("Hermaeus Mora is dead.", "other")]:
        assert not worth_keeping(text, kind), text
    assert worth_keeping("Fahdon promised to warn the player about spider webs.", "promise")
    assert worth_keeping("Fahdon did not know the last Dwemer king's name.", "unknown")


def test_a_note_about_the_player_needs_the_players_own_words():
    said_by_him = [{"q": "where was i", "a": "You sided with the Empire, and you still owe Saarthal a visit."}]
    said_by_player = [{"q": "i sided with the empire btw", "a": "Then the Empire it is."}]
    assert not supported("The player sided with the Empire.", "decision", said_by_him)
    assert supported("The player sided with the Empire.", "decision", said_by_player)
    assert supported("The player's character is called Brynja.", "name",
                     [{"q": "my characters name is brynja btw", "a": "Brynja. A good Nord name."}])


def test_wrong_notes_from_before_are_dropped_on_load(tmp_path):
    (tmp_path / "Hilde.json").write_text(json.dumps({"version": 1, "next_no": 9, "recent": [], "notes": [
        {"text": "Fahdon claims Hermaeus Mora is dead.", "kind": "other"},
        {"text": "The player named their sword Gutripper.", "kind": "name"}]}), encoding="utf-8")
    assert Memory("Hilde", None, root=tmp_path).note_texts() == ["The player named their sword Gutripper."]


def _notes_with(tmp_path, matters, *notes):
    data = json.dumps({"notes": [{"text": t, "kind": k, "refs": [1]} for t, k in notes]})
    m = Memory("Hilde", lambda msgs: data, root=tmp_path, background=False, matters=matters)
    m.record("my horse is Biscuit, and I ate a sweetroll", "Good.")
    for _ in range(WINDOW + BATCH):
        m.record("hm", "Yes.")
    return m.note_texts()


HORSE, ROLL = ("The player's horse is Biscuit.", "name"), ("The player ate a sweetroll.", "player")


def test_jev_decides_which_true_notes_are_kept(tmp_path):
    asked = []

    def matters(note, said, check):
        asked.append((note, said))
        return "horse" in note

    kept = _notes_with(tmp_path, matters, HORSE, ROLL, ("The player owns Breezehome.", "player"))
    assert kept == [HORSE[0]]
    assert (ROLL[0], "my horse is Biscuit, and I ate a sweetroll") in asked
    assert not any("Breezehome" in note for note, _ in asked)         # a name nobody said: dropped before Jev sees it


def test_jev_may_accept_a_true_note_in_other_words(tmp_path):
    other_words = ("The player owns a steed known as Biscuit.", "player")
    assert _notes_with(tmp_path, lambda note, said, check: True, other_words) == [other_words[0]]
    assert _notes_with(tmp_path / "b", None, other_words) == []      # the word check alone can't tell


def test_word_check_matches_hates_with_hate():
    assert verify("The player hates mages.", "i really hate mages btw")


def test_rules_decide_when_jev_cannot(tmp_path):
    joke = ("The player claims to have eaten a sweetroll.", "player")
    assert _notes_with(tmp_path, lambda note, said, check: None, HORSE, joke) == [HORSE[0]]
