"""Jev sorts the questions, the router's rules keep the last word on stories, and any failure falls back to local."""
from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.nlu import jev as jev_module  # noqa: E402
from companion.nlu.jev import Jev, make_jev  # noqa: E402
from companion.nlu.router import Router, plain  # noqa: E402


def client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def reply(choice: str, **probabilities) -> httpx.Response:
    return httpx.Response(200, json={"answers": {"kind": {"choice": choice, "probabilities": probabilities}}})


def test_best_label_first_and_unlikely_ones_dropped():
    jev = Jev("k", client(lambda r: reply("LORE", NPC=0.3, LORE=0.6, STATS=0.1)))
    assert list(jev("who built blackreach")) == ["LORE", "NPC"]


@pytest.mark.parametrize("bad", [
    lambda r: httpx.Response(500), lambda r: httpx.Response(429), lambda r: httpx.Response(200, text="oops"),
    lambda r: httpx.Response(200, json=[]), lambda r: reply("NOT_A_LABEL", NOT_A_LABEL=1.0)])
def test_a_failure_means_local_and_is_not_retried_at_once(bad):
    calls = []
    jev = Jev("k", client(lambda r: calls.append(1) or bad(r)))
    assert jev("hello") is None and jev("hello again") is None
    assert len(calls) == 1


def test_offline_means_local():
    def down(request):
        raise httpx.ConnectError("no internet")
    assert Jev("k", client(down))("hello") is None


def test_no_key_or_switched_off_means_no_jev(monkeypatch, tmp_path):
    assert make_jev() is None                          # conftest.py switches it off for every test
    monkeypatch.delenv("FAHDON_JEV")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(jev_module, "ROOT", tmp_path)
    assert make_jev() is None
    (tmp_path / ".env").write_text("TYPESAFE_API_KEY =abc\n", encoding="utf-8")
    assert make_jev() is not None


def sort(text: str, picked: dict, last: list[str] = ()) -> tuple[list[str], bool]:
    r = Router.__new__(Router)
    r.last_intents, r.last_story, r.last_question = list(last), False, ""
    return r._sort_by(picked, plain(text), [], [])


@pytest.mark.parametrize("text,picked,intent,story", [
    ("Where am i in maine story line? Summarize", {"QUEST_DETAIL": 0.6, "PROGRESS_OVERVIEW": 0.3}, None, True),
    ("fill me in from day one", {"STORY": 0.98}, None, True),
    ("What is ur history?", {"STORY": 0.56, "CHITCHAT": 0.36}, "CHITCHAT", False),
    ("What is head in my journey", {"STORY": 0.64}, "NEXT_STEP", False),
    ("where was i", {"SURROUNDINGS": 0.6}, "PROGRESS_OVERVIEW", False),
    ("and how did that story end", {"LORE": 0.45, "STORY": 0.28}, "LORE", False),
    ("lol i killed the moon", {"CHITCHAT": 0.6, "STATS": 0.3}, "CHITCHAT", False)])
def test_rules_correct_jevs_known_mistakes(text, picked, intent, story):
    intents, is_story = sort(text, picked)
    assert is_story == story
    assert story or intents[0] == intent
    assert intent != "CHITCHAT" or intents == ["CHITCHAT"]
