"""'Tell me my whole story': recognised, told in order, complete, and about the player rather than Fahdon."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.facts.recipes import Evidence, EvidenceBuilder, _clip, _to_you  # noqa: E402
from companion.nlu.router import Router, plain, wants_story  # noqa: E402
from companion.orchestrator import story as telling  # noqa: E402
from companion.prompting.messages import facts_from  # noqa: E402


@pytest.mark.parametrize("question", [
    "sum marise the story i took from beginning to till now in main story line", "tell me my whole story so far",
    "recap my journey", "what happened in the main quest so far", "what have i done so far", "summarize my playthrough"])
def test_story_questions(question):
    assert wants_story(question, [])


@pytest.mark.parametrize("question,names", [
    ("where was i?", []), ("what should i do next", []), ("tell me the story of ysgramor from the beginning", ["Ysgramor"]),
    ("what happened in diplomatic immunity so far?", ["Diplomatic Immunity"]), ("what did i do last session?", []),
    ("who is delphine", ["Delphine"])])
def test_other_questions_are_not_stories(question, names):
    assert not wants_story(question, names)


def test_questlines_named_like_people_or_quests_still_count():
    assert wants_story("what have i done in the dragonborn questline?", ["Dragonborn"])
    assert wants_story("what have i done for the companions so far", ["The Companions"])


def router(last: list[str] = (), story: bool = False) -> Router:
    r = Router.__new__(Router)
    r.last_intents, r.last_story, r.last_question = list(last), story, "before"
    return r


@pytest.mark.parametrize("question,last", [
    ("explain from the start", ["PROGRESS_OVERVIEW"]), ("where am i in the main story? summarize", []),
    ("tell me everything i did since helgen", []), ("the whole thing pls", ["PROGRESS_OVERVIEW"])])
def test_loosely_worded_stories(question, last):
    assert router(last)._story(plain(question), [], [], True)


@pytest.mark.parametrize("question,last", [
    ("explain from the start", ["LORE"]), ("explain the dwemer from the beginning", ["PROGRESS_OVERVIEW"]), ("whats ur story from the beginning", []), ("tell me his whole story", ["NPC"]),
    ("the story of the night mother, start to end", []), ("when did i join the bards", []), ("where was i in the main story", []),
    ("what is head in my journey", []), ("did i finish that quest", [])])
def test_lookalikes_are_not_stories_even_if_the_judge_says_so(question, last):
    assert not router(last)._story(plain(question), [], [], True)


def test_a_silent_judge_leaves_the_follow_up_rule():
    assert router(["PROGRESS_OVERVIEW"])._story("explain from the beginning", [], [], False)
    assert not router(["LORE"])._story("explain from the beginning", [], [], False)


def quest(name: str, journal: str, done: bool = True):
    return SimpleNamespace(name=name, completed=done, latest_journal=lambda: journal,
                           state=SimpleNamespace(active_objectives=lambda: [1]), objective_texts=lambda ids: ["Meet Malborn"])


def story(n: int) -> Evidence:
    chapters = [quest(f"Quest {i}", f"I did deed number {i}. " + "It was a long road. " * 20, i < n) for i in range(1, n + 1)]
    line = SimpleNamespace(key="main_quest", title="Main Quest", step=n, total=17, current=chapters[-1], finished=False,
                           started=True, chapters=chapters)
    builder = EvidenceBuilder.__new__(EvidenceBuilder)
    builder.report = SimpleNamespace(storylines=[line], quests={}, completed_quests=lambda: [])
    ev = Evidence()
    ev.add("The player's character is Hilde.")
    builder.story_facts(ev)
    return ev


@pytest.mark.parametrize("n", [4, 8, 17])
def test_every_chapter_reaches_the_model_once_and_in_order(n):
    ev = story(n)
    parts = telling.parts_of(ev.chapters)
    assert [c for p in parts for c in p] == ev.chapters and len(ev.chapters) == n
    assert len(parts) <= telling.MAX_PARTS and all(parts)
    assert all(c in facts_from(ev) for c in ev.chapters)
    assert "NOT DONE YET" in ev.chapters[-1] and ev.story_now == ["Your next step is to meet Malborn."]


class Engine:
    """Answers with the given texts, in turn, and keeps what it was asked."""
    def __init__(self, *texts):
        self.texts, self.asked = list(texts), []

    def stream(self, messages, **_kw):
        self.asked.append(messages)
        yield self.texts.pop(0)


CHAPTERS = ["Main Quest, \"Unbound\" (finished): You escaped your execution at Helgen.",
            "Main Quest, \"Bleak Falls Barrow\" (finished): You fetched the Dragonstone for Farengar.",
            "Main Quest, \"The Horn\" (NOT DONE YET, this is where you are now): Arngeir sent you to Ustengrav."]


def test_a_bad_part_is_told_again_and_the_story_continues():
    ev = Evidence(chapters=CHAPTERS, story_now=["Now, the next step is to find the Horn."])
    good = "escaped your execution at Helgen. Then Farengar wanted the Dragonstone from Bleak Falls."
    engine = Engine("escaped. Let's start there.", good, "Arngeir sent you to Ustengrav for the Horn.")
    text = "".join(telling.tell(engine, "tell me my story", ev, 1, None))
    assert text == ("From the beginning, then. You " + good +
                    " Then Arngeir sent you to Ustengrav for the Horn. Now, the next step is to find the Horn.")
    assert [m["role"] for m in engine.asked[2]] == ["system", "user", "assistant"]
    assert good in engine.asked[2][-1]["content"]                                 # continues his own words
    assert "Arngeir" not in engine.asked[0][0]["content"]                         # can't tell what he isn't shown


def test_faults_in_a_part():
    ok = "You escaped your execution at Helgen. Then you brought Farengar the Dragonstone."
    assert telling.faults(ok, CHAPTERS[:2]) == []
    assert any("left out" in f for f in telling.faults("You escaped your execution at Helgen.", CHAPTERS[:2]))
    assert any("Winterhold" in f for f in telling.faults(ok + " Then you joined Winterhold.", CHAPTERS[:2]))
    assert any("draugr" in f for f in telling.faults(ok + " Then you killed the draugr king.", CHAPTERS[:2]))
    assert any("still" in f for f in telling.faults(ok + " You're standing now in Helgen.", CHAPTERS[:2]))
    assert telling.your_deeds("You escaped my execution, my friend.", CHAPTERS[0]) == "You escaped your execution, my friend."


def test_the_journal_speaks_to_the_player():
    assert _to_you("I have escaped my execution. I was free, and they attacked us. We won.") == \
        "You have escaped your execution. You were free, and they attacked you. You won."


def test_parts_end_on_whole_sentences_without_closing_chatter():
    text = "You killed the dragon. That's all I can give you. Want the rest? And then you we"
    assert telling.tidy(text) == "You killed the dragon."
    assert _clip("One. Two. Three.", 9) == "One. Two."
