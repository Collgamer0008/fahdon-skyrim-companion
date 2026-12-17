"""Questions about the player's own game: the answer comes from the save, not from the model's imagination."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.facts.recipes import Evidence, EvidenceBuilder, introduction  # noqa: E402
from companion.guards import habits  # noqa: E402
from companion.memory import useful  # noqa: E402
from companion.nlu.router import EntityLinker, Router, Understanding, plain  # noqa: E402
from companion.world.store import Entity  # noqa: E402
from companion.orchestrator import story  # noqa: E402
from companion.orchestrator.lead import answer, remark_from, write_lead  # noqa: E402


def quest(edid: str, name: str, *goals: str):
    return NS(name=name, status="in progress", quest=NS(formkey=("Skyrim.esm", hash(edid)), editor_id=edid),
              state=NS(active_objectives=lambda: goals), objective_texts=lambda ids: list(ids))


MAIN, BARROW = quest("MQ201", "Diplomatic Immunity", "Meet Malborn in Solitude"), quest("DLC2", "The Final Descent", "Escape Bloodskal Barrow")
REPORT = NS(save=NS(header=NS(player_location="Raven Rock Mine")), quests={}, active_quests=lambda: [MAIN, BARROW],
            storylines=[NS(key="main_quest", title="Main Quest", started=True, finished=False, current=MAIN, step=8, total=17)])
SESSIONS = [NS(events=[], entries=[NS(save=NS(location="Bloodskal Barrow"))])]


def lead_for(question: str, *intents: str, scene=None, turn=0, sessions=SESSIONS, **kw) -> str | None:
    u = Understanding(question, list(intents), {}, **kw)
    return write_lead(plain(question), u, REPORT, sessions, scene, lambda qp: "Meet Malborn and hand him your gear.", turn)


@pytest.mark.parametrize("turn", [0, 1])
def test_where_was_i_names_the_place_the_nearby_task_and_the_main_story(turn):
    text = lead_for("I have nt played in a long time. Where was I?", "PROGRESS_OVERVIEW", turn=turn)
    for part in ("Raven Rock Mine", "escape Bloodskal Barrow", "Diplomatic Immunity", "step 8 of 17", "meet Malborn in Solitude"):
        assert part in text


def test_main_story_question_stays_on_the_main_story():
    text = lead_for("In the main story line where was i?", "PROGRESS_OVERVIEW", questline_types=[1])
    assert "Malborn" in text and "Bloodskal" not in text and "Raven Rock" not in text


def test_whats_ahead_and_hints():
    assert "meet Malborn in Solitude" in lead_for("what is head in my journey", "NEXT_STEP")
    assert lead_for("give me a hint", "NEXT_STEP") == "A hint, then: meet Malborn and hand him your gear."


@pytest.mark.parametrize("question,intents,kw", [
    ("tell me my whole story", ["PROGRESS_OVERVIEW"], {"story": True}), ("which guilds did i finish", ["PROGRESS_OVERVIEW"], {}),
    ("who is delphine", ["NPC"], {}), ("what next for the companions", ["NEXT_STEP"], {"questline_types": [5]}),
    ("how do i find malborn", ["GUIDE", "NEXT_STEP"], {})])
def test_other_questions_are_left_to_him(question, intents, kw):
    assert lead_for(question, *intents, **kw) is None


def test_in_game_he_uses_the_live_goal():
    assert lead_for("what next", "NEXT_STEP", scene={"goal": {"objective": "Meet Malborn", "metres": 40}}) is None


def test_the_remark_may_not_add_facts():
    names = {"Malborn", "Solitude"}
    for bad in ("Malborn is waiting for you.", "She suspects the worst.", "You have eight steps and 3 days left.",
                "I won't tell you more than that.", "The road to Markarth is long.", "Bring a warm"):
        assert remark_from(bad, names) == ""
    assert remark_from("Malborn is waiting. ...Dress warmly, friend. Go now.", names) == "Dress warmly, friend."


def test_the_lead_is_said_even_if_no_remark_is_usable():
    engine = NS(stream=lambda msgs, **kw: iter(["Malborn's manor is guarded."]))
    assert "".join(answer(engine, [{"content": "x"}], "You have to meet Malborn.", None)) == "You have to meet Malborn."


def stats_for(question: str) -> str:
    b = EvidenceBuilder.__new__(EvidenceBuilder)
    b.report = NS(stats={"Undead Killed": 310, "People Killed": 205, "Daedra Killed": 31, "Dragon Souls Collected": 9, "Gold Found": 51200})
    ev = Evidence()
    b.stats(ev, question)
    return " ".join(f.text for f in ev.facts)


def test_an_uncounted_number_is_never_replaced_by_another():
    dragons = stats_for("how many dragons have i killed")
    assert "no count" in dragons and "9 dragon souls" in dragons and "310" not in dragons
    assert "no count" in stats_for("how many bears did i kill")
    assert "Undead Killed: 310" in stats_for("how many undead killed") and "205" not in stats_for("how many undead killed")
    assert "Gold Found: 51200" in stats_for("how much gold have i found")


@pytest.mark.parametrize("question,expected", [
    ("how many dragons have i killed", "you've absorbed 9"), ("how many people have i killed", "By my tally, 205 people killed."),
    ("how much gold did i find", "By my tally, 51,200 gold found."), ("how many bears did i kill", "No one kept a tally of exactly that.")])
def test_counts_are_written_from_the_save(question, expected):
    b = EvidenceBuilder.__new__(EvidenceBuilder)
    b.report = NS(stats={"Undead Killed": 310, "People Killed": 205, "Dragon Souls Collected": 9, "Gold Found": 51200})
    ev = Evidence()
    b.stats(ev, question)
    assert expected in ev.lead


def test_who_someone_is_without_what_happens():
    assert introduction("__NOTOC__ Mara is one of the few surviving Blades of the Great War and the Grandmaster of the order "
                        "when it was reformed during Alduin's return. She was born in 4E 145.") == (
        "Mara is one of the few surviving Blades of the Great War.")
    assert introduction('"A quote." Fark was the Court Wizard of the Jarl in 4E 201, and assisted him. He would later die.') == (
        "Fark was the Court Wizard of the Jarl, and assisted him.")
    assert introduction("Borg killed the High King.") == ""


def test_a_story_part_he_cannot_tell_cleanly_comes_from_the_journal():
    chapters = ['The quest "Unbound" (finished): You have escaped both your execution and a dragon attack at Helgen.',
                'The quest "Before the Storm" (finished): Alvor asked you to warn the Jarl of Whiterun about the dragon.',
                'The quest "Bleak Falls Barrow" (NOT DONE YET, this is where you are now): Farengar wants the Dragonstone.']
    ev = Evidence(chapters=chapters, story_now=["Your next step is to find the Dragonstone."])
    engine = NS(stream=lambda msgs, **kw: iter([" found the dragon who had killed your family, and I carried you off."]))
    text = "".join(story.tell(engine, "tell me my story", ev, 1, None))
    assert "family" not in text and "carried" not in text
    assert text.startswith("From the beginning, then. You have escaped") and text.endswith("find the Dragonstone.")
    assert "Then came Before the Storm. Alvor asked you" in text and "Now you are on Bleak Falls Barrow." in text


def test_people_can_be_called_by_first_name():
    npc = lambda i, name: Entity(("Skyrim.esm", i), "npc", None, name)          # noqa: E731
    linker = EntityLinker([npc(1, "Farengar Secret-Fire"), npc(2, "Night Mother"), npc(3, "Vignar Gray-Mane"), npc(4, "Vignar the Other")],
                          set(), {"night", "mother"})
    assert [le.entity.name for le in linker.link("who is farengar")] == ["Farengar Secret-Fire"]
    assert linker.link("good night") == [] and linker.link("who is vignar") == []


def test_small_talk_gets_no_quests():
    b = EvidenceBuilder.__new__(EvidenceBuilder)
    b.report = NS(save=NS(header=NS(player_name="Hilde", player_race="NordRace", player_sex=1, player_level=31)))
    b.scene = None
    ev = b.build(Understanding("hi", ["CHITCHAT"], {}))
    assert [f.text for f in ev.facts] == ["The player's character is Hilde, a Nord woman, level 31."]


def test_ok_after_a_story_is_not_a_request_for_it_again():
    r = Router.__new__(Router)
    r.linker = NS(link=lambda q: [])
    r.jev = lambda *a: pytest.fail("nothing to ask Jev")
    r.last_story = True
    for q in ("Ok", "thanks bro", "No", "hi"):
        u = r.understand(q)
        assert u.intents == ["CHITCHAT"] and not u.story


def test_stock_phrases_are_dropped_once_used():
    recent = ["Fine. ...Keep walking."]
    assert list(habits.fresh(["I hear you. ", "...Keep moving, friend."], recent)) == ["I hear you. "]
    assert list(habits.fresh(["...Keep walking."], recent)) == ["Keep walking."]          # never an empty answer
    assert list(habits.fresh(["Keep walking. "], ["Good."])) == ["Keep walking. "]        # fine the first time
    assert habits.for_history("I do. ...Are you testing me?") == "I do."


def test_only_notes_that_matter_later():
    for text, kind in [("The player claims to eat rocks and goblins.", "player"), ("Fahdon does not know the word \"wifi\".", "unknown"),
                       ("Fahdon promises to stay near while the player wanders.", "promise"),
                       ("The player claims to have killed the moon.", "player"), ("The player has not played in a long time.", "player")]:
        assert not useful(text, kind), text
    for text, kind in [("The player is stuck in Bloodskal.", "player"), ("The player named their horse Frost.", "name"),
                       ("Fahdon promised to warn the player about spider webs.", "promise"),
                       ("The player plans to join the Companions.", "decision")]:
        assert useful(text, kind), text
