"""Guide pack: aligning a quest's objectives to walkthrough sections and finding the player's step."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.guide.pack import GuideEntry, Objective, _walkthrough  # noqa: E402

# Shaped like Blood on the Ice: "Talk to Jorleif" is objective 30 *and* objective 90.
OBJECTIVES = [("Question the witnesses", 10), ("Talk to Jorleif", 30), ("Get access to Hjerim", 50),
              ("Look for clues", 60), ("Talk to Jorleif", 90), ("Catch the killer", 110)]
SECTIONS = [
    {"heading": "A Killer on the Loose", "text": "Question the witnesses at the graveyard, then talk to Jorleif "
                                                 "in the Palace of the Kings."},
    {"heading": "Hjerim", "text": "Get access to Hjerim by buying it or picking the lock. Look for clues inside."},
    {"heading": "Follow Your Instincts", "text": "Return and talk to Jorleif about the amulet you found."},
    {"heading": "Catch the Killer!", "text": "Catch the killer in the Hall of the Dead at night."},
]


def entry() -> GuideEntry:
    obs = [Objective(idx, text, order) for order, (text, idx) in enumerate(OBJECTIVES)]
    return GuideEntry("Blood on the Ice", "https://en.uesp.net/wiki/Skyrim:Blood_on_the_Ice", ["MS11"], {}, obs,
                      SECTIONS, ["Talk to the guard.", "Search Hjerim for evidence.", "Catch the killer."])


def player(active: list[int], done: list[int] = (), active_texts: list[str] = ()):
    state = SimpleNamespace(active_objectives=lambda: list(active), completed_objectives=lambda: list(done))
    return SimpleNamespace(state=state, objective_texts=lambda idx: list(active_texts))


def test_alignment_is_monotonic_even_when_an_objective_repeats():
    a = entry().alignment()
    assert a[1] == 0            # first "Talk to Jorleif" -> first section
    assert a[4] == 2            # second "Talk to Jorleif" -> later section, not back to the first
    assert a[5] == 3


def test_current_section_follows_the_players_objective():
    e = entry()
    assert e.current_section(player([60])) == 1            # Look for clues -> Hjerim
    assert e.current_section(player([90])) == 2            # second Jorleif talk
    assert e.current_section(player([], done=[10, 30])) == 0


def test_current_quick_step():
    assert entry().current_quick(player([50], active_texts=["Search Hjerim"])) == 1
    assert entry().current_quick(player([110], active_texts=["Catch the killer"])) == 2


def test_mention_score_ignores_shared_filler_words():
    from companion.guide.pack import mention_score
    assert mention_score("Talk to Jorleif", "Get access to Hjerim. Look for clues inside.") == 0
    assert mention_score("Look for clues", "Look for clues inside.") == 100
    assert mention_score("Talk to Jorleif", "Return and talk to Jorleif about the amulet.") == 100


def test_walkthrough_split_from_export_sections():
    sections = [{"heading": "Quick Walkthrough", "level": 2, "text": "- Do A.\n- Do B."},
                {"heading": "Detailed Walkthrough", "level": 2, "text": ""},
                {"heading": "Part One", "level": 3, "text": "Go there."},
                {"heading": "Part Two", "level": 3, "text": "Then here."},
                {"heading": "Bugs", "level": 2, "text": "Some bug."}]
    detailed, quick = _walkthrough(sections)
    assert [s["heading"] for s in detailed] == ["Part One", "Part Two"]
    assert quick == ["Do A.", "Do B."]
