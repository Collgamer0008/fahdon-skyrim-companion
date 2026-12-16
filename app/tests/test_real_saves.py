"""Golden tests against the author's real saves (skipped when the game or saves aren't present)."""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.facts.progress import build_report  # noqa: E402
from companion.formats.ess import read_save  # noqa: E402
from companion.formats.ess.globals import RefResolver  # noqa: E402
from companion.formats.ess.quest import decode_quest_state  # noqa: E402
from companion.formats.gamedata import GameData  # noqa: E402
from companion.world.quests import load_quests  # noqa: E402

GAME_DATA = Path(r"D:\Games\TES - Skyrim - Anniversary Edition\Data")
SAVES = Path.home() / "Documents" / "My Games" / "Skyrim Special Edition" / "Saves"
# Frozen copy: the game overwrites quicksave/autosave slots, so golden tests must not use the live folder.
LATEST = Path(__file__).resolve().parent / "fixtures" / "golden_level31.ess"

pytestmark = pytest.mark.skipif(not (GAME_DATA.is_dir() and LATEST.is_file()), reason="game data / saves not present")


@lru_cache(maxsize=1)
def game() -> GameData:
    return GameData(GAME_DATA)


@lru_cache(maxsize=1)
def latest_report():
    return build_report(read_save(LATEST), game())


def all_saves() -> list[Path]:
    return sorted(SAVES.glob("*.ess"))


def test_header():
    h = read_save(LATEST).header
    assert (h.player_name, h.player_level, h.player_race) == ("Zjokovik", 31, "NordRace")


@pytest.mark.parametrize("path", all_saves(), ids=lambda p: p.name[:30])
def test_every_quest_change_form_decodes_and_matches_definitions(path):
    save = read_save(path)
    res = RefResolver(save)
    quests = load_quests(game(), save.plugins + save.light_plugins)
    for cf in save.change_forms:
        if cf.form_type != 8:
            continue
        q = quests[res.resolve(cf.refid)]
        st = decode_quest_state(cf)
        assert set(st.stages) <= {s.index for s in q.stages}, q.editor_id
        assert set(st.objectives) <= {o.index for o in q.objectives}, q.editor_id
        assert set(st.alias_fills) <= {a.id for a in q.aliases}, q.editor_id


def test_storyline_positions():
    lines = {sl.key: sl for sl in latest_report().storylines}
    assert lines["main_quest"].current.quest.editor_id == "MQ201"      # Diplomatic Immunity
    assert lines["main_quest"].step == 8
    assert not lines["dawnguard"].started
    assert lines["dragonborn"].current.quest.editor_id == "DLC2MQ01"


def test_placeholders_resolved_in_active_quests():
    rep = latest_report()
    texts = rep.misc_objectives() + [o for qp in rep.active_quests()
                                     for o in qp.objective_texts(qp.state.active_objectives())]
    assert not [t for t in texts if "<Alias" in t or "<Global" in t]
    assert "Gather 10 bear pelts for Temba Wide-Arms  (6/10)" in texts
    assert "Kill the dragon located at Ancient's Ascent" in texts


def test_report_from_cached_world_matches_fresh_build():
    from companion.world.store import WorldStore
    save = read_save(LATEST)
    world = WorldStore(game()).open(save.plugins + save.light_plugins, progress=lambda m: None)
    cached = build_report(save, world.gd, world.quests, world.forms)
    fresh = latest_report()
    assert [(s.key, s.step) for s in cached.storylines] == [(s.key, s.step) for s in fresh.storylines]
    assert cached.misc_objectives() == fresh.misc_objectives()
    assert len(world.lore.chunks) > 5000


def test_background_radiant_quests_not_counted_as_started():
    rep = latest_report()
    by_edid = {qp.quest.editor_id: qp for qp in rep.quests.values()}
    assert not by_edid["CR01"].player_started          # radiant job running in the background, never given
    assert by_edid["CR04"].player_started               # Hired Muscle: objective shown
    # Brotherhood: stopped after "inducted as a full member" without the completed flag -> seen, not running
    assert by_edid["C02"].player_started and by_edid["C02"].status == "no longer active"


def test_entity_linker_prefers_longest_and_skips_generic_names():
    from companion.nlu.router import EntityLinker
    from companion.world.store import WorldStore
    save = read_save(LATEST)
    world = WorldStore(game()).open(save.plugins + save.light_plugins, progress=lambda m: None)
    linker = EntityLinker(world.entities, set())
    names = [(le.entity.name, le.entity.kind) for le in linker.link("What did I do in Diplomatic Immunity with Delphine?")]
    assert ("Diplomatic Immunity", "quest") in names
    assert ("Delphine", "npc") in names
    assert not linker.link("I killed a bandit and a guard")


def test_router_follow_ups_but_not_after_greetings():
    import os
    os.environ.setdefault("USE_TF", "0")
    from companion.lore.index import Embedder
    from companion.nlu.router import EntityLinker, Router
    from companion.world.store import WorldStore
    save = read_save(LATEST)
    world = WorldStore(game()).open(save.plugins + save.light_plugins, progress=lambda m: None)
    r = Router(Embedder(), EntityLinker(world.entities, set()))
    first = r.understand("Who is Delphine?")
    assert "NPC" in first.intents
    follow = r.understand("what about her?")
    assert follow.resolved_from_context and follow.entities[0].entity.name == "Delphine"
    for greeting in ("hello friend", "thanks!", "hi Fahdon"):
        g = r.understand(greeting)
        assert not g.resolved_from_context and not g.entities, greeting


def test_journal_timeline_follows_one_character_through_all_saves(tmp_path):
    from companion.journal.diff import is_successor
    from companion.journal.journal import Journal
    from companion.world.store import WorldStore
    save = read_save(LATEST)
    world = WorldStore(game()).open(save.plugins + save.light_plugins, progress=lambda m: None)
    j = Journal(SAVES, game(), world, db_path=tmp_path / "journal.db")
    snaps = j.refresh()
    # the live folder changes whenever the author plays: follow the newest Zjokovik save, check properties
    mine = [s for s in snaps if s.character_id == "1DFDFBFB"]
    newest = max(mine, key=lambda s: s.play_seconds).file
    entries = j.timeline(newest, snaps)
    used = {e.save.file for e in entries}                        # every Zjokovik save, not the "Prisoner" one...
    for left_out in (s for s in mine if s.file not in used):     # ...except branches abandoned by loading an older save
        assert any(e.save.play_seconds >= left_out.play_seconds and not is_successor(left_out, e.save)
                   for e in entries), left_out.file
    assert {e.save.character_id for e in entries} == {"1DFDFBFB"}
    texts = [ev.text for e in entries for ev in e.events]
    assert 'Completed "Tending the Flames"' in texts           # Bards College, Feb 2025
    sessions = j.sessions(newest, snaps)
    assert len(sessions) >= 10 and sessions[-1].entries[-1].save.file == newest


def test_successor_check_tolerates_paid_bounties_and_repeatable_jobs():
    from companion.journal.diff import is_successor
    from companion.journal.snapshot import QuestSnap, Snapshot
    base = dict(file="a", character_id="X", player_name="P", level=5, location="L", saved_at="", save_kind="Save")
    a = Snapshot(**base, play_seconds=100, stats={"Whiterun Bounty": 40, "Quests Completed": 3},
                 quests={"Favor001": QuestSnap("Delivery", "Misc", "completed")})
    b = Snapshot(**{**base, "file": "b"}, play_seconds=200, stats={"Whiterun Bounty": 0, "Quests Completed": 4},
                 quests={})
    assert is_successor(a, b)
    c = Snapshot(**{**base, "file": "c"}, play_seconds=300, stats={"Quests Completed": 2}, quests={})
    assert not is_successor(b, c)                                # lifetime counter went backwards: other branch


def test_misc_quest_names_hidden():
    names = {qp.name for qp in latest_report().active_quests()}
    assert not any(n and n.startswith("Find Horse") for n in names)
