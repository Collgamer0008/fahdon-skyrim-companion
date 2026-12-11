"""UESP organised export: page type, game IDs, quest stages (synthetic wikitext, no dump needed)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.lore.uesp_export import export, to_markdown, to_record  # noqa: E402

QUEST = """{{Quest Header
|type=Side Quests
|Giver=[[Skyrim:Windhelm Guard|Windhelm Guard]]
|Loc=[[Skyrim:Windhelm|Windhelm]]
|ID=MS11, MS11b
|Icon=SR-qico-Miscellaneous.png
}}
==Quick Walkthrough==
* Talk to the guard.
* Search [[Skyrim:Hjerim|Hjerim]].
==Quest Stages==
{{Journal Entries
|id=MS11
|10||Windhelm is plagued by a killer.
{{Quest Objective|10|Question the witnesses}}
|100|fin|I unmasked the Butcher of Windhelm.
}}"""

NPC = """{{NPC Summary
|town=[[Skyrim:Riverwood|Riverwood]]
|race=Breton
|faction={{Faction|Blades}}; {{Faction|TownRiverwoodFaction}}
|baseid=00013478
|image=x.jpg
}}
Delphine runs the [[Skyrim:Sleeping Giant Inn|Sleeping Giant Inn]]."""


def test_quest_page_record():
    r = to_record("Skyrim:Blood on the Ice", "Skyrim", QUEST)
    assert r.type == "quest" and r.ids == ["MS11", "MS11b"]
    assert r.infobox["Loc"] == "Windhelm" and "Icon" not in r.infobox
    assert [(j.stage, j.completes) for j in r.journal] == [("10", False), ("100", True)]
    assert r.journal[0].objectives == ["Question the witnesses"]
    assert r.journal[0].journal == "Windhelm is plagued by a killer."
    walk = next(s for s in r.sections if s["heading"] == "Quick Walkthrough")
    assert walk["text"].splitlines()[0] == "- Talk to the guard." and "Hjerim" in walk["text"]
    assert not any(s["heading"] == "Quest Stages" for s in r.sections)
    md = to_markdown(r)
    assert md.startswith("# Blood on the Ice") and "| 100 | completes |" in md


def test_npc_page_record():
    r = to_record("Skyrim:Delphine", "Skyrim", NPC)
    assert r.type == "npc" and r.ids == ["00013478"]
    assert r.infobox["faction"] == "Blades; TownRiverwoodFaction"
    assert "Sleeping Giant Inn" in r.sections[0]["text"]


def test_export_skips_redirects_books_and_disambiguation(tmp_path):
    def page(title, ns, text, redirect=""):
        return (f"<page><title>{title}</title><ns>{ns}</ns>{redirect}"
                f"<revision><text>{text.replace('&', '&amp;').replace('<', '&lt;')}</text></revision></page>")
    dump = tmp_path / "d.xml"
    dump.write_text("<mediawiki xmlns='http://www.mediawiki.org/xml/export-0.10/'>"
                    + page("Skyrim:Blood on the Ice", 134, QUEST)
                    + page("Skyrim:Delphine", 134, NPC)
                    + page("Skyrim:The Dwemer", 134, "{{Book Summary|author=x}} Bethesda text")
                    + page("Skyrim:Bleak Falls Barrow", 134, "May refer to... {{disambig}}")
                    + page("Skyrim:Butcher", 134, "#REDIRECT", "<redirect title='Skyrim:Blood on the Ice'/>")
                    + page("Online:Foo", 144, "ESO page")
                    + "</mediawiki>", encoding="utf-8")
    s = export(dump, tmp_path / "out", progress=lambda m: None)
    assert s["pages"] == {"Skyrim": 2, "skipped": 2, "redirects": 1}
    assert (tmp_path / "out" / "markdown" / "Skyrim" / "Blood on the Ice.md").is_file()
    assert "CC BY-SA" in (tmp_path / "out" / "LICENSE.txt").read_text()
