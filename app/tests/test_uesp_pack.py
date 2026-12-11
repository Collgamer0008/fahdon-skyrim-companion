"""UESP pack importer on a tiny synthetic dump (no network, no real dump needed)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.lore.uesp import SPOILER_TAG, _plain, build_pack, load_pack  # noqa: E402

FILLER = " ".join(["The scholars of the Imperial City argue about this at length."] * 8)

DUMP = f"""<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.10/">
<page><title>Lore:Dwemer</title><ns>130</ns><revision><text>{{{{Lore People Summary|race=Mer}}}}
The '''Dwemer''' vanished in {{{{Year|1E 700}}}} at [[Lore:Red Mountain|Red Mountain]].{{{{ref|x}}}} {FILLER}
[[File:Dwemer.jpg|thumb|A ruin]]
== History ==
They fought the [[Lore:Chimer|Chimer]]. {FILLER}
== See Also ==
* [[Lore:Falmer]] {FILLER}
</text></revision></page>
<page><title>Lore:Miraak</title><ns>130</ns><revision><text>
Miraak was the First Dragonborn. {FILLER}
== Death ==
In 4E 201 he was defeated by the Last Dragonborn in Apocrypha. {FILLER}
</text></revision></page>
<page><title>Lore:Breathing Water</title><ns>130</ns><revision><text>{{{{Lore Book|MW=1}}}} {FILLER}</text></revision></page>
<page><title>Lore:Dwarves</title><ns>130</ns><redirect title="Lore:Dwemer"/><revision><text>#REDIRECT</text></revision></page>
<page><title>Skyrim:Miraak</title><ns>134</ns><revision><text>Walkthrough. {FILLER}</text></revision></page>
</mediawiki>"""


def test_plain_text_keeps_dates_and_link_words_but_not_markup():
    t = _plain("Died in {{Year|3E 38}} near [[Lore:Sancre Tor|Sancre Tor]].{{ref|a}} [[File:X.jpg|thumb|cap]]")
    assert t == "Died in 3E 38 near Sancre Tor."


def test_build_and_load_pack(tmp_path):
    dump = tmp_path / "uespwiki-2026-11-01-current.xml"
    dump.write_text(DUMP, encoding="utf-8")
    info = build_pack(dump, tmp_path / "pack.jsonl.gz", progress=lambda m: None)
    assert info.articles == 2                     # Dwemer + Miraak; book transcript, redirect, Skyrim: page skipped
    docs, meta = load_pack(tmp_path / "pack.jsonl.gz")
    titles = [d.title for d in docs]
    assert "Dwemer" in titles and "Dwemer — History" in titles
    assert not any("See Also" in t for t in titles)
    lead = next(d for d in docs if d.title == "Dwemer")
    assert "1E 700" in lead.text and "Red Mountain" in lead.text and "thumb" not in lead.text
    assert lead.formkey[0] == "https://en.uesp.net/wiki/Lore:Dwemer"
    death = next(d for d in docs if d.title == "Miraak — Death")
    assert death.quest == SPOILER_TAG             # events of Skyrim itself -> spoiler-filtered
    assert meta.license == "CC BY-SA 2.5" and meta.articles == 2
