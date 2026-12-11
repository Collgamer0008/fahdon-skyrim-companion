"""Organised export of a UESP XML dump: one JSONL file (+ optional Markdown) per wiki namespace.

Each page becomes a structured record:
  title, namespace, url, type (quest / npc / place / item / creature / lore_* / article),
  infobox (fields of the page's summary template, as plain text),
  ids (game EditorIDs / FormIDs named by the page, e.g. quest ID=MS11 or NPC baseid),
  journal (quest stages: stage, completes/fails, journal text, objectives),
  sections (heading, level, text).
Skipped: redirects (written to redirects.jsonl as aliases), disambiguation pages, and book
transcripts (Bethesda's text, already read from the player's game files).
UESP text is CC BY-SA 2.5; the export folder gets a LICENSE.txt with the required attribution.
"""
from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mwparserfromhell

from .uesp import LICENSE, WIKI_URL, _HEADING, _plain

# namespace id -> export name (UESP: Dawnguard / Dragonborn / Hearthfire pages live under Skyrim:)
DEFAULT_NAMESPACES = {"130": "Lore", "134": "Skyrim", "110": "Morrowind", "116": "Oblivion"}

TYPE_TEMPLATES = [            # first matching template (in the page's opening) decides the type
    ("quest header", "quest"), ("npc summary", "npc"), ("place summary", "place"),
    ("creature summary", "creature"), ("item summary", "item"), ("weapon summary", "item"),
    ("armor summary", "item"), ("ingredient summary", "item"), ("spell summary", "spell"),
    ("lore people summary", "lore_person"), ("lore place summary", "lore_place"),
    ("lore factions trail", "lore_faction"), ("lore gods", "lore_god"), ("lore races", "lore_race"),
]
SKIP_TEMPLATES = re.compile(r"\{\{\s*(disambig|disambiguation|lore book|game book|book summary|book header)\b",
                            re.IGNORECASE)
ID_FIELDS = ("id", "baseid", "refid", "editorid", "edid", "formid")
# "MS11, MS11b" / "MQ201<br>MQ201RecoverGearMISC" / "DA14Start and DA14" / "DLC2MQ01/DLC2WE09"
_ID_SPLIT = re.compile(r"[\s,;/()]+|\band\b|\bor\b", re.IGNORECASE)
_OBJECTIVE = re.compile(r"\{\{\s*Quest Objective\s*\|\s*(\d+)\s*\|(.*?)\}\}", re.IGNORECASE | re.DOTALL)
_LIST = re.compile(r"^([*#:;]+)\s*", re.MULTILINE)


@dataclass
class JournalEntry:
    stage: str                     # "10", "10:2" (variant), "^" (continues previous)
    completes: bool = False
    fails: bool = False
    journal: str = ""
    objectives: list[str] = field(default_factory=list)
    objective_ids: list[int] = field(default_factory=list)     # the game's objective index for each objective


@dataclass
class PageRecord:
    title: str
    namespace: str
    url: str
    type: str
    infobox: dict[str, str]
    ids: list[str]
    journal: list[JournalEntry]
    sections: list[dict]
    license: str = LICENSE


def _page_type(head: str) -> str:
    low = head.lower()
    for name, kind in TYPE_TEMPLATES:
        if "{{" + name in low.replace("{{ ", "{{"):
            return kind
    return "article"


def _infobox(code) -> tuple[dict[str, str], list[str]]:
    for tmpl in code.filter_templates(recursive=False):
        name = str(tmpl.name).strip().lower()
        if any(name == t for t, _k in TYPE_TEMPLATES):
            fields: dict[str, str] = {}
            ids: list[str] = []
            for p in tmpl.params:
                key = str(p.name).strip()
                val = _plain(str(p.value))
                if not val or key.lower() in ("image", "imgdesc", "icon", "notrail"):
                    continue
                fields[key] = val.replace("\n", "; ")
                if key.lower() in ID_FIELDS:
                    ids += [v for v in _ID_SPLIT.split(val) if re.fullmatch(r"[A-Za-z0-9_]{3,}", v)]
            return fields, ids
    return {}, []


def _journal(code) -> list[JournalEntry]:
    """Parse {{Journal Entries|id=..|stage|flags|text|stage|flags|text...}}."""
    out: list[JournalEntry] = []
    for tmpl in code.filter_templates(recursive=True):
        if str(tmpl.name).strip().lower() != "journal entries":
            continue
        positional = [str(p.value) for p in tmpl.params if not p.showkey]
        for i in range(0, len(positional) - 2, 3):
            stage, flags, text = (v.strip() for v in positional[i:i + 3])
            found = _OBJECTIVE.findall(text)
            journal = _plain(_OBJECTIVE.sub("", text))
            out.append(JournalEntry(stage, "fin" in flags.lower(), "fail" in flags.lower(), journal,
                                    [_plain(t).strip() for _n, t in found], [int(n) for n, _t in found]))
    return out


def _sections(wikitext: str) -> list[dict]:
    out: list[dict] = []
    pos, heading, level = 0, "", 1
    matches = list(_HEADING.finditer(wikitext)) + [None]
    for m in matches:
        body = wikitext[pos:m.start()] if m else wikitext[pos:]
        body = _LIST.sub(lambda x: "- " if x.group(1)[-1] in "*#" else "", body)
        text = _plain(body)
        # keep headings even without text of their own ("Detailed Walkthrough" is often just a parent
        # of its subsections): the page structure is what tells walkthrough parts apart
        if text or heading:
            out.append({"heading": _plain(heading) if heading else "", "level": level, "text": text})
        if m:
            heading, level, pos = m.group(2), len(m.group(1)), m.end()
    return out


def to_record(title: str, ns_name: str, wikitext: str) -> PageRecord:
    code = mwparserfromhell.parse(wikitext[:20000])        # infobox + journal live near the top/bottom
    infobox, ids = _infobox(code)
    journal = _journal(mwparserfromhell.parse(wikitext)) if "journal entries" in wikitext.lower() else []
    sections = [s for s in _sections(wikitext) if s["heading"].lower() not in ("quest stages",)]
    name = title.split(":", 1)[1] if ":" in title else title
    return PageRecord(name, ns_name, WIKI_URL + title.replace(" ", "_"), _page_type(wikitext[:3000]),
                      infobox, ids, journal, sections)


def to_markdown(r: PageRecord) -> str:
    lines = [f"# {r.title}", "", f"*{r.namespace} · {r.type} · [UESP]({r.url}) · {r.license}*", ""]
    if r.infobox:
        lines += [f"- **{k}:** {v}" for k, v in r.infobox.items()] + [""]
    for s in r.sections:
        if s["heading"]:
            lines += ["#" * min(max(s["level"], 2), 6) + " " + s["heading"], ""]
        lines += [s["text"], ""]
    if r.journal:
        lines += ["## Quest Stages", "", "| Stage | Ends | Journal | Objectives |", "|---|---|---|---|"]
        for j in r.journal:
            end = "completes" if j.completes else "fails" if j.fails else ""
            cell = lambda t: t.replace("|", "/").replace("\n", " ")  # noqa: E731
            lines.append(f"| {j.stage} | {end} | {cell(j.journal)} | {cell('; '.join(j.objectives))} |")
    return "\n".join(lines).strip() + "\n"


_SAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def export(dump: Path, out_dir: Path, namespaces: dict[str, str] | None = None, markdown: bool = True,
           progress=print) -> dict:
    namespaces = namespaces or DEFAULT_NAMESPACES
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {ns: open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") for ns, name in namespaces.items()}
    redirects = open(out_dir / "redirects.jsonl", "w", encoding="utf-8")
    counts: Counter = Counter()
    types: Counter = Counter()
    t0 = time.time()
    try:
        for _e, el in ET.iterparse(str(dump), events=("end",)):
            if not el.tag.endswith("}page"):
                continue
            ns = el.findtext("{*}ns")
            if ns in namespaces:
                title = el.findtext("{*}title") or ""
                red = el.find("{*}redirect")
                if red is not None:
                    redirects.write(json.dumps({"from": title, "to": red.get("title")}, ensure_ascii=False) + "\n")
                    counts["redirects"] += 1
                else:
                    text = el.findtext("{*}revision/{*}text") or ""
                    if text and not SKIP_TEMPLATES.search(text[:1500]):
                        rec = to_record(title, namespaces[ns], text)
                        if rec.sections or rec.journal:
                            files[ns].write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
                            counts[namespaces[ns]] += 1
                            types[f"{namespaces[ns]}/{rec.type}"] += 1
                            if markdown:
                                d = out_dir / "markdown" / namespaces[ns]
                                d.mkdir(parents=True, exist_ok=True)
                                (d / (_SAFE.sub("_", rec.title)[:150] + ".md")).write_text(
                                    to_markdown(rec), encoding="utf-8")
                            done = sum(v for k, v in counts.items() if k != "redirects")
                            if done % 2000 == 0:
                                progress(f"  {done:,} pages exported…")
                    else:
                        counts["skipped"] += 1
            el.clear()
    finally:
        for f in files.values():
            f.close()
        redirects.close()
    (out_dir / "LICENSE.txt").write_text(
        f"Text in this folder comes from the Unofficial Elder Scrolls Pages (UESP), https://en.uesp.net/,\n"
        f"exported from the dump '{dump.name}'. It is licensed under the Creative Commons Attribution-ShareAlike\n"
        f"2.5 License (CC BY-SA 2.5, https://creativecommons.org/licenses/by-sa/2.5/). Each record links to its\n"
        f"source article.\n"
        f"Changes: converted from wiki markup to plain text/Markdown and reorganised by namespace and page type.\n",
        encoding="utf-8")
    summary = {"dump": dump.name, "seconds": round(time.time() - t0), "pages": dict(counts), "types": dict(types)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
