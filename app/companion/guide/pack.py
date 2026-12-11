"""Guide pack: UESP quest walkthroughs, matched to the player's quests and cut at their current step.

Built from the organised UESP export (Skyrim.jsonl, quest pages only). For a quest in the player's
save we find the page (by the game's quest ID, title as fallback), work out which walkthrough
section covers the player's current objective, and hand Fahdon only that section (plus the next
one at spoiler level "full"). Later sections never reach the model, so later twists can't leak.

Alignment: the stages table lists objectives in quest order. Each objective is matched to the
earliest walkthrough section at or after the previous objective's section that mentions it
(fuzzy), so a section never jumps backwards even when an objective repeats ("Talk to Jorleif"
at stage 30 and again at stage 90).
"""
from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..facts.progress import QuestProgress
from ..world.store import UESP_PACK

GUIDE_PACK = UESP_PACK.parent / "uesp_guide.jsonl.gz"
MATCH_SCORE = 66            # share of an objective's content words a section must mention (2 of 3)
LOOKAHEAD = 3               # sections to search ahead of the previous objective's section
SECTION_CHARS = 1800        # walkthrough text handed to the model per section

_WALK_HEADINGS = ("detailed walkthrough", "walkthrough")
_QUICK_HEADINGS = ("quick walkthrough",)


def _norm_title(t: str) -> str:
    return re.sub(r"\s*\(quest\)$", "", t.strip().lower())


_WORDS = re.compile(r"[a-z0-9']+")
_STOP = set("the a an to of in on at for and or with from into your you my his her their it is be by as "
            "that this then there".split())


def _content(text: str) -> list[str]:
    return [w for w in _WORDS.findall(text.lower()) if len(w) > 2 and w not in _STOP]


def mention_score(objective: str, section: str) -> float:
    """Share (0-100) of the objective's content words that appear in the section (word endings ignored)."""
    words = _content(objective)
    if not words:
        return 0.0
    stems = {w[:5] for w in _content(section)}
    return 100.0 * sum(1 for w in words if w[:5] in stems) / len(words)


@dataclass
class Objective:
    index: int
    text: str
    order: int                    # position in the quest's stages table


@dataclass
class GuideEntry:
    title: str
    url: str
    ids: list[str]
    infobox: dict[str, str]
    objectives: list[Objective]
    sections: list[dict]          # detailed walkthrough subsections, in order: {"heading", "text"}
    quick: list[str]              # quick walkthrough bullets, in order
    _align: dict[int, int] | None = field(default=None, repr=False)

    # ---- alignment ----------------------------------------------------------------
    def alignment(self) -> dict[int, int]:
        """objective order -> walkthrough section index."""
        if self._align is None:
            self._align = {}
            pos = 0
            for ob in self.objectives:
                best, best_score = None, 0
                for i in range(pos, min(len(self.sections), pos + LOOKAHEAD + 1)):
                    score = mention_score(ob.text, self.sections[i]["text"])
                    if score >= MATCH_SCORE and score > best_score:
                        best, best_score = i, score
                if best is not None:
                    self._align[ob.order] = best
                    pos = best
        return self._align

    def current_order(self, qp: QuestProgress) -> int | None:
        """Position (in the stages table) of the player's current objective."""
        active = set(qp.state.active_objectives())
        done = set(qp.state.completed_objectives())
        orders = [ob.order for ob in self.objectives if ob.index in active]
        if orders:
            return min(orders)
        orders = [ob.order for ob in self.objectives if ob.index in done]
        return max(orders) if orders else None

    def current_section(self, qp: QuestProgress) -> int | None:
        order = self.current_order(qp)
        if order is None:
            return None
        align = self.alignment()
        earlier = [o for o in align if o <= order]
        return align[max(earlier)] if earlier else (0 if self.sections else None)

    def current_quick(self, qp: QuestProgress) -> int | None:
        """Index of the quick-walkthrough bullet for the current objective."""
        active = qp.objective_texts(qp.state.active_objectives())
        if not self.quick or not active:
            return None
        scores = [(max(mention_score(a, b) for a in active), -i, i) for i, b in enumerate(self.quick)]
        best = max(scores)
        return best[2] if best[0] >= MATCH_SCORE else None


class GuidePack:
    def __init__(self, entries: list[GuideEntry]):
        self.entries = entries
        self.by_id = {i.upper(): e for e in entries for i in e.ids}
        self.by_title: dict[str, GuideEntry] = {}
        for e in entries:
            self.by_title.setdefault(_norm_title(e.title), e)

    def __len__(self) -> int:
        return len(self.entries)

    def find(self, qp: QuestProgress) -> GuideEntry | None:
        return self.by_id.get((qp.quest.editor_id or "").upper()) or self.by_title.get(_norm_title(qp.name or ""))

    @staticmethod
    def load(path: Path = GUIDE_PACK) -> "GuidePack | None":
        if not path.is_file():
            return None
        entries = []
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                d["objectives"] = [Objective(**o) for o in d["objectives"]]
                entries.append(GuideEntry(**d))
        return GuidePack(entries)


# ---- building from the export -------------------------------------------------------------
def _walkthrough(sections: list[dict]) -> tuple[list[dict], list[str]]:
    detailed: list[dict] = []
    quick: list[str] = []
    mode = None
    for s in sections:
        h = s["heading"].lower()
        if s["level"] <= 2:
            mode = "quick" if h in _QUICK_HEADINGS else "walk" if h in _WALK_HEADINGS else None
            if mode == "walk" and s["text"]:
                detailed.append({"heading": s["heading"], "text": s["text"]})
            elif mode == "quick":
                quick += [ln[2:].strip() for ln in s["text"].splitlines() if ln.startswith("- ")]
            continue
        if mode == "walk":
            detailed.append({"heading": s["heading"], "text": s["text"]})
        elif mode == "quick":
            quick += [ln[2:].strip() for ln in s["text"].splitlines() if ln.startswith("- ")]
    return detailed, quick


def build_guide_pack(skyrim_jsonl: Path, out: Path = GUIDE_PACK) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(skyrim_jsonl, encoding="utf-8") as src, gzip.open(out, "wt", encoding="utf-8") as dst:
        for line in src:
            p = json.loads(line)
            if p["type"] != "quest":
                continue
            detailed, quick = _walkthrough(p["sections"])
            objectives, seen = [], set()
            for j in p["journal"]:
                for idx, text in zip(j.get("objective_ids", []), j["objectives"]):
                    if (idx, text) not in seen and text:
                        seen.add((idx, text))
                        objectives.append({"index": idx, "text": text, "order": len(objectives)})
            if not (detailed or quick):
                continue
            info = {k: v for k, v in p["infobox"].items() if k.lower() in ("giver", "loc", "reward", "reqlevel",
                                                                          "prev", "next", "description")}
            dst.write(json.dumps({"title": p["title"], "url": p["url"], "ids": p["ids"], "infobox": info,
                                  "objectives": objectives, "sections": detailed, "quick": quick},
                                 ensure_ascii=False) + "\n")
            n += 1
    return n
