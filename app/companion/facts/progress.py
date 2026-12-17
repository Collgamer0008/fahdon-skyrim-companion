"""Turn a parsed save + game data into a readable progress report (Phase 0 spike S5)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..formats.ess import SaveFile
from ..formats.ess.globals import RefResolver, global_variables, misc_stats
from ..formats.ess.quest import QuestState, decode_quest_state
from ..formats.gamedata import GameData
from ..world.forms import FormIndex
from ..world.quests import LOG_COMPLETES_QUEST, QuestDef, load_quests
from .text import TextResolver

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

QUEST_FORM_TYPE = 8
QUEST_TYPE_MISC = 6


@dataclass
class QuestProgress:
    quest: QuestDef
    state: QuestState
    text: TextResolver | None = None

    def _t(self, s: str | None) -> str | None:
        return self.text.resolve(s, self.quest, self.state.alias_fills) if self.text else s

    @property
    def name(self) -> str | None:
        return self._t(self.quest.name)

    @property
    def is_misc(self) -> bool:
        """Misc quests show in the journal as loose objectives; their names are internal."""
        return self.quest.type == QUEST_TYPE_MISC

    @property
    def completed(self) -> bool:
        """Completed flag, or a done stage whose journal entry is marked as completing the quest."""
        if self.state.completed:
            return True
        done = set(self.state.done_stages())
        return any(s.index in done and any(e.flags & LOG_COMPLETES_QUEST for e in s.log) for s in self.quest.stages)

    @property
    def player_started(self) -> bool:
        """Visible to the player: completed, a shown objective, or journal text. Radiant quests the game
        runs in the background (running, stage 0/1, nothing shown) don't count."""
        return self.completed or bool(self.state.active_objectives()) or self.latest_journal() is not None

    @property
    def status(self) -> str:
        if self.completed:
            return "completed"
        if self.state.running:
            return "in progress"
        return "no longer active"

    def latest_journal(self) -> str | None:
        """Log text of the highest done stage that has one."""
        by_index = {s.index: s for s in self.quest.stages}
        for idx in reversed(self.state.done_stages()):
            stage = by_index.get(idx)
            if stage:
                for entry in stage.log:
                    if entry.text:
                        return self._t(entry.text)
        return None

    def objective_texts(self, indices: list[int]) -> list[str]:
        by_index = {o.index: o for o in self.quest.objectives}
        return [self._t(by_index[i].text) for i in indices if i in by_index and by_index[i].text]

    @property
    def is_player_facing(self) -> bool:
        """Quests the player sees in the journal: named, with journal text or objectives."""
        if not self.quest.name:
            return False
        return any(e.text for s in self.quest.stages for e in s.log) or any(o.text for o in self.quest.objectives)


@dataclass
class StorylinePosition:
    key: str
    title: str
    step: int            # 1-based index of the current/last step
    total: int
    current: QuestProgress | None
    finished: bool
    started: bool
    chapters: list[QuestProgress] = field(default_factory=list)     # quests the player has started, in story order


@dataclass
class ProgressReport:
    save: SaveFile
    quests: dict[tuple[str, int], QuestProgress]
    storylines: list[StorylinePosition]
    stats: dict[str, int] = field(default_factory=dict)

    def by_editor_id(self, edid: str) -> QuestProgress | None:
        for qp in self.quests.values():
            if qp.quest.editor_id == edid:
                return qp
        return None

    def active_quests(self) -> list[QuestProgress]:
        """Named journal quests in progress with something to do (excludes Misc)."""
        return [qp for qp in self.quests.values()
                if qp.status == "in progress" and qp.is_player_facing and not qp.is_misc
                and qp.state.active_objectives()]

    def misc_objectives(self) -> list[str]:
        """Active Misc objectives, as the journal's Miscellaneous tab shows them."""
        out: list[str] = []
        for qp in self.quests.values():
            if qp.is_misc and qp.status == "in progress":
                out.extend(qp.objective_texts(qp.state.active_objectives()))
        return sorted(set(out))

    def completed_quests(self) -> list[QuestProgress]:
        return [qp for qp in self.quests.values()
                if qp.status == "completed" and qp.is_player_facing and not qp.is_misc]


def build_report(save: SaveFile, gd: GameData, quest_defs: dict | None = None,
                 forms: FormIndex | None = None) -> ProgressReport:
    load_order = save.plugins + save.light_plugins
    defs = quest_defs if quest_defs is not None else load_quests(gd, load_order)
    res = RefResolver(save)
    forms = forms if forms is not None else FormIndex(gd, load_order)
    text = TextResolver(forms, res, global_variables(save))
    quests: dict[tuple[str, int], QuestProgress] = {}
    for cf in save.change_forms:
        if cf.form_type != QUEST_FORM_TYPE:
            continue
        q = defs.get(res.resolve(cf.refid))
        if q is None:
            continue
        quests[q.formkey] = QuestProgress(q, decode_quest_state(cf), text)

    report = ProgressReport(save, quests, [], {m.name: m.value for m in misc_stats(save)})
    report.storylines = _storylines(report)
    return report


def _storylines(report: ProgressReport) -> list[StorylinePosition]:
    lines = yaml.safe_load((DATA_DIR / "storylines.yaml").read_text(encoding="utf-8"))
    out = []
    for key, spec in lines.items():
        steps = [s if isinstance(s, dict) else {"id": s} for s in spec["steps"]]
        progress = [report.by_editor_id(s["id"]) for s in steps]
        touched = [i for i, qp in enumerate(progress) if qp and qp.player_started]
        required = [s for s in steps if not s.get("optional") and not s.get("branch")]
        total = len(required) + (1 if any(s.get("branch") for s in steps) else 0)
        if not touched:
            out.append(StorylinePosition(key, spec["title"], 0, total, None, False, False))
            continue
        last = max(touched)
        current = progress[last]
        # step number counts required steps (and one branch slot) up to `last`
        seen_branch = False
        step = 0
        for s in steps[:last + 1]:
            if s.get("optional"):
                continue
            if s.get("branch"):
                if seen_branch:
                    continue
                seen_branch = True
            step += 1
        finished = last == len(steps) - 1 and current.completed
        out.append(StorylinePosition(key, spec["title"], step, total, current, finished, True,
                                     [progress[i] for i in touched]))
    return out
