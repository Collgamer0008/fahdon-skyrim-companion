"""Decoder for QUST change forms.

Layout reverse-engineered against real SE saves (formVersion 78), in this order:
  [0x00000002] quest flags        u16       (0x1 running, 0x2 completed)
  [0x00000004] script delay       f32
  [0x80000000] stages             vsval n + n * (u16 stage index, u8 flags; bit0 = done)
  [0x20000000] objectives         vsval n + n * (u32 objective index, u32 state)
  [0x10000000] run data           u8, u32 n + n * (u32 alias id, u8, RefID)   -- reference alias fills
                                  u32 m + m * (u32 alias id, RefID)            -- location alias fills
                                  (validated: every alias id in all running quests is a defined alias)
  ... remaining blocks (instances, script) are not decoded yet.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..binreader import BinReader, FormatError
from .reader import ChangeForm

CHANGE_QUEST_FLAGS = 0x00000002
CHANGE_QUEST_SCRIPT_DELAY = 0x00000004
CHANGE_QUEST_ALREADY_RUN = 0x04000000
CHANGE_QUEST_INSTANCES = 0x08000000
CHANGE_QUEST_RUNDATA = 0x10000000
CHANGE_QUEST_OBJECTIVES = 0x20000000
CHANGE_QUEST_SCRIPT = 0x40000000
CHANGE_QUEST_STAGES = 0x80000000

QUEST_RUNNING = 0x0001
QUEST_COMPLETED = 0x0002

OBJECTIVE_DISPLAYED = 0x1
OBJECTIVE_COMPLETED = 0x2


@dataclass
class QuestState:
    flags: int | None = None
    stages: dict[int, int] = field(default_factory=dict)       # stage index -> flags
    objectives: dict[int, int] = field(default_factory=dict)   # objective index -> state
    alias_fills: dict[int, int] = field(default_factory=dict)  # alias id -> RefID
    already_run: bool = False

    @property
    def completed(self) -> bool:
        return self.flags is not None and bool(self.flags & QUEST_COMPLETED)

    @property
    def running(self) -> bool:
        return self.flags is not None and bool(self.flags & QUEST_RUNNING)

    def done_stages(self) -> list[int]:
        return sorted(i for i, f in self.stages.items() if f & 0x1)

    def active_objectives(self) -> list[int]:
        return sorted(i for i, s in self.objectives.items()
                      if s & OBJECTIVE_DISPLAYED and not s & OBJECTIVE_COMPLETED)

    def completed_objectives(self) -> list[int]:
        return sorted(i for i, s in self.objectives.items() if s & OBJECTIVE_COMPLETED)


def decode_quest_state(cf: ChangeForm) -> QuestState:
    r = BinReader(cf.data())
    st = QuestState(already_run=bool(cf.change_flags & CHANGE_QUEST_ALREADY_RUN))
    if cf.change_flags & CHANGE_QUEST_FLAGS:
        st.flags = r.u16()
    if cf.change_flags & CHANGE_QUEST_SCRIPT_DELAY:
        r.f32()
    if cf.change_flags & CHANGE_QUEST_STAGES:
        for _ in range(r.vsval()):
            idx = r.u16()
            st.stages[idx] = r.u8()
    if cf.change_flags & CHANGE_QUEST_OBJECTIVES:
        n = r.vsval()
        if n > 512:
            raise FormatError(f"implausible objective count {n}")
        for _ in range(n):
            idx = r.u32()
            st.objectives[idx] = r.u32()
    if cf.change_flags & CHANGE_QUEST_RUNDATA:
        r.u8()
        n = r.u32()
        if n > 1024:
            raise FormatError(f"implausible alias fill count {n}")
        for _ in range(n):
            alias_id = r.u32()
            r.u8()
            st.alias_fills[alias_id] = r.refid()
        # location aliases: u32 n + n * (u32 alias id, RefID)
        n = r.u32()
        if n > 1024:
            raise FormatError(f"implausible location alias count {n}")
        for _ in range(n):
            alias_id = r.u32()
            st.alias_fills[alias_id] = r.refid()
    return st
