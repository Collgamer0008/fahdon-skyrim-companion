"""Extract lore-bearing dialogue (who says what, in which quest) as lore documents.

Generic barks (combat taunts, greetings, crime lines) are dropped: we keep only lines with a
specific speaker (GetIsID condition) and enough substance.
"""
from __future__ import annotations

import struct
from collections import defaultdict
from dataclasses import dataclass

from ..formats.gamedata import GameData
from ..formats.plugin import Plugin, Record
from ..world.forms import FormIndex
from ..world.quests import QuestDef
from .corpus import Document

CTDA_SIZE = 32
FUNC_GET_IS_ID = 72

UNKNOWN_SPEAKER = "Unidentified speaker"

MIN_LINE_WORDS = 6
MIN_DOC_WORDS = 25


@dataclass
class DialogueLine:
    speaker: tuple[str, int] | None
    text: str
    prompt: str | None      # what the player said to trigger it


FUNC_GET_IS_ALIAS_REF = 566
SCENE_ACTION_DIALOGUE = 0

Speaker = tuple[str, int]          # FormKey of the NPC or placed actor


def _alias_speaker(quest: QuestDef | None, alias_id: int) -> Speaker | None:
    if quest is None:
        return None
    for a in quest.aliases:
        if a.id == alias_id:
            return a.unique_actor or a.forced_ref
    return None


def _scene_speakers(gd: GameData, load_order: list[str],
                    quests: dict[tuple[str, int], QuestDef]) -> dict[tuple[str, int], Speaker]:
    """Topic FormKey -> speaker, from scene dialogue actions (actor alias of the scene's quest)."""
    out: dict[tuple[str, int], Speaker] = {}
    for name in load_order:
        plugin = gd.plugin(name)
        if plugin is None:
            continue
        for rec in plugin.records({"SCEN"}):
            quest_raw = rec.first("PNAM")
            quest = quests.get(plugin.formkey(struct.unpack("<I", quest_raw)[0])) if quest_raw else None
            action_type = actor = None
            for sig, v in rec.subrecords():
                if sig == "ANAM":
                    action_type = struct.unpack_from("<H", v, 0)[0] if len(v) >= 2 else None
                    actor = None
                elif sig == "ALID" and action_type is not None:
                    actor = struct.unpack_from("<I", v, 0)[0]
                elif sig == "DATA" and action_type == SCENE_ACTION_DIALOGUE and actor is not None and len(v) >= 4:
                    spk = _alias_speaker(quest, actor)
                    if spk:
                        out[plugin.formkey(struct.unpack_from("<I", v, 0)[0])] = spk
    return out


def _speaker(plugin: Plugin, info: Record, quest: QuestDef | None) -> Speaker | None:
    alias_hit = None
    for sig, v in info.subrecords():
        if sig == "CTDA" and len(v) >= CTDA_SIZE:
            func = struct.unpack_from("<H", v, 8)[0]
            if func == FUNC_GET_IS_ID:
                return plugin.formkey(struct.unpack_from("<I", v, 12)[0])
            if func == FUNC_GET_IS_ALIAS_REF and alias_hit is None:
                alias_hit = _alias_speaker(quest, struct.unpack_from("<I", v, 12)[0])
    return alias_hit


def extract_dialogue(gd: GameData, load_order: list[str], forms: FormIndex,
                     quests: dict[tuple[str, int], QuestDef]) -> list[Document]:
    """Speaker resolution order: GetIsID condition -> GetIsAliasRef condition -> scene actor."""
    scene_speakers = _scene_speakers(gd, load_order, quests)
    # (speaker, quest) -> lines; grouping keeps one NPC's lines about one quest/topic together
    groups: dict[tuple, list[DialogueLine]] = defaultdict(list)
    meta: dict[tuple, str] = {}
    for name in load_order:
        plugin = gd.plugin(name)
        if plugin is None:
            continue
        for topic, infos in plugin.dialogue_topics():
            qnam = topic.first("QNAM")
            quest = plugin.formkey(struct.unpack("<I", qnam)[0]) if qnam else None
            quest_def = quests.get(quest) if quest else None
            topic_text = gd.lstring(plugin, topic.first("FULL"))
            topic_speaker = scene_speakers.get(plugin.formkey(topic.formid))
            for info in infos:
                speaker = _speaker(plugin, info, quest_def) or topic_speaker
                if speaker is None and quest is None:
                    continue    # generic, unattributed line: almost always a bark
                prompt = gd.lstring(plugin, info.first("RNAM")) or topic_text
                for sig, v in info.subrecords():
                    if sig != "NAM1":
                        continue
                    text = (gd.lstring(plugin, v) or "").strip()
                    if len(text.split()) < MIN_LINE_WORDS:
                        continue
                    key = (speaker, quest)
                    groups[key].append(DialogueLine(speaker, text, prompt))
                    meta.setdefault(key, name)

    docs: list[Document] = []
    for (speaker, quest), lines in groups.items():
        info = forms.info(speaker) if speaker else None
        who = info.name if info and info.name else UNKNOWN_SPEAKER
        seen: set[str] = set()
        out: list[str] = []
        last_prompt = None
        for ln in lines:
            if ln.text in seen:
                continue
            seen.add(ln.text)
            p = (ln.prompt or "").strip()
            if p and len(p) < 200 and p != last_prompt:
                out.append(f"You: {p}")
                last_prompt = p
            out.append(f"{who}: {ln.text}")
        text = "\n".join(out)
        if len(text.split()) < MIN_DOC_WORDS:
            continue
        qd = quests.get(quest) if quest else None
        quest_edid, quest_name = (qd.editor_id, qd.name) if qd else (None, None)
        docs.append(Document(speaker or quest, "dialogue", who, meta[(speaker, quest)], text,
                             speaker=who, quest=quest_edid or (f"{quest[1]:06X}" if quest else None),
                             quest_name=quest_name))
    return docs
