"""Query understanding without an LLM call: intent kNN + rules, entity linking, follow-up resolution."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..lore.index import Embedder
from ..world.store import Entity

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

INTENTS = ["PROGRESS_OVERVIEW", "HISTORY", "QUEST_DETAIL", "NEXT_STEP", "GUIDE", "NPC", "LORE", "DISCOVERY",
           "LOCATION", "SURROUNDINGS", "STATS", "META_HELP", "CHITCHAT"]

# Faction / guild words -> quest type ids (see world/quests.QUEST_TYPES)
QUESTLINE_WORDS = {
    "main quest": 1, "main story": 1, "college": 2, "mages guild": 2, "mages' guild": 2, "winterhold": 2,
    "thieves guild": 3, "thieves' guild": 3, "dark brotherhood": 4, "brotherhood": 4, "companions": 5,
    "daedric": 7, "civil war": 9, "stormcloak": 9, "legion": 9, "dawnguard": 10, "dragonborn dlc": 11,
    "solstheim": 11, "side quest": 8, "misc": 6,
}

_RULES = [
    (re.compile(r"\b(where am i|where are we|what is this place|what('s| is) this place|what place is this|"
                r"(what|who)('s| is| are)? (around|nearby|near me|here)|anyone (around|nearby|here)|"
                r"what time|time is it|what day|which day|weather|is it (day|night|morning|evening)|surroundings)\b"),
     "SURROUNDINGS"),
    (re.compile(r"\b((cool|fun|interesting|random|surprising|weird|strange|obscure|little[- ]known) "
                r"(fact|thing|story|tale|bit|piece|lore)s?|surprise me|something (cool|interesting|new)|"
                r"did you know|tell me something|teach me something)\b"), "DISCOVERY"),
    (re.compile(r"\b(last session|last time i played|when did i|recently|timeline|between (my|the) saves|"
                r"last (week|month)|in (january|february|march|april|may|june|july|august|september|october|"
                r"november|december))\b"), "HISTORY"),
    (re.compile(r"\b(how many|how much|how long|stats?|count|number of|bounty)\b"), "STATS"),
    (re.compile(r"\b(what should i do|what do i do|next|where (do|should) i go|stuck|hint|objective)\b"),
     "NEXT_STEP"),
    (re.compile(r"\b(how (do|can|should|would) i|how to|where (is|are|can i find|do i find)|can'?t find|"
                r"cannot find|stuck|walkthrough|help me (with|finish|complete|do|get)|what do i do (in|for|at|with))\b"),
     "GUIDE"),
    (re.compile(r"\b(lore|history of|story behind|legend|myth|who were|what happened to)\b"), "LORE"),
    (re.compile(r"\b(recap|catch me up|where was i|what was i doing|so far|haven't played)\b"),
     "PROGRESS_OVERVIEW"),
]

_WORD = re.compile(r"[a-z0-9']+")
_PRONOUNS = {"he", "him", "his", "she", "her", "they", "them", "it", "this", "that", "here", "there"}
_NOT_WITH_DISCOVERY = {"PROGRESS_OVERVIEW", "HISTORY", "NEXT_STEP", "CHITCHAT", "META_HELP", "STATS"}
# Greetings and thanks never continue the previous topic.
_SOCIAL_WORDS = {"hello", "hi", "hey", "greetings", "thanks", "thank", "cheers", "bye", "goodbye", "morning",
                 "evening", "friend", "fahdon", "awesome", "great", "nice", "cool", "ok", "okay"}


def _norm(s: str) -> str:
    return " ".join(_WORD.findall(s.lower().replace("’", "'"))).replace("'s ", " ").strip()


@dataclass
class LinkedEntity:
    entity: Entity
    surface: str


@dataclass
class Understanding:
    question: str
    intents: list[str]
    scores: dict[str, float]
    entities: list[LinkedEntity] = field(default_factory=list)
    questline_types: list[int] = field(default_factory=list)
    resolved_from_context: bool = False

    def has(self, intent: str) -> bool:
        return intent in self.intents


class EntityLinker:
    def __init__(self, entities: list[Entity], known_quests: set[tuple[str, int]]):
        self.by_name: dict[str, list[Entity]] = defaultdict(list)
        for e in entities:
            n = _norm(e.name)
            # generic NPCs (no Unique flag: "Bandit", "Skeever") are never linked; named characters
            # may have several records (Miraak has 3) and still count as one person
            if len(n) < 3 or n in _STOP_NAMES or e.kind == "npc_generic":
                continue
            self.by_name[n].append(e)
        self.max_words = max((len(n.split()) for n in self.by_name), default=1)
        self.known_quests = known_quests

    def _rank(self, e: Entity) -> int:
        if e.kind == "quest":
            return 0 if e.formkey in self.known_quests else 4
        return {"npc": 1, "location": 2, "faction": 3, "book": 5, "worldspace": 6}.get(e.kind, 7)

    def link(self, question: str) -> list[LinkedEntity]:
        words = _norm(question).split()
        out: list[LinkedEntity] = []
        used = [False] * len(words)
        for n in range(min(self.max_words, len(words)), 0, -1):      # longest match first
            for i in range(len(words) - n + 1):
                if any(used[i:i + n]):
                    continue
                surface = " ".join(words[i:i + n])
                cands = self.by_name.get(surface)
                if not cands:
                    continue
                best = sorted(cands, key=self._rank)
                # keep the best candidate of each kind (a name can be both an NPC and a quest)
                seen_kinds = set()
                for c in best:
                    if c.kind not in seen_kinds:
                        out.append(LinkedEntity(c, surface))
                        seen_kinds.add(c.kind)
                for j in range(i, i + n):
                    used[j] = True
        return out


class Router:
    def __init__(self, embedder: Embedder, linker: EntityLinker):
        self.embedder = embedder
        self.linker = linker
        spec = yaml.safe_load((DATA_DIR / "intents.yaml").read_text(encoding="utf-8"))
        self.labels: list[str] = []
        texts: list[str] = []
        for intent, examples in spec.items():
            for ex in examples:
                self.labels.append(intent)
                texts.append(ex)
        self.matrix = embedder.encode_plain(texts)
        self.last_entities: list[LinkedEntity] = []
        self.last_intents: list[str] = []

    def understand(self, question: str, target: Entity | None = None) -> Understanding:
        q = question.strip()
        sims = self.matrix @ self.embedder.encode_plain([q.lower()])[0]
        per_intent: dict[str, list[float]] = defaultdict(list)
        for label, s in zip(self.labels, sims.tolist()):
            per_intent[label].append(s)
        scores = {k: float(np.mean(sorted(v, reverse=True)[:3])) for k, v in per_intent.items()}
        ranked = sorted(scores, key=scores.get, reverse=True)
        intents = [ranked[0]]
        if scores[ranked[1]] >= scores[ranked[0]] - 0.03:
            intents.append(ranked[1])

        low = q.lower()
        for rx, intent in _RULES:
            if rx.search(low) and intent not in intents:
                intents.append(intent)

        if "DISCOVERY" in intents:
            # "surprise me" is short and social-sounding, but it's a request for lore, not a recap or small talk
            intents = [i for i in intents if i not in _NOT_WITH_DISCOVERY]
        if "SURROUNDINGS" in intents:
            if re.search(r"\b(in the (story|quest|main|game)|in my (journey|story)|story so far)\b", low):
                intents.remove("SURROUNDINGS")             # "where am I in the story?" is about progress
            else:
                drop = {"PROGRESS_OVERVIEW", "HISTORY", "CHITCHAT"}
                if not re.search(r"\b(what (should|do) i do|next|where (do|should) i go|objective)\b", low):
                    drop.add("NEXT_STEP")              # "where am I?" asks about the place, not the next task
                intents = [i for i in intents if i not in drop]
        if "GUIDE" in intents:
            # "where do I find Malborn?" sounds like "where was I?" but asks for directions, not a recap
            intents = [i for i in intents if i not in ("PROGRESS_OVERVIEW", "HISTORY", "CHITCHAT")]
        entities = self.linker.link(q)
        types = sorted({t for w, t in QUESTLINE_WORDS.items() if w in low})
        u = Understanding(q, intents, scores, entities, types)

        if target is not None:
            u.entities.insert(0, LinkedEntity(target, "this"))
        words = set(_WORD.findall(low))
        social = bool(words & _SOCIAL_WORDS) or ranked[0] in ("CHITCHAT", "META_HELP")
        follow_up = (bool(words & _PRONOUNS) or (len(words) <= 4 and not social)) and "DISCOVERY" not in intents
        if not u.entities and follow_up and self.last_entities:
            u.entities = list(self.last_entities)          # follow-up: "what about her?", "and the Companions?"
            u.resolved_from_context = True
            if set(u.intents) <= {"CHITCHAT", "META_HELP"} and self.last_intents:
                u.intents = list(self.last_intents)

        for le in u.entities:
            kind_intent = {"quest": "QUEST_DETAIL", "npc": "NPC", "location": "LOCATION"}.get(le.entity.kind)
            if kind_intent and kind_intent not in u.intents:
                u.intents.append(kind_intent)
        if types and "QUEST_DETAIL" not in u.intents and "NEXT_STEP" not in u.intents:
            u.intents.append("QUEST_DETAIL")
        if ("NPC" in u.intents or "LOCATION" in u.intents) and "LORE" not in u.intents:
            u.intents.append("LORE")       # who/what someone or somewhere is, from the lore library

        if u.entities:
            self.last_entities = u.entities
        if not set(u.intents) <= {"CHITCHAT", "META_HELP"}:
            self.last_intents = u.intents
        return u


_STOP_NAMES = {
    "you", "the", "and", "what", "who", "how", "where", "when", "why", "this", "that", "here", "there",
    "next", "help", "game", "story", "quest", "quests", "lore", "book", "note", "letter", "journal",
    "dragon", "dragons", "skyrim", "home", "house", "now", "time", "man", "woman", "boy", "girl",
    "guard", "bandit", "wolf", "bear", "giant", "draugr", "vampire", "werewolf", "thief", "courier",
    "unbound", "rumors", "favor", "friend", "door", "chest", "the way", "follower", "it", "his",
}
