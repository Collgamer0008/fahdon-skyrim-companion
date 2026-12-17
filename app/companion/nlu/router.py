"""Query understanding: what kind of question it is (Jev, else intent kNN + rules + judge.py), entity linking, follow-ups."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..lore.index import Embedder
from ..world.store import Entity
from .jev import SURE, Jev
from .judge import Judge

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
                r"what time|time is it|what day|which day|weather|is it (day|night|morning|evening)|surroundings|"
                r"(near|next to|in front of|behind|beside) me)\b"),
     "SURROUNDINGS"),
    (re.compile(r"\b((cool|fun|interesting|random|surprising|weird|strange|obscure|little[- ]known) "
                r"(fact|thing|story|tale|bit|piece|lore)s?|surprise me|something (cool|interesting|new)|"
                r"did you know|tell me something|teach me something)\b"), "DISCOVERY"),
    (re.compile(r"\b(last session|last time i played|when (did )?i|recently|timeline|between (my|the) saves|"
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

# The player wants their story told from the start, not just where they are now ("where was I?").
_MINE = r"(story|journey|adventures?|playthrough|quest ?line|main quest|main story( line)?)"
_STORY = re.compile(
    rf"\b((whole|full|entire|complete) {_MINE}|{_MINE} so far|from (the |my )?(very )?(beginning|start)\b.*"
    rf"\b({_MINE}|now|here)|{_MINE}\b.*\bfrom (the |my )?(very )?(beginning|start)|"
    rf"where (am|are|was|were) (i|we)\b.*{_MINE}.*\b(summar\w*|explain)|"
    rf"(recap|retell|summari[sz]e|sum up|summary of|go over|remind me of|tell me( about)?) (me )?(my|our) (whole |full |entire |main )?{_MINE}|"
    rf"(happened|(have|did) (i|we) (done|do|did)|(i|we)('ve| have)? (done|did))\b.*\b(so far|{_MINE})|"
    rf"how did (i|we) get here)\b")
_OWN_STORY = re.compile(r"\b(my|our|whole|full|entire) ([a-z]+ )?(story|journey|adventures?|playthrough)\b")


# Not the player's own story, however much it sounds like one
_ME = re.compile(r"\b(i|i'?ve|i'?m|my|mine|we|we'?ve|our|with me|to me)\b")
_SOMEONE_ELSE = re.compile(r"\b(your|his|her|their|its)\b.*\b(story|tale|life|past|history|journey)\b|"
                           r"\b(happened to|did|have|are|were) you\b|\byou (end|ended|become|became|get|got)\b")
_STORY_OF = re.compile(r"\b(story|tale|history|legend) (of|behind|about) (?!(my|our|me|the main|what (i|we)|how (i|we))\b)")
_ONE_FACT = re.compile(r"^(so |and |but )*(when\b|(did|have|has|had|am|is|was) i\b|how (many|much|long)\b)")
_WHERE_NOW = re.compile(r"\bwhere\b.*\b(was|am|were|are|did) (i|we)\b|\bleft off\b")
_LEFT_OFF = re.compile(r"\bwhere (was|were) (i|we)\b|\b(i|we) (left|leave) off\b")
_AHEAD = re.compile(r"\b(ahead|next|coming up|hint)\b")
# "explain the dwemer from the beginning" names a new topic; "explain it all from the beginning" doesn't
_NEW_TOPIC = re.compile(r"\b(explain|about|of|behind|describe) (to me )?(the |a |an )?"
                        r"(?!(it|this|that|all|every\w*|whole|full|entire|complete|same|from|again|more|me|my|our|what|how|"
                        r"beg\w*|start|first|last|rest|in|properly|slowly|please|story|quests?|journey)\b)[a-z]{3,}")
_TELL = re.compile(r"\b(recap\w*|retell|summar\w*|explain|whole|full|everything|all of it|beg+in+ing|start)\b")


def wants_story(low: str, names: list[str], sounds_like: bool = False) -> bool:
    """`sounds_like`: its meaning is closest to the story examples. `names`: people, places and quests in the question.
    "What happened in Diplomatic Immunity so far?" is about that quest, but "what have I done in the Dragonborn
    questline?" is a story (Dragonborn is also a quest)."""
    if not sounds_like and not _STORY.search(low):
        return False
    guilds = " ".join(QUESTLINE_WORDS)                # "The Companions" is an entity and also a questline
    others = [n for n in names if n.lower().removeprefix("the ") not in guilds and not re.search(rf"\b{re.escape(n.lower())} (dlc|story|quest|main)", low)]
    return not others or bool(_OWN_STORY.search(low))


# "Explain from the beginning", right after a question about their own story or progress
_FROM_START = re.compile(r"\b(beg+in+ing|start|scratch|whole|full|everything|all of it|summar\w*|in detail|explain|elaborate)\b")
_ABOUT_MY_GAME = {"PROGRESS_OVERVIEW", "HISTORY", "NEXT_STEP"}
_SAVE_FACTS = {"STORY", "PROGRESS_OVERVIEW", "HISTORY", "NEXT_STEP", "QUEST_DETAIL", "STATS"}
_OWN_PROGRESS = re.compile(r"\b(story|story ?line|quest|quest ?line|journey|playthrough|game)\b")

# Nothing to look up, whatever came before: "ok" after a long story isn't a request to tell it again
_SOCIAL_ONLY = set("""ok okay k kk hi hello hey yo hiya thanks thank thx ty you nice cool great good awesome lol lmao haha
hahaha hmm hm oh ah wow damn alright fine friend fahdon man bye goodbye gn gm night morning evening got it i see there
""".split())
_YES_NO = {"yes", "no", "yeah", "yep", "nah", "nope", "sure"}
# "you keep walking", "you know the future, right?": about him, not a question about the player's next step
_ABOUT_HIM = re.compile(r"^(so |but |and )?you\b(?!.*\b(i|me|my|we|what|where|next|hint|ahead|should)\b)")

_WHO_ELSE = re.compile(r"^(and |so |but )?who('s| is| was| are| were) \w")

_SLANG = {"u": "you", "ur": "your", "r": "are", "iam": "i am", "im": "i am", "wat": "what", "wut": "what", "wht": "what",
          "pls": "please", "plz": "please", "n": "and", "abt": "about", "bcz": "because", "dont": "don't", "til": "till",
          "rn": "right now", "nxt": "next", "smth": "something", "frm": "from", "bro": "", "bruh": ""}


def plain(text: str) -> str:
    """Lower case with texting shorthand spelled out, for matching only (the player's own words go to the model)."""
    low = re.sub(r"\b[a-z]+\b", lambda m: _SLANG.get(m.group(0), m.group(0)), text.lower())
    low = re.sub(r"\bwhat( is|'s|s) head\b", "what is ahead", low)
    return re.sub(r"\s{2,}", " ", low).strip() or text.lower()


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
    story: bool = False          # wants their story told from the start (EvidenceBuilder.story_facts)
    resolved_from_context: bool = False
    sorted_by: str = "local"     # or "jev"; `scores` are then Jev's probabilities

    def has(self, intent: str) -> bool:
        return intent in self.intents


class EntityLinker:
    def __init__(self, entities: list[Entity], known_quests: set[tuple[str, int]], common: set[str] | None = None):
        """`common`: ordinary words; with it, people can also be called by first name ("Farengar" Secret-Fire)."""
        self.by_name: dict[str, list[Entity]] = defaultdict(list)
        for e in entities:
            n = _norm(e.name)
            # generic NPCs (no Unique flag: "Bandit", "Skeever") are never linked; named characters
            # may have several records (Miraak has 3) and still count as one person
            if len(n) < 3 or n in _STOP_NAMES or e.kind == "npc_generic":
                continue
            self.by_name[n].append(e)
        firsts: dict[str, dict[str, list[Entity]]] = defaultdict(dict)
        for n, found in list(self.by_name.items()) if common is not None else []:
            first, _, rest = n.partition(" ")
            people = [e for e in found if e.kind == "npc"]
            if rest and people and len(first) >= 5 and first not in common and first not in _STOP_NAMES:
                firsts[first][n] = people
        for first, full in firsts.items():
            if len(full) == 1 and first not in self.by_name:          # two Ulfrics: we can't tell who is meant
                self.by_name[first] = next(iter(full.values()))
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
    def __init__(self, embedder: Embedder, linker: EntityLinker, judge: Judge | None = None,
                 jev: Jev | None = None):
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
        self.judge = judge
        self.jev = jev
        self.forget()

    def forget(self) -> None:
        """Start a new conversation: nothing to follow up on."""
        self.last_entities: list[LinkedEntity] = []
        self.last_intents: list[str] = []
        self.last_story = False
        self.last_question = ""

    def _story(self, low: str, entities: list[LinkedEntity], types: list[int], sounds_like: bool) -> bool:
        """Does the player want their own story told? `sounds_like` comes from the examples or the judge, which both
        say yes too easily."""
        if _STORY.search(low) and wants_story(low, [le.entity.name for le in entities]) and not _SOMEONE_ELSE.search(low):
            return True
        short = len(_WORD.findall(low)) <= 8 and not _ME.search(low) and not _OWN_PROGRESS.search(low)
        after_own = ((self.last_story or bool(set(self.last_intents) & _ABOUT_MY_GAME))
                     and not _NEW_TOPIC.search(low))
        if not sounds_like:
            return short and after_own and not entities and bool(_FROM_START.search(low))
        if _SOMEONE_ELSE.search(low) or _ONE_FACT.search(low) or _AHEAD.search(low) or (_STORY_OF.search(low) and not _ME.search(low)):
            return False
        if _WHERE_NOW.search(low) and not _TELL.search(low):
            return False
        if not (_ME.search(low) or _OWN_PROGRESS.search(low) or after_own or types):
            return False                       # "recount the fall of the Dragon Cult", or "more from the start" about elves
        if types and _TELL.search(low):
            return True                        # "college of winterhold recap, i forgot who ancano is"
        # "since Helgen" is still their whole story; "the story in Blood on the Ice" is about that quest
        return wants_story(low, [le.entity.name for le in entities if le.entity.kind != "location"], True)

    def _instead_of_story(self, low: str) -> list[str]:
        """What was meant when it sounds like a story but isn't their own."""
        if _SOMEONE_ELSE.search(low):
            return ["CHITCHAT"] if re.search(r"\byour?\b", low) else ["NPC"]
        if _STORY_OF.search(low) and not _ME.search(low):
            return ["LORE"]
        if self.last_intents and not _ME.search(low) and not set(self.last_intents) & _SAVE_FACTS:
            return list(self.last_intents)     # "explain more from the start", after a question about the Snow Elves
        return ["PROGRESS_OVERVIEW"]

    def _sort_by(self, picked: dict[str, float], low: str, entities: list[LinkedEntity],
                 types: list[int]) -> tuple[list[str], bool]:
        """(intents, story) from Jev's labels. The story rules keep the last word unless Jev is very sure: it reads
        "what is ur history?" as the player's story and "where am I in the main story? summarize" as one quest."""
        first = next(iter(picked))
        story = self._story(low, entities, types, "STORY" in picked and first not in ("LORE", "NPC", "CHITCHAT"))
        if picked.get("STORY", 0) >= SURE and not _SOMEONE_ELSE.search(low) and not _AHEAD.search(low):
            story = True
        intents = [i for i in picked if i != "STORY"]
        if first == "STORY" and not story:
            meant = ["NEXT_STEP"] if _AHEAD.search(low) else self._instead_of_story(low)
            intents = list(dict.fromkeys(meant + intents))
        if first == "NEXT_STEP" and _ABOUT_HIM.search(low):
            intents = ["CHITCHAT"]
        if _LEFT_OFF.search(low):              # "where was i": about the game they left, not the place they stand in
            intents = ["PROGRESS_OVERVIEW"] + [i for i in intents if i not in ("PROGRESS_OVERVIEW", "SURROUNDINGS")]
        # small talk stays small talk, and a wish for a random fact isn't about the save
        alone = {"CHITCHAT": _SAVE_FACTS, "DISCOVERY": _NOT_WITH_DISCOVERY}.get(intents[0] if intents else "", set())
        return [i for i in intents if i not in alone], story

    def _sort_local(self, q: str, low: str) -> tuple[list[str], dict[str, float], bool]:
        """(intents, scores, sounds like a story) from the examples, the rules and the local judge."""
        sims = self.matrix @ self.embedder.encode_plain([low])[0]
        per_intent: dict[str, list[float]] = defaultdict(list)
        for label, s in zip(self.labels, sims.tolist()):
            per_intent[label].append(s)
        means = {k: float(np.mean(sorted(v, reverse=True)[:3])) for k, v in per_intent.items()}
        ranked = sorted(means, key=means.get, reverse=True)
        scores = {k: means[k] for k in ranked}          # best first
        intents = [ranked[0]]
        # small talk doesn't drag in facts about the save: "I killed the moon" isn't a question about kill counts
        if scores[ranked[1]] >= scores[ranked[0]] - 0.03 and not (ranked[0] == "CHITCHAT" and ranked[1] in _SAVE_FACTS):
            intents.append(ranked[1])
        verdict = self.judge(q, self.last_question) if self.judge else None
        sounds_like_story = (verdict or ranked[0]) == "STORY"
        if "STORY" in intents:                 # not a kind of fact: becomes u.story below, or the next best reading
            intents = list(dict.fromkeys(self._instead_of_story(low) + [i for i in intents if i != "STORY"]))

        for rx, intent in _RULES:
            if rx.search(low) and intent not in intents:
                intents.append(intent)

        if verdict in ("GUIDE", "CHITCHAT") and verdict not in intents and verdict in ranked[:4] + ["GUIDE"]:
            intents.insert(0, verdict)
        if verdict == "CHITCHAT" and "CHITCHAT" in intents:
            intents = [i for i in intents if i not in _SAVE_FACTS]

        if "DISCOVERY" in intents:
            # "surprise me" is short and social-sounding, but it's a request for lore, not a recap or small talk
            intents = [i for i in intents if i not in _NOT_WITH_DISCOVERY]
        if "SURROUNDINGS" in intents:
            if _OWN_PROGRESS.search(low) and re.search(r"\bwhere (am|are) (i|we)\b", low):
                intents.remove("SURROUNDINGS")             # "where am I in the story?" is about progress
                if "PROGRESS_OVERVIEW" not in intents:
                    intents.append("PROGRESS_OVERVIEW")
            else:
                drop = {"PROGRESS_OVERVIEW", "HISTORY", "CHITCHAT"}
                if not re.search(r"\b(what (should|do) i do|next|where (do|should) i go|objective)\b", low):
                    drop.add("NEXT_STEP")              # "where am I?" asks about the place, not the next task
                intents = [i for i in intents if i not in drop]
        if "GUIDE" in intents:
            # "where do I find Malborn?" sounds like "where was I?" but asks for directions, not a recap
            intents = [i for i in intents if i not in ("PROGRESS_OVERVIEW", "HISTORY", "CHITCHAT")]
        return intents, scores, sounds_like_story

    def understand(self, question: str, target: Entity | None = None, typed: str | None = None) -> Understanding:
        """`typed`: the message before spelling correction. Jev reads typos better than the corrector fixes them."""
        q = question.strip()
        low = plain(q)
        typed = (typed or q).strip()
        said = set(re.findall(r"[a-z']+", low))
        if target is None and said and (said <= _SOCIAL_ONLY or (self.last_story and said <= _YES_NO | _SOCIAL_ONLY)):
            return Understanding(q, ["CHITCHAT"], {"CHITCHAT": 1.0})      # the topic before it stays open
        entities = self.linker.link(q)
        types = sorted({t for w, t in QUESTLINE_WORDS.items() if w in low})
        picked = self.jev(typed, self.last_question) if self.jev else None
        if picked:
            intents, story = self._sort_by(picked, low, entities, types)
            u = Understanding(q, intents, picked, entities, types, story=story, sorted_by="jev")
        else:
            intents, scores, sounds_like_story = self._sort_local(q, low)
            u = Understanding(q, intents, scores, entities, types,
                              story=self._story(low, entities, types, sounds_like_story))

        if target is not None:
            u.entities.insert(0, LinkedEntity(target, "this"))
        words = set(_WORD.findall(low))
        small_talk = (u.intents[:1] if picked else list(u.scores)[:1]) in (["CHITCHAT"], ["META_HELP"])
        social = bool(words & _SOCIAL_WORDS) or small_talk
        follow_up = (bool(words & _PRONOUNS) or (len(words) <= 4 and not social)) and "DISCOVERY" not in u.intents
        if _WHO_ELSE.search(low) and not words & _PRONOUNS:
            follow_up = False          # "who is farengar": someone new, even if we don't know the name
        if picked and small_talk:
            follow_up = False          # Jev saw the previous message too: "this is boring" isn't about the last topic
        if u.story:
            u.intents = ["PROGRESS_OVERVIEW"]
        self.last_story, self.last_question = u.story, typed
        if not u.story and not u.entities and follow_up and self.last_entities:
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
        self.last_intents = u.intents
        return u


_STOP_NAMES = {
    "you", "the", "and", "what", "who", "how", "where", "when", "why", "this", "that", "here", "there",
    "next", "help", "game", "story", "quest", "quests", "lore", "book", "note", "letter", "journal",
    "dragon", "dragons", "skyrim", "home", "house", "now", "time", "man", "woman", "boy", "girl",
    "guard", "bandit", "wolf", "bear", "giant", "draugr", "vampire", "werewolf", "thief", "courier",
    "unbound", "rumors", "favor", "friend", "door", "chest", "the way", "follower", "it", "his",
}
