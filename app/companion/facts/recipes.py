"""Evidence gathering: deterministic fact recipes per intent + spoiler-filtered lore retrieval."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from ..formats.ess.globals import RefResolver
from ..guide.pack import mention_score
from ..journal.journal import Session as JournalSession
from ..journal.summary import condense_session, events_about
from ..lore.index import Hit
from ..nlu.router import Understanding
from ..world.quests import QUEST_TYPES
from ..world.store import World
from .progress import ProgressReport, QuestProgress

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SPOILER_NONE, SPOILER_HINTS, SPOILER_DIRECTIONS, SPOILER_FULL = 0, 1, 2, 3
SPOILER_NAMES = {0: "none", 1: "hints", 2: "directions", 3: "full"}

MAX_ACTIVE_QUESTS = 12
MAX_LORE = 6
MAX_SESSIONS = 10        # journal sessions given to the model at once (first + most recent)
MAX_UESP = 3             # at most this many UESP wiki passages per answer
GUIDE_SECTION_CHARS = 1800   # walkthrough text per section handed to the model
OBJECTIVE_ECHO = 66          # how much of an active objective a question must echo to pick that quest
STORY_CHARS = 4200           # journal text for a whole storyline, shared out over its chapters
CHAPTER_CHARS = 420
ABOUT_CHARS = 1200           # journal lines about one quest/person/place
BOOK_PARTS = 4               # parts of a pointed-at book handed to the model (~1,000 words)

# "Surprise me" draws from bite-sized lore, not dialogue.
DISCOVERY_KINDS = {"loading_screen", "book"}
# Words that carry no topic in "tell me a cool fact about Elder Scrolls lore".
_DISCOVERY_FILLER = set("""
tell me a an the some any cool fun interesting random surprising weird strange obscure little known fact facts
thing things story stories tale tales bit piece lore about of on in from something anything new please give share
teach surprise did you know elder scrolls scroll skyrim tamriel game world universe series i'd like to want hear
""".split())

HIGHLIGHT_STATS = [
    "Quests Completed", "Main Quests Completed", "Side Quests Completed", "Daedric Quests Completed",
    "Locations Discovered", "Dungeons Cleared", "Dragon Souls Collected", "Shouts Learned", "People Killed",
    "Books Read", "Days Passed", "Gold Found", "Total Lifetime Bounty",
]


_STAT_FILLER = set("""how many much have has had i my me the a an of in so far did do does done what is are was were total
number count till now ever you we our tell exactly time there to been for and or on at got get this game""".split())
_STAT_VERBS = {"kill": "kill", "slay": "kill", "slain": "kill", "murder": "murder", "find": "found", "found": "found",
               "discover": "discover", "collect": "collect", "complete": "complet", "complet": "complet", "finish": "complet", "clear": "clear",
               "read": "read", "learn": "learn", "steal": "stolen", "stole": "stolen", "pick": "pick", "open": "pick"}


def _singular(w: str) -> str:
    """Rough, for matching only: dragons -> dragon, killed -> kill, wolves -> wolf."""
    if w.endswith("ves"):
        return w[:-3] + "f"
    for suffix, keep in (("ied", "y"), ("ies", "y"), ("ed", ""), ("s", "")):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3 and not w.endswith("ss"):
            return w[:-len(suffix)] + keep
    return w


def _stat_words(name: str) -> set[str]:
    return {_singular(w) for w in re.findall(r"[a-z]+", name.lower())}


@dataclass
class Fact:
    text: str
    source: str = "your save"


@dataclass
class Evidence:
    facts: list[Fact] = field(default_factory=list)
    lore: list[Hit] = field(default_factory=list)
    hidden_by_spoilers: int = 0
    guide_used: bool = False          # a walkthrough excerpt is among the facts
    story: bool = False               # the player's story told from the start: needs more room (prompting/messages)
    chapters: list[str] = field(default_factory=list)    # the story itself, in order (orchestrator/story.py)
    story_now: list[str] = field(default_factory=list)   # whole sentences on where it stands now, for its ending
    lead: str = ""                    # the answer itself, written from the save (orchestrator/lead.py)

    def add(self, text: str, source: str = "your save") -> None:
        if text and all(f.text != text for f in self.facts):
            self.facts.append(Fact(text, source))


STORYLINE_TYPES = {"main_quest": 1, "dawnguard": 10, "dragonborn": 11}     # storylines.yaml key -> quest type


def _clip(text: str, limit: int) -> str:
    """Whole sentences up to `limit` characters (always at least the first one)."""
    out = ""
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        if out and len(out) + len(s) + 1 > limit:
            break
        out = f"{out} {s}".strip()
    return out


_TO_YOU = [(re.compile(p), r) for p, r in [
    (r"\b[Ii] was\b", "you were"), (r"\b[Ii] am\b", "you are"), (r"\b[Ii]'m\b", "you're"), (r"\b[Ww]e were\b", "you were"),
    (r"\bI\b", "you"), (r"\b[Ww]e\b", "you"), (r"\b(me|us)\b", "you"), (r"\b([Mm]y|[Oo]ur)\b", "your"),
    (r"\bmyself\b", "yourself")]]


def _to_you(text: str) -> str:
    """The quest journal is written by the player ("I escaped my execution"). Retelling it, the model sometimes made
    those deeds Fahdon's own, so the story facts speak to the player instead ("you escaped your execution")."""
    for rx, r in _TO_YOU:
        text = rx.sub(r, text.replace("’", "'"))
    return re.sub(r"(^|[.!?]\s+)(you)", lambda m: m[1] + "You", text)


_EVENTS = re.compile(r"\b(4E 20\d|Alduin|(Last )?Dragonborn|return\w*|reform\w*|kill\w*|slay\w*|slain|die[sd]?|death|betray\w*|"
                     r"murder\w*|assassin\w*|later|eventual\w*|would|after)\b")


def introduction(text: str) -> str:
    """Who someone is, from the opening of their UESP article, leaving out what happens in the game."""
    text = re.sub(r"__NOTOC__|^\s*\"[^\"]*\"", "", text.strip()).strip()
    text = re.sub(r"^\"[^\"]*\"\s*", "", text).replace(" in 4E 201", "")
    first, *rest = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    if _EVENTS.search(first):                  # keep the part before the event: "... one of the few surviving Blades"
        cut = [m.start() for m in re.finditer(r",? (and|when|who|during|until|but|which)\b", first[:_EVENTS.search(first).start()])]
        first = next((first[:i] + "." for i in cut if len(first[:i].split()) >= 5), "")
    if not first:
        return ""
    second = rest[0] if rest and not re.search(r"\d", rest[0]) and not _EVENTS.search(rest[0]) else ""
    return f"{first} {second}".strip()


def play_time(game_date: str) -> str:
    try:
        h, m, _s = (int(x) for x in game_date.split("."))
        return f"{h} hours {m} minutes"
    except ValueError:
        return game_date


class EvidenceBuilder:
    def __init__(self, world: World, report: ProgressReport, spoiler_level: int = SPOILER_HINTS):
        self.world = world
        self.report = report
        self.spoiler_level = spoiler_level
        self.refs = RefResolver(report.save)
        self.by_edid = {qp.quest.editor_id: qp for qp in report.quests.values() if qp.quest.editor_id}
        aliases = yaml.safe_load((DATA_DIR / "aliases.yaml").read_text(encoding="utf-8"))
        self.alias_groups = [[a.lower() for a in g] for g in aliases]
        self.sessions: list[JournalSession] = []          # set by the chat session once the journal is built
        self.told: set[str] = set()                       # lore passages already used for "surprise me"
        self.guide = None                                 # GuidePack (UESP walkthroughs), set by the session
        self.scene: dict | None = None                    # live surroundings from the plugin, set per question

    # ---- shared pieces --------------------------------------------------------
    def character_card(self, brief: bool = False) -> str:
        h = self.report.save.header
        if brief:
            return (f"The player's character is {h.player_name}, a {h.player_race.replace('Race', '')} "
                    f"{'woman' if h.player_sex else 'man'}, level {h.player_level}.")
        where = (f"right now in {self._place_line()}" if self.scene else f"last saved in {h.player_location}")
        return (f"The player's character is {h.player_name}, a {h.player_race.replace('Race', '')} "
                f"{'woman' if h.player_sex else 'man'}, level {h.player_level}, {where}. "
                f"Play time: {play_time(h.game_date)}.")

    # ---- live surroundings (from the in-game plugin) --------------------------------------------
    def _place_line(self) -> str:
        sc = self.scene or {}
        places = [p for p in sc.get("places") or [] if p]
        cell = sc.get("cell") or ""
        parts = places[:3] or ([cell] if cell else [])
        line = " → ".join(parts) if parts else "an unnamed place"
        if cell and places and cell not in places:
            line = f"{cell} ({line})"
        return line + (", indoors" if sc.get("interior") else ", outdoors")

    def live_facts(self, ev: Evidence, detailed: bool) -> None:
        """What the game reports right now. Always one short line; people nearby only when asked about surroundings."""
        sc = self.scene
        if not sc:
            return
        bits = [f"The player is in {self._place_line()}"]
        if sc.get("time"):
            bits.append(f"it is {sc['time']}")
        if sc.get("weather"):
            bits.append(f"the weather is {sc['weather']}")
        if sc.get("in_combat"):
            bits.append("the player is IN COMBAT")
        ev.add("Live from the game right now: " + "; ".join(bits) + ".", "the game, right now")
        from companion.prompting.fahdon import scene_lines   # same wording the fine-tuned model was trained on
        lines = scene_lines(sc)
        goal = [x for x in lines if x.startswith("Your friend's current goal")]
        if goal:                                               # "where now" needs it even without a place word
            ev.add(goal[0].replace("Your friend's", "The player's"), "the game, right now")
        if not detailed:
            return
        for x in lines:
            if x.startswith(("Your friend is facing", "Nearby:", "Known places nearby:")):
                ev.add(x.replace("Your friend's", "The player's").replace("your friend's", "the player's").replace("Your friend", "The player")
                       .replace("Nearby:", "People and creatures near the player right now:"), "the game, right now")

    def _started(self, qp: QuestProgress | None) -> bool:
        """The player has seen this quest (objective, journal text or completion)."""
        return bool(qp and qp.player_started)

    def _active_in_game(self, qp: QuestProgress | None) -> bool:
        """The quest has run at all (dialogue quests run without any journal entry)."""
        return bool(qp and (qp.state.completed or qp.state.running or qp.state.done_stages()))

    def storyline_facts(self, ev: Evidence) -> None:
        for sl in self.report.storylines:
            if not sl.started:
                ev.add(f"{sl.title} questline: not started.")
                continue
            qp = sl.current
            if sl.finished:
                ev.add(f"{sl.title} questline: finished (final quest \"{qp.name}\" completed).")
                continue
            objs = "; ".join(qp.objective_texts(qp.state.active_objectives())) or "none shown"
            ev.add(f"{sl.title} questline: step {sl.step} of {sl.total}, current quest \"{qp.name}\" "
                   f"({qp.status}). Current objective: {objs}. Latest journal entry: \"{qp.latest_journal() or ''}\"")

    # ---- the whole story, in order ---------------------------------------------------------------
    def story_facts(self, ev: Evidence, question: str = "", types: list[int] | None = None) -> None:
        """The player's story so far, oldest first: one fact per chapter of a storyline, from the quest journal.
        Scope: the storyline or guild the question names, otherwise the main quest plus a line on everything else."""
        ev.story = True
        low, types = question.lower(), list(types or [])
        named = [sl for sl in self.report.storylines
                 if STORYLINE_TYPES.get(sl.key) in types
                 or (sl.key != "main_quest" and re.search(rf"\b{sl.title.lower()} (dlc|story|quest|main)", low))]
        for sl in named or ([] if types else self.report.storylines[:1]):
            ev.chapters += self._storyline_chapters(ev, sl)
        for t in types:
            if t not in STORYLINE_TYPES.values():
                self.questline(ev, t)
        for sl in (named or self.report.storylines) if ev.chapters else []:
            goals = [g[0].lower() + g[1:] for g in self._goals(sl)]
            if goals:
                lead = "Your next step is to" if not ev.story_now else f"In the {sl.title} tale, you still have to"
                ev.story_now.append(f"{lead} {' and '.join(goals[:2])}.")
        if named or types:
            return
        for sl in self.report.storylines[1:]:
            if sl.started:
                self._storyline_chapters(ev, sl, limit=CHAPTER_CHARS // 2)
        # guilds and the war: where each stands now. (The game marks both sides' joining quests as completed, so
        # listing those would have the player join the Legion AND the Stormcloaks.)
        for t in (5, 2, 3, 4, 9):
            qps = [qp for qp in self.report.quests.values() if qp.quest.type == t and qp.is_player_facing
                   and self._started(qp) and qp.latest_journal()]
            now = [qp for qp in qps if qp.status == "in progress"] if t == 9 else qps
            if now:
                qp = max(now, key=lambda q: ((q.quest.editor_id or "").startswith("CWObj"), q.quest.editor_id or ""))
                ev.add(f"{QUEST_TYPES[t]}: {_to_you(_clip(qp.latest_journal(), CHAPTER_CHARS // 2))}")
        done = [qp.name for qp in self.report.completed_quests() if qp.quest.type in (7, 8) and qp.name]
        if done:
            done = sorted(set(done))
            ev.add("Other adventures finished along the way: " + ", ".join(done[:14]) + ".")
            if ev.chapters:
                more = len(done) - 3
                ev.story_now.insert(0, "Along the way you also finished " + ", ".join(done[:3]) +
                                    (f" and {more} other adventures." if more > 1 else "."))

    @staticmethod
    def _goals(sl) -> list[str]:
        if not sl.started or sl.finished:
            return []
        return [t for t in sl.current.objective_texts(sl.current.state.active_objectives()) if t]

    def _storyline_chapters(self, ev: Evidence, sl, limit: int | None = None) -> list[str]:
        """Adds one fact per started quest of the storyline, in order, then where it stands; returns the former."""
        if not sl.started:
            ev.add(f"{sl.title} questline: not started.")
            return []
        limit = limit or min(CHAPTER_CHARS, STORY_CHARS // len(sl.chapters))
        chapters = []
        for qp in sl.chapters:
            state = "finished" if qp.completed else "NOT DONE YET, this is where you are now"
            # no "Main Quest, ... (finished)": he told that as "you finished the main quest"
            chapters.append(f"The quest \"{qp.name}\" ({state}): {_to_you(_clip(qp.latest_journal() or '', limit))}")
            ev.add(chapters[-1])
        if sl.finished:
            ev.add(f"The {sl.title} questline is finished.")
        else:
            objs = "; ".join(self._goals(sl))
            ev.add(f"{sl.title}: now at step {sl.step} of {sl.total}" + (f". Next: {objs}." if objs else "."))
        return chapters

    def active_quest_facts(self, ev: Evidence, limit: int = MAX_ACTIVE_QUESTS) -> None:
        story = {sl.current.quest.formkey for sl in self.report.storylines if sl.current}
        active = [qp for qp in self.report.active_quests() if qp.quest.formkey not in story]
        active.sort(key=lambda qp: (qp.quest.type not in (1, 10, 11, 2, 3, 4, 5, 7, 9), -qp.quest.priority))
        for qp in active[:limit]:
            objs = "; ".join(qp.objective_texts(qp.state.active_objectives()))
            ev.add(f"Active quest \"{qp.name}\" ({qp.quest.type_name}). Objective: {objs}.")
        if len(active) > limit:
            ev.add(f"There are {len(active) - limit} more active quests not listed here.")
        misc = self.report.misc_objectives()
        if misc:
            ev.add("Miscellaneous objectives: " + "; ".join(misc[:15]) +
                   (f" (and {len(misc) - 15} more)" if len(misc) > 15 else "") + ".")

    def completed_summary(self, ev: Evidence) -> None:
        by_type: dict[str, list[str]] = {}
        for qp in self.report.completed_quests():
            by_type.setdefault(qp.quest.type_name if qp.quest.type else "Other", []).append(qp.name or "?")
        for t, names in sorted(by_type.items()):
            ev.add(f"Completed {t} quests: {', '.join(sorted(names))}.")

    def quest_detail(self, ev: Evidence, qp: QuestProgress) -> None:
        by_index = {s.index: s for s in qp.quest.stages}
        journal: list[str] = []
        for idx in qp.state.done_stages():
            st = by_index.get(idx)
            if st:
                for e in st.log:
                    if e.text:
                        t = qp._t(e.text)
                        if t not in journal:
                            journal.append(t)
                        break
        status = qp.status if self._started(qp) else "not started"
        ev.add(f"Quest \"{qp.name}\" ({qp.quest.type_name}): {status}.")
        if journal:
            ev.add(f"Journal entries for \"{qp.name}\", oldest first: " + " | ".join(journal))
        done = qp.objective_texts(qp.state.completed_objectives())
        if done:
            ev.add(f"Completed objectives in \"{qp.name}\": " + "; ".join(done) + ".")
        active = qp.objective_texts(qp.state.active_objectives())
        if active:
            ev.add(f"Current objectives in \"{qp.name}\": " + "; ".join(active) + ".")

    def questline(self, ev: Evidence, qtype: int) -> None:
        qps = [qp for qp in self.report.quests.values()
               if qp.quest.type == qtype and qp.is_player_facing and self._started(qp)]
        label = QUEST_TYPES.get(qtype, "?")
        if not qps:
            ev.add(f"The player has not started any {label} quests.")
            return
        for qp in sorted(qps, key=lambda q: (not q.state.completed, q.quest.editor_id or "")):
            line = f"{label} quest \"{qp.name}\": {qp.status}."
            j = qp.latest_journal()
            if j:
                line += f" Latest journal entry: \"{j}\""
            ev.add(line)

    def _quests_involving(self, fk: tuple[str, int], name: str) -> list[QuestProgress]:
        out = []
        for qp in self.report.quests.values():
            if not (qp.is_player_facing and self._started(qp)):
                continue
            # match by name too: a named character can have several records (Miraak has three)
            hit = any(a.unique_actor == fk or (a.unique_actor and (i := self.world.forms.info(a.unique_actor))
                                               and i.name == name) for a in qp.quest.aliases)
            if not hit:
                for refid in qp.state.alias_fills.values():
                    fid = self.refs.runtime_formid(refid)
                    rk = self.refs.formkey(fid) if fid is not None else None
                    info = self.world.forms.info(rk) if rk else None
                    if rk == fk or (info and info.name == name):
                        hit = True
                        break
            if not hit and name and len(name) > 3:
                hit = any(name in (qp._t(e.text) or "") for s in qp.quest.stages for e in s.log
                          if s.index in qp.state.done_stages())
            if hit:
                out.append(qp)
        return out

    def entity_facts(self, ev: Evidence, entity) -> None:
        involved = self._quests_involving(entity.formkey, entity.name)
        kind = {"npc": "character", "location": "place", "faction": "faction"}.get(entity.kind, entity.kind)
        if involved:
            parts = []
            for qp in involved[:8]:
                j = qp.latest_journal()
                parts.append(f"\"{qp.name}\" ({qp.status})" + (f": \"{j}\"" if j else ""))
            ev.add(f"Quests the player has started that involve the {kind} {entity.name}: " + " | ".join(parts))
        else:
            ev.add(f"No started quest in the player's save involves the {kind} {entity.name}.")

    def stats(self, ev: Evidence, question: str) -> None:
        """Also writes the answer (ev.lead) for "how many ...": given only the facts, he still added a 13th dragon."""
        counting = bool(re.search(r"\b(how (many|much)|number of|count)\b", question.lower()))
        stats = self.report.stats
        words = {_singular(w) for w in re.findall(r"[a-z]+", question.lower())} - _STAT_FILLER
        things = words - set(_STAT_VERBS)          # "dragons" in "how many dragons have I killed"
        named = [k for k in stats if things & _stat_words(k)]
        verbs = {_STAT_VERBS[w] for w in words & set(_STAT_VERBS)}
        exact = [k for k in named if not verbs or verbs & _stat_words(k)]
        if things and not exact:
            # say so, or he passes off the nearest number: "dragons" got the number of undead
            ev.add(f"The save keeps no count for exactly that ({' '.join(sorted(things))}), so the true number is unknown.")
            if "dragon" in things and "Dragon Souls Collected" in stats:
                ev.add(f"What the save does count: {stats['Dragon Souls Collected']} dragon souls absorbed, and a soul "
                       "comes from a slain dragon.")
                if counting:
                    ev.lead = (f"No one kept a tally of the dragons themselves, only of their souls: you've absorbed "
                               f"{stats['Dragon Souls Collected']}, each from a dead dragon.")
                return
        by_verb = [k for k in stats if verbs & _stat_words(k)] if not named else []
        keys = exact or named or by_verb or [k for k in HIGHLIGHT_STATS if k in stats]
        ev.add("Statistics from the save: " + "; ".join(f"{k}: {stats[k]}" for k in keys[:20]) + ".")
        asked = things | verbs
        tight = [k for k in exact if _stat_words(k) == asked]      # "quests completed", not each guild's count too
        told = [f"{stats[k]:,} {k.lower()}" for k in (tight or [k for k in exact if stats[k]] or by_verb)[:6]]
        if counting and told:
            tally = (", ".join(told[:-1]) + " and " if told[1:] else "") + told[-1]
            ev.lead = f"By my tally, {tally}." if exact or not things else \
                f"No one kept a tally of exactly that. What I can give you: {tally}."

    # ---- lore -------------------------------------------------------------------
    def lore_allowed(self, chunk) -> bool:
        if self.spoiler_level >= SPOILER_FULL or not chunk.quest:
            return True
        return self._active_in_game(self.by_edid.get(chunk.quest))

    def expand_query(self, question: str, u: Understanding) -> str:
        extra: list[str] = [le.entity.name for le in u.entities]
        low = question.lower()
        for group in self.alias_groups:
            if any(a in low for a in group):
                extra.extend(group)
        return question + (" " + " ".join(dict.fromkeys(extra)) if extra else "")

    def lore(self, ev: Evidence, question: str, u: Understanding, k: int = MAX_LORE) -> None:
        idx = self.world.lore
        query = self.expand_query(question, u)
        unfiltered = idx.search(query, k=k, mode="hybrid")
        hits = idx.search(query, k=k * 2, mode="hybrid", allowed=self.lore_allowed)
        # The UESP pack fills gaps; the game's own books, dialogue and loading screens stay the main voice.
        wiki = [h for h in hits if h.chunk.kind == "uesp"][:MAX_UESP]
        game = [h for h in hits if h.chunk.kind != "uesp"]
        keep = {id(h) for h in wiki + game[:k - len(wiki)]}
        ev.lore = [h for h in hits if id(h) in keep][:k]
        own = {c.id: c for le in u.entities if (c := self._who_is(le.entity)) is not None}
        if own:                # the search often returned only Delphine's lines, never the page saying who she is
            ev.lore = ([Hit(c, 1.0) for c in list(own.values())[:2]] + [h for h in ev.lore if h.chunk.id not in own])[:k]
        ev.hidden_by_spoilers = sum(1 for h in unfiltered if not self.lore_allowed(h.chunk))

    def _article(self, name: str):
        """The opening of the UESP article with exactly this title, if there is one."""
        if not hasattr(self.world, "_articles"):
            self.world._articles = {}
            for c in self.world.lore.chunks:
                m = re.match(r"\[UESP wiki: (.+?)(?: — part 1/\d+)? \| ", c.header) if c.kind == "uesp" else None
                if m and " — " not in m[1]:
                    self.world._articles.setdefault(m[1].lower(), c)
        return self.world._articles.get(name.lower())

    def _who_is(self, entity):
        """The article about this person or place. If the spoiler filter hides it (it tells of Skyrim's events) but the
        player has met them in a quest, just the opening that says who they are, without those events."""
        c = self._article(entity.name) if entity.kind in ("npc", "location", "faction") else None
        if c is None or self.lore_allowed(c):
            return c
        if entity.kind != "npc" or not self._quests_involving(entity.formkey, entity.name):
            return None
        text = introduction(c.text)
        return replace(c, text=text, quest=None) if text else None

    def book_passages(self, ev: Evidence, formkey: tuple[str, int], limit: int = BOOK_PARTS) -> None:
        """The text of a book the player is pointing at, first parts first, ahead of any other lore."""
        parts = sorted((c for c in self.world.lore.chunks if c.formkey == formkey and c.kind in ("book", "note")),
                       key=lambda c: c.part)
        if not parts:
            return
        book = [Hit(c, 1.0) for c in parts[:limit]]
        others = [h for h in ev.lore if h.chunk.formkey != formkey][:2]
        ev.lore = book + others
        if len(parts) > limit:
            ev.add(f"The book \"{parts[0].title}\" has {len(parts)} parts; only the first {limit} are included here.",
                   "your game")

    @staticmethod
    def topic_of(question: str) -> str:
        """What's left of a 'tell me a cool fact about X' request once the filler is gone ('' = no topic)."""
        words = [w for w in re.findall(r"[a-z']+", question.lower()) if w not in _DISCOVERY_FILLER]
        return " ".join(words)

    def discovery(self, ev: Evidence, question: str, u: Understanding) -> None:
        """'Surprise me': bite-sized lore (loading screens, book openings), partly tied to where the player is
        and what they're doing, never repeating what Fahdon already told this session."""
        topic = self.topic_of(question)
        if topic:
            self.lore(ev, topic, u, k=MAX_LORE * 2)
            fresh = [h for h in ev.lore if h.chunk.id not in self.told] or ev.lore
            # facts read better from books and loading screens than from dialogue fragments
            written = [h for h in fresh if h.chunk.kind in DISCOVERY_KINDS | {"note"}]
            ev.lore = (written if len(written) >= 3 else fresh)[:MAX_LORE]
        else:
            h = self.report.save.header
            context = [h.player_location] + [sl.current.name for sl in self.report.storylines
                                             if sl.current and not sl.finished and sl.current.name]
            near = self.world.lore.search(" ".join(context), k=12, mode="hybrid", allowed=self.lore_allowed)
            near = [x for x in near if x.chunk.id not in self.told and x.chunk.kind in DISCOVERY_KINDS]
            pool = [c for c in self.world.lore.chunks if c.kind in DISCOVERY_KINDS and c.part == 1
                    and c.id not in self.told and self.lore_allowed(c)]
            rng = random.Random()
            picked = near[:3] + [Hit(c, 0.0) for c in rng.sample(pool, min(3, len(pool)))]
            rng.shuffle(picked)
            ev.lore = picked
        self.told.update(x.chunk.id for x in ev.lore)

    # ---- guide (UESP walkthroughs) ------------------------------------------------
    def _guide_targets(self, u: Understanding) -> tuple[list[QuestProgress], bool]:
        """Which of the player's quests the question is about, and whether the question named it.
        Order: named quests; active quests whose objective the question echoes ("temple of miraak" ->
        "Reach the Temple of Miraak"); active quests involving a named person or place; else the main story."""
        out: list[QuestProgress] = []
        for le in u.entities:
            e = le.entity
            if e.kind == "quest":
                qp = self.report.quests.get(e.formkey)
                if qp is not None and qp.player_started:
                    out.append(qp)
        if not out:
            scored = []
            for qp in self.report.active_quests():
                said = " ".join(qp.objective_texts(qp.state.active_objectives()))
                score = max(mention_score(said, u.question), mention_score(u.question, said))
                if score >= OBJECTIVE_ECHO:
                    scored.append((score, qp))
            out += [qp for _s, qp in sorted(scored, key=lambda x: -x[0])[:2]]
        if not out:
            for le in u.entities:
                if le.entity.kind in ("npc", "location"):
                    out += [qp for qp in self._quests_involving(le.entity.formkey, le.entity.name)
                            if qp.status == "in progress"][:2]
        explicit = bool(out)
        if not out:
            for sl in self.report.storylines:
                if sl.current and not sl.finished and sl.current.status == "in progress":
                    out.append(sl.current)
                    break
        seen, unique = set(), []
        for qp in out:
            if qp.quest.formkey not in seen:
                seen.add(qp.quest.formkey)
                unique.append(qp)
        return unique[:2], explicit

    def quick_step(self, qp: QuestProgress) -> str | None:
        """The walkthrough's one line on the current step, when the spoiler setting allows a hint."""
        entry = self.guide.find(qp) if self.guide is not None and self.spoiler_level > SPOILER_NONE else None
        i = entry.current_quick(qp) if entry is not None else None
        return entry.quick[i] if i is not None else None

    def guide_facts(self, ev: Evidence, targets: list[QuestProgress]) -> None:
        """Walkthrough text for the player's current step only. HINTS gets just the short step and the section
        title (so vagueness doesn't depend on the model); DIRECTIONS the current section; FULL also the next one."""
        if self.guide is None or self.spoiler_level == SPOILER_NONE:
            return
        for qp in targets:
            entry = self.guide.find(qp)
            if entry is None or qp.completed:
                continue
            src = f"UESP walkthrough: {entry.title} · {entry.url}"
            objective = "; ".join(qp.objective_texts(qp.state.active_objectives())) or "none shown"
            sec = entry.current_section(qp)
            if sec is not None and entry.sections:
                if self.spoiler_level == SPOILER_HINTS:
                    ev.add(f"UESP walkthrough for \"{qp.name}\": the player's current objective ({objective}) "
                           f"is covered in the section titled \"{entry.sections[sec]['heading']}\".", src)
                else:
                    upto = sec + (2 if self.spoiler_level >= SPOILER_FULL else 1)
                    for s in entry.sections[sec:upto]:
                        body = s["text"][:GUIDE_SECTION_CHARS] + ("…" if len(s["text"]) > GUIDE_SECTION_CHARS
                                                                  else "")
                        ev.add(f"UESP walkthrough for \"{qp.name}\" covering the player's current objective "
                               f"({objective}), section \"{s['heading']}\": {body}", src)
            qi = entry.current_quick(qp)
            if qi is not None:
                steps = entry.quick[qi:qi + (4 if self.spoiler_level >= SPOILER_FULL else 1)]
                ev.add(f"UESP quick walkthrough, current step of \"{qp.name}\": " + " ".join(steps), src)
            if self.spoiler_level >= SPOILER_DIRECTIONS:
                where = {k: v for k, v in entry.infobox.items() if k.lower() in ("giver", "loc")}
                if where:
                    ev.add(f"UESP quest info for \"{qp.name}\": " + "; ".join(f"{k}: {v}" for k, v in where.items()),
                           src)
            ev.guide_used = ev.guide_used or sec is not None or qi is not None

    # ---- journal ------------------------------------------------------------------
    def journal_sessions(self, ev: Evidence, last: int | None = None) -> None:
        """Condensed play sessions, oldest first (the earliest save on record is the baseline)."""
        sessions = self.sessions
        if not sessions:
            return
        chosen = sessions if last is None else sessions[-last:]
        if last is None and len(sessions) > MAX_SESSIONS:
            chosen = sessions[:1] + sessions[-(MAX_SESSIONS - 1):]
        for s in chosen:
            ev.add("Journal: " + condense_session(s, baseline=s is sessions[0]), "your journal")

    def journal_about(self, ev: Evidence, name: str) -> None:
        lines = events_about(self.sessions, name)
        while len(lines) > 1 and sum(map(len, lines)) > ABOUT_CHARS:
            lines.pop(0)                         # keep the newest: one huge fact would crowd out all the others
        if lines:
            ev.add(f"Journal entries about {name}, oldest first: " + " | ".join(lines), "your journal")

    # ---- main entry -------------------------------------------------------------
    def build(self, u: Understanding) -> Evidence:
        ev = Evidence()
        intents = set(u.intents)
        small_talk = not intents - {"CHITCHAT", "META_HELP"}
        ev.add(self.character_card(brief=small_talk))     # given his quests, he answers "hi" with a quest report
        self.live_facts(ev, detailed=bool(intents & {"SURROUNDINGS", "NPC", "LOCATION"}))
        if u.story:
            self.story_facts(ev, u.question, u.questline_types)    # first, so the facts budget never cuts it
            return ev
        if intents & {"GUIDE", "NEXT_STEP"}:
            targets, explicit = self._guide_targets(u)
            self.guide_facts(ev, targets)    # first, so the facts budget never cuts the walkthrough
            if explicit and "GUIDE" in intents:
                # a question about one quest gets help with that quest, not a tour of the others
                intents.discard("NEXT_STEP")
                u.intents = [i for i in u.intents if i != "NEXT_STEP"]
        if intents & {"PROGRESS_OVERVIEW", "NEXT_STEP"}:
            self.storyline_facts(ev)
            self.active_quest_facts(ev)
        if "PROGRESS_OVERVIEW" in intents:
            self.journal_sessions(ev, last=2)
            self.completed_summary(ev)
        if "HISTORY" in intents:
            self.journal_sessions(ev)
        for le in u.entities:
            if "HISTORY" in intents or le.entity.kind in ("quest", "npc", "location"):
                self.journal_about(ev, le.entity.name)
        for t in u.questline_types:
            self.questline(ev, t)
        for le in u.entities:
            e = le.entity
            if e.kind == "quest":
                qp = self.report.quests.get(e.formkey)
                if qp is not None:
                    self.quest_detail(ev, qp)
                else:
                    ev.add(f"The player has not started the quest \"{e.name}\".")
            elif e.kind in ("npc", "location", "faction"):
                self.entity_facts(ev, e)
        if "QUEST_DETAIL" in intents and not u.entities and not u.questline_types:
            self.storyline_facts(ev)
            self.completed_summary(ev)
        if "STATS" in intents:
            self.stats(ev, u.question)
        if "DISCOVERY" in intents:
            self.discovery(ev, u.question, u)
        elif intents & {"LORE", "NPC", "LOCATION"}:
            self.lore(ev, u.question, u)
        return ev
