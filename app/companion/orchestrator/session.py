"""A chat session over one save: understand -> fast path or evidence -> prompt -> stream -> guard."""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import yaml

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from ..discovery import GameEnvironment, latest_save  # noqa: E402
from ..facts.progress import build_report  # noqa: E402
from ..facts.recipes import SPOILER_FULL, SPOILER_HINTS, Evidence, EvidenceBuilder  # noqa: E402
from ..formats.ess import read_save  # noqa: E402
from ..formats.gamedata import GameData  # noqa: E402
from ..guards.streaming import StreamGuard  # noqa: E402
from ..llm.gateway import LLMError, LLMGateway, StreamStats  # noqa: E402
from ..llm.local import LocalEngine  # noqa: E402
from ..memory import Memory, make_summarizer  # noqa: E402
from ..lore.index import Embedder  # noqa: E402
from ..nlu.router import EntityLinker, LinkedEntity, Router, Understanding  # noqa: E402
from ..guide.pack import GuidePack  # noqa: E402
from ..nlu.speller import Speller  # noqa: E402
from ..journal.journal import Journal  # noqa: E402
from ..prompting.local_prompt import build_local_messages  # noqa: E402
from ..prompting.prompts import build_messages, format_evidence, system_prompt  # noqa: E402
from ..prompting.templates import render  # noqa: E402
from ..world.store import EMBED_MODEL, WorldStore  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_NOT_WITH_BOOK = {"CHITCHAT", "META_HELP", "PROGRESS_OVERVIEW", "HISTORY", "NEXT_STEP", "STATS"}
_TIME_ONLY = re.compile(r"^\s*(what('s| is) the )?(time|date|day)( is it| today)?\??\s*$|^\s*what time is it\??\s*$|"
                        r"^\s*what day is it\??\s*$|^\s*what('s| is) the date\??\s*$")

# the help card only for an unmistakable request for it; "can you actually do that?" mid-talk is a question to him
_HELP_ASK = re.compile(r"^\W*(help|/help|\?|commands|how (do|does) (i|this|it) (use|work)\b.*|what can (you|u) (do|answer|help with)"
                       r"( for me)?|how (do|can) i use (you|u|this|fahdon)\b.*)\W*$")

FORGET_COMMANDS = {"/forget", "/forget everything"}
FORGET_REPLY = "(Fahdon's memory of your talks has been wiped. He starts fresh with you.)"


def _groq_or_none() -> LLMGateway | None:
    try:
        return LLMGateway()
    except LLMError as e:          # no Groq key: fine when the local model runs
        if e.code != "NO_KEY":
            raise
        return None


HELP_TEXT = (
    "I'm Fahdon (\"friend\" in the tongue of dragons). Ask me anything about your journey or the world of "
    "Skyrim, for example:\n"
    "  - Where was I in the story? / What should I do next?\n"
    "  - What did I do in the Companions questline?\n"
    "  - Who is Delphine? / What happened to the Dwemer?\n"
    "  - How many dragons have I killed?\n"
    "Answers come only from your save and your game's own texts, with sources in [brackets]."
)


@dataclass
class Turn:
    question: str
    corrected: str = ""                 # the question after spelling correction (what the pipeline used)
    answer: str = ""
    understanding: Understanding | None = None
    evidence: Evidence | None = None
    sources: dict[str, str] = field(default_factory=dict)
    cited: list[str] = field(default_factory=list)
    stats: StreamStats | None = None
    fast_path: bool = False
    timings: dict[str, float] = field(default_factory=dict)
    source: str = "app"                 # app window, game overlay, or phone (remote)


class Session:
    def __init__(self, env: GameEnvironment, save_path: Path | None = None, spoiler_level: int = SPOILER_HINTS,
                 progress=print, reuse: "Session | None" = None):
        """`reuse`: a previous session whose model, world store, journal and LLM client can be shared
        (switching saves then takes about a second instead of ~10)."""
        t0 = time.perf_counter()
        self.env = env
        self.save_path = save_path or latest_save(env)
        self.save = read_save(self.save_path)
        load_order = self.save.plugins + self.save.light_plugins
        if reuse is not None and reuse.world.load_order == load_order:
            self.gd, self.embedder, self.world = reuse.gd, reuse.embedder, reuse.world
            self.journal, self.llm, self.local = reuse.journal, reuse.llm, reuse.local
        else:
            self.gd = GameData(env.data_dir, env.language)
            progress("Loading the embedding model…")
            self.embedder = reuse.embedder if reuse is not None else Embedder(EMBED_MODEL)
            progress("Opening the world store…")
            self.world = WorldStore(self.gd).open(load_order, embedder=self.embedder, progress=progress)
            self.journal = Journal(env.saves_dir, self.gd, self.world)
            # local first (Fahdon's fine-tuned model via llama-server), Groq as the fallback; either may be missing
            self.local = reuse.local if reuse is not None else LocalEngine()
            self.llm = reuse.llm if reuse is not None else _groq_or_none()
            if self.llm is not None:
                self.llm.warm()
        self.report = build_report(self.save, self.gd, self.world.quests, self.world.forms)
        self.spoiler_level = spoiler_level
        self.builder = EvidenceBuilder(self.world, self.report, spoiler_level)
        known = {fk for fk, qp in self.report.quests.items() if qp.player_started}
        self.router = Router(self.embedder, EntityLinker(self.world.entities, known))
        if reuse is not None and reuse.world is self.world:
            self.speller = reuse.speller
        else:
            self.speller = Speller.from_fts(self.world.lore.keyword.db, [e.name for e in self.world.entities])
        self.guide = reuse.guide if reuse is not None else GuidePack.load()     # None if not installed
        self.builder.guide = self.guide
        progress("Reading your journal…")
        self.snapshots = self.journal.refresh(progress=progress)
        self.sessions = self.journal.sessions(self.save_path.name, self.snapshots)
        self.builder.sessions = self.sessions
        # his memory of talks with this character: recent exchanges word for word + verified notes (persisted)
        self.memory = Memory(self.save.header.player_name, make_summarizer(self.local, self.llm))
        self.memory.recent = [r for r in self.memory.recent if r.get("a") != HELP_TEXT]   # saved by an older version
        self.history: list[tuple[str, str]] = self.memory.history()
        self.turns: list[Turn] = []
        self.startup_seconds = time.perf_counter() - t0

    # ---- settings -----------------------------------------------------------------
    def set_spoiler_level(self, level: int) -> None:
        if level != self.spoiler_level:
            # answers written under another spoiler level must not shape the next ones (the model tends to
            # copy its earlier answer instead of using the walkthrough it's now allowed to see)
            self.memory.drop_window()
            self.history = []
        self.spoiler_level = level
        self.builder.spoiler_level = level

    def blocked_names(self, question: str, ev: Evidence) -> list[str]:
        """Names of story quests the player hasn't started (spoilers), unless the player or the facts mention them."""
        if self.spoiler_level >= SPOILER_FULL:
            return []
        lines = yaml.safe_load((DATA_DIR / "storylines.yaml").read_text(encoding="utf-8"))
        known_text = (question + " " + " ".join(f.text for f in ev.facts)).lower()
        names = []
        for spec in lines.values():
            for step in spec["steps"]:
                edid = step["id"] if isinstance(step, dict) else step
                qp = self.builder.by_edid.get(edid)
                if qp is not None and qp.player_started:
                    continue
                q = next((q for q in self.world.quests.values() if q.editor_id == edid), None)
                if not q or not q.name or q.name.lower() in known_text:
                    continue
                # quest titles that are also places or people ("The Throat of the World", "Sovngarde")
                # name the thing, not the spoiler
                bare = q.name.lower().removeprefix("the ")
                if bare in self._place_and_people_names:
                    continue
                names.append(q.name)
        return names

    @property
    def _place_and_people_names(self) -> set[str]:
        if not hasattr(self, "_pp_names"):
            self._pp_names = {e.name.lower().removeprefix("the ") for e in self.world.entities
                              if e.kind in ("location", "npc", "worldspace")}
        return self._pp_names

    # ---- fast paths -----------------------------------------------------------------
    def _fast_path(self, u: Understanding, ev: Evidence) -> str | None:
        if set(u.intents) == {"META_HELP"} and _HELP_ASK.search(u.question.lower()):
            return HELP_TEXT
        scene = self.builder.scene
        if (scene and scene.get("time") and set(u.intents) <= {"SURROUNDINGS", "LOCATION"}
                and _TIME_ONLY.search(u.question.lower())):
            # straight from the game clock: exact and instant
            weather = f" The weather: {scene['weather']}." if scene.get("weather") and not scene.get("interior") else ""
            return f"It's {scene['time']}.{weather}"
        if set(u.intents) <= {"STATS"} and not u.entities:
            words = set(re.findall(r"[a-z]+", u.question.lower())) - {"how", "many", "much", "have", "i", "my",
                                                                       "the", "did", "a", "of", "in"}
            hits = [(k, v) for k, v in self.report.stats.items()
                    if words and words <= set(re.findall(r"[a-z]+", k.lower())) | {"killed", "found", "read"}
                    and words & set(re.findall(r"[a-z]+", k.lower()))]
            if 0 < len(hits) <= 3:
                return "From your save: " + "; ".join(f"{k}: {v}" for k, v in hits) + "."
        return None

    # ---- main --------------------------------------------------------------------------
    def _target_entity(self, target: dict | None):
        """The world entity for an in-game crosshair target (by its base object's FormKey), if we know one."""
        base = (target or {}).get("base")
        if not isinstance(base, dict) or not base.get("plugin") or not isinstance(base.get("id"), int):
            return None
        fk = (base["plugin"], base["id"])
        return next((e for e in self.world.entities if e.formkey == fk and e.kind != "npc_generic"), None)

    def _scene_location(self, scene: dict | None):
        """The world entity for the player's live location, if the plugin reported one we know."""
        loc = (scene or {}).get("location")
        if not isinstance(loc, dict) or not loc.get("plugin") or not isinstance(loc.get("id"), int):
            return None
        fk = (loc["plugin"], loc["id"])
        return next((e for e in self.world.entities if e.formkey == fk), None)

    def ask(self, question: str, target: dict | None = None, scene: dict | None = None,
            style: str = "app", source: str = "app") -> Iterator[str]:
        """`target`: what the player points at in game ({"name", "kind", "base": {"plugin", "id"}}), if anything.
        `scene`: the player's live surroundings from the plugin (place, time, weather, people nearby).
        `style`: where the answer is shown: "app" (window, with source tags), or in game "chat" / "quick" / "voice"
        (spoken style, no tags on screen, shorter)."""
        turn = Turn(question)
        turn.source = source
        self.turns.append(turn)
        if question.strip().lower() in FORGET_COMMANDS:
            self.forget_memory()
            turn.answer = FORGET_REPLY
            turn.fast_path = True
            yield FORGET_REPLY
            return
        t = time.perf_counter()
        question = self.speller.correct(question)          # "dwemr" -> "dwemer", "elderscrools" -> "elder scrolls"
        turn.corrected = question
        self.builder.scene = scene
        entity = self._target_entity(target)
        u = self.router.understand(question, target=entity)
        if "SURROUNDINGS" in u.intents and not any(le.entity.kind == "location" for le in u.entities):
            here = self._scene_location(scene)
            if here is not None:
                # "what is this place?": the place the player is standing in becomes the subject
                u.entities.append(LinkedEntity(here, "here"))
                if "LOCATION" not in u.intents:
                    u.intents.append("LOCATION")
        if target and target.get("kind") == "book" and entity is not None:
            # "summarize this" sounds like "summarize my playthrough", but with a book in the crosshair
            # it is about the book: drop the recap-style readings
            u.intents = ["BOOK"] + [i for i in u.intents if i not in _NOT_WITH_BOOK]
        turn.understanding = u
        turn.timings["understand_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        ev = self.builder.build(u)
        if entity is not None and entity.kind == "book":
            self.builder.book_passages(ev, entity.formkey)
        turn.evidence = ev
        turn.timings["evidence_ms"] = (time.perf_counter() - t) * 1000
        target_note = f"{target.get('name') or 'something'} ({target.get('kind', 'object')})" if target else None

        fast = self._fast_path(u, ev)
        if fast:
            turn.fast_path = True
            turn.answer = fast
            if fast is not HELP_TEXT:          # the app's help card isn't something he said
                self._remember(question, fast)
            yield fast
            return

        if self.local is not None and self.local.available():
            msgs = build_local_messages(question, ev, self.spoiler_level, self.history, scene=scene, target=target,
                                        memory=self.memory_notes(),
                                        entity_names=[le.entity.name for le in u.entities if le.entity.name])
            guard = StreamGuard(set(), self.blocked_names(question, ev), hide_citations=True)
            turn.sources, turn.stats = {}, StreamStats()
            parts: list[str] = []
            try:
                for piece in guard.filter(self.local.stream(msgs, max_tokens=200 if style in ("quick", "voice")
                                                            else 350, stats=turn.stats)):
                    parts.append(piece)
                    yield piece
            except LLMError as e:
                # the server went away before saying anything: answer through Groq instead (below)
                if e.code != "LOCAL_DOWN" or parts or self.llm is None:
                    raise
            else:
                turn.answer = "".join(parts).strip()
                turn.timings["blocked_sentences"] = guard.blocked_sentences
                self._remember(question, turn.answer)
                return
        if self.llm is None:
            raise LLMError("No model to answer with: start the local model (app/tools/start_local_model.ps1) "
                           "or add a Groq key.", "NO_ENGINE")

        # walkthrough guidance only when a walkthrough excerpt actually made it into the facts
        prompt_intents = [i for i in u.intents if i != "GUIDE"] + (["GUIDE"] if ev.guide_used else [])
        messages, turn.sources = build_messages(question, ev, self.spoiler_level, self.history,
                                                intents=prompt_intents, target_note=target_note,
                                                player_name=self.save.header.player_name, style=style)
        in_game = style in ("chat", "quick", "voice")
        guard = StreamGuard(set(turn.sources), self.blocked_names(question, ev), hide_citations=in_game)
        turn.stats = StreamStats()
        parts: list[str] = []
        # short answers come from the prompt; this limit only stops runaways (gpt-oss also spends tokens reasoning)
        max_tokens = 450 if style in ("quick", "voice") else 700
        for piece in guard.filter(self.llm.stream(messages, max_tokens=max_tokens, stats=turn.stats)):
            parts.append(piece)
            yield piece
        turn.answer = "".join(parts).strip()
        turn.cited = guard.used_tags
        turn.timings["blocked_sentences"] = guard.blocked_sentences
        self._remember(question, turn.answer)

    def memory_notes(self) -> list[str] | None:
        """Notes about earlier talk that fell out of the history window (companion.memory)."""
        return self.memory.note_texts() or None

    def _remember(self, question: str, answer: str) -> None:
        if answer:
            self.memory.record(question, answer)
            turn = self.turns[-1] if self.turns else None
            self.memory.log(question, answer, source=getattr(turn, "source", "app"),
                            model=getattr(getattr(turn, "stats", None), "model", "") or "")
        self.history = self.memory.history()

    def forget_memory(self) -> None:
        """The player asked him to forget everything about their talks (this character only)."""
        self.memory.forget()
        self.history = []

    @property
    def engine(self) -> str:
        """Which model answers the next question: "local", "groq" or "none"."""
        if self.local is not None and self.local.available():
            return "local"
        return "groq" if self.llm is not None else "none"

    def recap(self, refresh: bool = False) -> Iterator[str]:
        """'Previously in Skyrim...' for the current save; generated once per save and spoiler level, then cached."""
        cached = None if refresh else self.journal.cached_recap(self.save_path.name, self.spoiler_level)
        if cached:
            yield cached
            return
        ev = Evidence()
        ev.add(self.builder.character_card())
        self.builder.storyline_facts(ev)
        self.builder.active_quest_facts(ev, limit=6)
        self.builder.journal_sessions(ev)
        if self.llm is None:            # local only: ask the fine-tuned model in its own format (no citations)
            if self.local is None or not self.local.available():
                raise LLMError("No model to answer with: start the local model or add a Groq key.", "NO_ENGINE")
            msgs = build_local_messages("Remind me where I am in my journey. A short recap, please.", ev,
                                        self.spoiler_level, [])
            guard = StreamGuard(set(), self.blocked_names("", ev), hide_citations=True)
            parts: list[str] = []
            for piece in guard.filter(self.local.stream(msgs, max_tokens=400)):
                parts.append(piece)
                yield piece
            return
        evidence, sources = format_evidence(ev)
        player = self.save.header.player_name
        messages = [{"role": "system", "content": system_prompt(self.spoiler_level, player)},
                    {"role": "user", "content": render("recap.txt", evidence=evidence, player=player)}]
        guard = StreamGuard(set(sources), self.blocked_names("", ev))
        stats = StreamStats()
        parts: list[str] = []
        for piece in guard.filter(self.llm.stream(messages, temperature=0.6, max_tokens=500, stats=stats)):
            parts.append(piece)
            yield piece
        text = "".join(parts).strip()
        if text:
            self.journal.store_recap(self.save_path.name, self.spoiler_level, stats.model, text)

    @property
    def last(self) -> Turn | None:
        return self.turns[-1] if self.turns else None
