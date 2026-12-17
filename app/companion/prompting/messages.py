"""The messages sent to Fahdon's local model, in the exact layout it was trained on (prompting/fahdon.py):
system = persona + memory notes + recalled pages + journey facts + live scene; then the plain conversation.
"""
from __future__ import annotations

from ..facts.recipes import Evidence
from ..guards.habits import for_history
from .fahdon import SPOILER_LEVELS, system_prompt

HISTORY_TURNS = 12                # = memory.WINDOW; ft3 trained on conversations of up to 12 exchanges
HISTORY_ANSWER_MAX = 600          # characters kept of each earlier answer
MAX_PAGES, PAGE_CHARS = 3, 1200   # like training: 1-3 recalled pages of up to ~1,200-1,500 characters
MAX_FACTS, FACTS_CHARS = 15, 2500
STORY_FACTS, STORY_FACTS_CHARS = 30, 6000     # "tell me my whole story"; training examples went up to 6,000 too
CTX_TOKENS = 8192                 # llama-server -c (start_local_model.ps1)
REPLY_TOKENS = 350
LIVE_SOURCE = "the game, right now"   # recipes.live_facts: these go in as the scene instead


def _tokens(text: str) -> int:
    return int(len(text) / 3.6) + 1          # Qwen3 tokenizer on English prose: ~3.6 characters per token


PAGE_KIND_ORDER = {"uesp": 0, "book": 1}     # then dialogue and the rest


def _other_namesake(title: str, names: list[str]) -> bool:
    """A UESP article about a DIFFERENT person who shares the name: "Delphine Jend" (an ESO-era mage) when the
    question links to Skyrim's Delphine. Topic pages ("Whiterun — Early History") are kept."""
    main = title.split(" — ")[0].strip().lower()
    return any(main != n.lower() and main.startswith(n.lower() + " ") for n in names if n)


def pages_from(ev: Evidence, entity_names: list[str] | None = None) -> list[dict]:
    """The model was trained on encyclopedia-style pages (UESP prose). The app's retrieval also returns raw
    dialogue dumps ("Delphine: You think running will save you?..."), which crowd out the article and made it
    answer "not sure" about Delphine. Articles first, then books, dialogue last (stable within each kind)."""
    hits = sorted(ev.lore, key=lambda h: PAGE_KIND_ORDER.get(h.chunk.kind, 2))
    pages = []
    for h in hits:
        if len(pages) >= MAX_PAGES:
            break
        c = h.chunk
        title = c.header.strip("[]").rsplit(" | ", 1)[0].strip().removeprefix("UESP wiki: ") or "Untitled"
        if c.kind == "uesp" and _other_namesake(title, entity_names or []):
            continue
        text = c.text if len(c.text) <= PAGE_CHARS else c.text[:PAGE_CHARS].rsplit(" ", 1)[0] + " …"
        pages.append({"title": title, "text": text})
    return pages


def facts_from(ev: Evidence) -> list[str]:
    max_facts, max_chars = (STORY_FACTS, STORY_FACTS_CHARS) if ev.story else (MAX_FACTS, FACTS_CHARS)
    out, used = [], 0
    for f in ev.facts:
        if f.source == LIVE_SOURCE:
            continue
        if len(out) >= max_facts:
            break
        if used + len(f.text) > max_chars:
            continue                      # one long fact must not shut out the shorter ones after it
        out.append(f.text)
        used += len(f.text)
    return out


def scene_with_target(scene: dict | None, target: dict | None) -> dict | None:
    """The crosshair target travels as the scene's looking_at line (how the model was trained to see it)."""
    if not target or not target.get("name"):
        return scene
    sc = dict(scene or {})
    sc.setdefault("looking_at", {"name": target["name"], "kind": target.get("kind") or ""})
    return sc


def build_messages(question: str, ev: Evidence, spoiler_level: int, history: list[tuple[str, str]],
                   scene: dict | None = None, target: dict | None = None,
                   memory: list[str] | None = None, entity_names: list[str] | None = None) -> list[dict]:
    """`memory`: notes about earlier talk that fell out of the history window (see companion.memory).
    `entity_names`: the people/places the question is about (router), to keep out namesakes' pages."""
    spoiler = SPOILER_LEVELS[max(0, min(spoiler_level, len(SPOILER_LEVELS) - 1))]
    pages, facts = pages_from(ev, entity_names), facts_from(ev)
    sc = scene_with_target(scene, target)
    hist = [(q, for_history(a)[:HISTORY_ANSWER_MAX]) for q, a in history[-HISTORY_TURNS:]]

    def assemble() -> list[dict]:
        msgs = [{"role": "system", "content": system_prompt(spoiler, pages=pages, save_facts=facts, scene=sc,
                                                            memory=memory)}]
        for q, a in hist:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": question})
        return msgs

    # stay inside the context window: drop pages first, then the oldest exchanges (memory keeps their gist)
    msgs = assemble()
    while sum(_tokens(m["content"]) + 4 for m in msgs) > CTX_TOKENS - REPLY_TOKENS - 200:
        if pages:
            pages.pop()
        elif hist:
            hist.pop(0)
        else:
            break
        msgs = assemble()
    return msgs
