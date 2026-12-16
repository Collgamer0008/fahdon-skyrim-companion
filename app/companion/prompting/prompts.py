"""Prompt assembly: stable system prefix, numbered evidence, intent guidance, per-engine budgets.

All prompt wording lives in data/prompts/*.txt (see its README.txt); this module only assembles it.
"""
from __future__ import annotations

from ..facts.recipes import Evidence
from .templates import dovahzul_words, render, spoiler_rule

COMPANION_NAME = "Fahdon"

# Character budgets (~4 chars per token). Groq engine: ~6k input tokens total.
FACTS_BUDGET = 7000
LORE_BUDGET = 9000
LORE_PASSAGE_MAX = 1800
HISTORY_TURNS = 6          # Groq path (budget ~6k tokens); the local model keeps 12 (local_prompt.py)
HISTORY_ANSWER_MAX = 600

# Which guidance file answers which intent, in priority order. At most MAX_GUIDANCE are combined.
INTENT_GUIDANCE = [
    ("BOOK", "intents/book.txt"),
    ("DISCOVERY", "intents/discovery.txt"),
    ("PROGRESS_OVERVIEW", "intents/progress_overview.txt"),
    ("HISTORY", "intents/history.txt"),
    ("GUIDE", "intents/guide.txt"),
    ("NEXT_STEP", "intents/next_step.txt"),
    ("QUEST_DETAIL", "intents/quest_detail.txt"),
    ("NPC", "intents/npc.txt"),
    ("SURROUNDINGS", "intents/surroundings.txt"),
    ("LOCATION", "intents/location.txt"),
    ("LORE", "intents/lore.txt"),
    ("STATS", "intents/stats.txt"),
    ("CHITCHAT", "intents/chitchat.txt"),
]
MAX_GUIDANCE = 2
# NPC, LOCATION and DISCOVERY guidance already cover their lore half; don't add lore.txt on top.
COVERS_LORE = {"NPC", "LOCATION", "DISCOVERY", "BOOK"}


def system_prompt(spoiler_level: int, player_name: str = "the Dragonborn") -> str:
    return render("system.txt", player=player_name, spoiler_rule=spoiler_rule(spoiler_level),
                  dovahzul=dovahzul_words())


def guidance(intents: list[str]) -> str:
    chosen: list[str] = []
    picked: set[str] = set()
    for intent, path in INTENT_GUIDANCE:
        if intent not in intents:
            continue
        if intent == "LORE" and picked & COVERS_LORE:
            continue
        chosen.append(render(path))
        picked.add(intent)
        if len(chosen) == MAX_GUIDANCE:
            break
    return "\n".join(chosen) if chosen else render("intents/default.txt")


def format_evidence(ev: Evidence) -> tuple[str, dict[str, str]]:
    """Return the evidence block and a map tag -> human-readable source (for citation chips)."""
    sources: dict[str, str] = {}
    lines = ["<facts>"]
    used = 0
    for i, f in enumerate(ev.facts, 1):
        line = f"[F{i}] {f.text}"
        if used + len(line) > FACTS_BUDGET:
            break
        used += len(line)
        lines.append(line)
        sources[f"F{i}"] = f.source
    lines.append("</facts>")
    if ev.lore:
        lines.append("<lore>")
        used = 0
        for i, h in enumerate(ev.lore, 1):
            c = h.chunk
            body = c.text if len(c.text) <= LORE_PASSAGE_MAX else c.text[:LORE_PASSAGE_MAX] + " …"
            block = f"[L{i}] {c.header}\n{body}"
            if used + len(block) > LORE_BUDGET:
                break
            used += len(block)
            lines.append(block)
            label = c.header.strip("[]").rsplit(" | ", 1)[0]
            # UESP passages carry their article URL (CC BY-SA requires a link back to the source)
            sources[f"L{i}"] = f"{label} · {c.formkey[0]}" if c.kind == "uesp" else label
        lines.append("</lore>")
    return "\n".join(lines), sources


STYLES = ("chat", "quick", "voice")       # where the answer is shown; "app" (the default) adds nothing


def build_messages(question: str, ev: Evidence, spoiler_level: int, history: list[tuple[str, str]],
                   intents: list[str] | None = None, target_note: str | None = None,
                   player_name: str = "the Dragonborn", style: str = "app") -> tuple[list[dict], dict]:
    evidence, sources = format_evidence(ev)
    notes = render("notes/spoiler_hidden.txt", count=str(ev.hidden_by_spoilers)) + "\n" \
        if ev.hidden_by_spoilers else ""
    target = render("notes/target.txt", target=target_note) + "\n" if target_note else ""
    msgs = [{"role": "system", "content": system_prompt(spoiler_level, player_name)}]
    for q, a in history[-HISTORY_TURNS:]:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": a[:HISTORY_ANSWER_MAX]})
    msgs.append({"role": "user", "content": render(
        "user_turn.txt", evidence=evidence, notes=notes, target=target, question=question,
        instructions=guidance(intents or []), style=render(f"styles/{style}.txt") if style in STYLES else "")})
    return msgs, sources
