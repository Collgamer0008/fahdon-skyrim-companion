"""Deterministic, compact text for journal sessions and entity history (no LLM needed)."""
from __future__ import annotations

from .diff import Event
from .journal import Session


def _names(events: list[Event], kind: str) -> list[str]:
    out: list[str] = []
    for e in events:
        if e.kind == kind and e.quest_name and e.quest_name not in out and not e.text.startswith(("New task",
                                                                                                   "Finished a task")):
            out.append(e.quest_name)
    return out


def condense_session(s: Session, baseline: bool = False) -> str:
    events = s.events
    saves = s.entries
    lv0, lv1 = saves[0].save.level, saves[-1].save.level
    h0, h1 = saves[0].save.play_seconds // 3600, saves[-1].save.play_seconds // 3600
    head = f"Session ending {s.label} (level {lv0}" + (f"→{lv1}" if lv1 != lv0 else "") + \
           f", {h0}" + (f"→{h1}" if h1 != h0 else "") + f" hours played, last save in {saves[-1].save.location})"
    gap = saves[0].gap_hours
    if gap >= 3:
        head += (f". About {round(gap)} hours of play happened before this session's first save with no saves in "
                 "between, so everything from that stretch is grouped here")
    if baseline:
        done = _names(events, "QUEST_COMPLETED")
        return head + ": the earliest save on record" + (f"; quests already completed: {', '.join(done)}" if done
                                                         else "") + "."
    parts = []
    completed = _names(events, "QUEST_COMPLETED")
    started = [n for n in _names(events, "QUEST_STARTED") if n not in completed]
    advanced = [n for n in _names(events, "QUEST_ADVANCED") if n not in completed and n not in started]
    if completed:
        parts.append("completed " + ", ".join(f"\"{n}\"" for n in completed))
    if started:
        parts.append("started " + ", ".join(f"\"{n}\"" for n in started))
    if advanced:
        parts.append("made progress in " + ", ".join(f"\"{n}\"" for n in advanced))
    tasks = sum(1 for e in events if e.text.startswith("Finished a task"))
    if tasks:
        parts.append(f"finished {tasks} small task{'s' if tasks > 1 else ''}")
    parts += [e.text[0].lower() + e.text[1:] for e in events if e.kind in ("STAT", "LEVEL_UP")
              and not e.text.startswith("Reached level")]
    return head + (": " + "; ".join(parts) if parts else ": no notable progress recorded") + "."


def events_about(sessions: list[Session], name: str, limit: int = 12) -> list[str]:
    """Dated journal lines that mention a quest/person/place name (newest last)."""
    out: list[str] = []
    low = name.lower()
    for s in sessions:
        for e in s.events:
            if e.kind == "BASELINE":
                continue
            if low in e.text.lower() or (e.quest_name and low in e.quest_name.lower()):
                out.append(f"[{s.label}] {e.text}")
    return out[-limit:]
