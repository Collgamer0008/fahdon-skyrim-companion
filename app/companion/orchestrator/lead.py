""""Where was I?" and "what's next?": the answer itself is written from the save, then Fahdon adds a short remark.

Left to itself the 4B model got these wrong most of the time: it gave only the place, invented "Malborn's manor", or
refused to speak of the future when the next objective is already in the player's own journal. The model continues
from the lead (an assistant prefill), and its remark may not name or count anything: every fact is in the lead.
"""
from __future__ import annotations

import re
from typing import Iterator

TRIES, REMARK_TOKENS = 3, 60

_WHERE = re.compile(r"\bwhere (was|were|am|are) (i|we)\b|\b(i|we) (left|leave) off\b|\b(not|n'?t|never) played\b|"
                    r"\bwhat (was|were) (i|we) (doing|up to|in the middle of)\b|\bin the middle of\b|\bcatch me up\b|"
                    r"\bhow far\b.*\b(i|we)\b|\bwhere (i|we) (stand|am|are|was|were)\b")
_MAIN = re.compile(r"\bmain(e)? (story|quest|plot)")
_HINT = re.compile(r"\b(hint|clue|stuck|help)\b")
_OPTIONAL = re.compile(r"^\(optional\)\s*|\s*\(\d+/\d+\)", re.I)

_CLAIM = re.compile(r"\b(he|she|they|him|her|them|his|their|it's said|dragons?|thalmor|manor|embassy|step|save)\b|\d|"
                    r"\b(don't|do not|can't|cannot|won't|will not) (know|see|say|tell|speak|remember)\b", re.I)
_NAME = re.compile(r"(?<=[a-z,;'] )(?!I\b)[A-Z][a-z'\-]+")


def _goal(qp) -> str:
    """The quest's first required objective, to follow "you have to"."""
    texts = [t for t in qp.objective_texts(qp.state.active_objectives()) if t]
    texts = [t for t in texts if not t.lower().startswith("(optional)")] or texts
    text = _OPTIONAL.sub("", texts[0]).strip(" .") if texts else ""
    return text[:1].lower() + text[1:]


def nearby_quest(report, sessions, skip: set):
    """The open quest the player was busy with: moved on in the last session, or set where they last saved."""
    open_quests = [qp for qp in report.active_quests() if qp.quest.formkey not in skip]
    if not sessions:
        return None
    last = sessions[-1]
    moved = [e.quest for e in last.events if e.kind in ("QUEST_STARTED", "QUEST_ADVANCED")]
    for edid in reversed(moved):
        for qp in open_quests:
            if qp.quest.editor_id == edid:
                return qp
    for entry in reversed(last.entries):
        place = (entry.save.location or "").lower()
        for qp in open_quests:
            if len(place) > 4 and any(place in t.lower() for t in qp.objective_texts(qp.state.active_objectives())):
                return qp
    return None


def write_lead(question: str, u, report, sessions, scene: dict | None, quick_step=lambda qp: None,
               turn: int = 0) -> str | None:
    """Whole sentences that answer the question, or None when it isn't a plain "where was I" / "what's next"."""
    low = question.lower().replace("’", "'")
    first = u.intents[0] if u.intents else ""
    where = first == "PROGRESS_OVERVIEW" and bool(_WHERE.search(low))
    if u.story or not (where or first == "NEXT_STEP") or {"GUIDE", "SURROUNDINGS"} & set(u.intents):
        return None
    if (scene or {}).get("goal"):
        return None                          # in game he sees the goal, its distance and direction: let him use them
    if [t for t in u.questline_types if t != 1] or any(le.entity.kind != "quest" for le in u.entities
                                                       if not u.resolved_from_context):
        return None                          # about one guild, person or place
    asked = [report.quests.get(le.entity.formkey) for le in u.entities if le.entity.kind == "quest"
             and not u.resolved_from_context]
    if asked:
        asked = [qp for qp in asked if qp is not None and qp.status == "in progress" and _goal(qp)]
        return f"For {asked[0].name}, you have to {_goal(asked[0])}." if asked else None

    main = next((sl for sl in report.storylines if sl.key == "main_quest"), None)
    going = main is not None and main.started and not main.finished and main.current is not None
    goal = _goal(main.current) if going else ""
    only_main = bool(_MAIN.search(low)) or 1 in u.questline_types
    skip = {main.current.quest.formkey} if going else set()
    near = None if only_main else nearby_quest(report, sessions, skip)
    if near is None and not only_main:       # otherwise the other big tale that is under way
        near = next((sl.current for sl in report.storylines if sl is not main and sl.started and not sl.finished
                     and sl.current is not None and _goal(sl.current)), None)
    near_goal = _goal(near) if near is not None else ""
    if not (goal or near_goal):
        return None
    if where:
        out = []
        place = report.save.header.player_location
        if not only_main and not scene and place:
            out.append((f"You were last in {place}.", f"Last I saw you, you were in {place}.")[turn % 2])
        if near_goal:
            out.append(f"You still had to {near_goal}.")
        if goal:
            out.append((f"In the main story, you're on {main.current.name}, step {main.step} of {main.total}. "
                        f"Next, you have to {goal}.",
                        f"The main story stands at {main.current.name}, step {main.step} of {main.total}, and your next "
                        f"step there is to {goal}.")[turn % 2])
        return " ".join(out)
    out = []
    hint = quick_step(main.current) if goal and _HINT.search(low) else None
    if hint:
        out.append(f"A hint, then: {hint[:1].lower()}{hint[1:].rstrip('. ')}.")
    elif goal:
        out.append((f"Your next step in the main story is to {goal}.",
                    f"Ahead of you in the main story: you have to {goal}.")[turn % 2])
    if near_goal and not hint:
        out.append(f"Closer to where you stopped, you still have to {near_goal}." if goal
                   else f"Your next step is to {near_goal}.")
    return " ".join(out)


def remark_from(text: str, known_names: set[str]) -> str:
    """The first whole sentence that only adds colour: no names, numbers or claims of its own."""
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        s = s.lstrip(". ").strip()
        if not re.search(r"[.!?][\"')]*$", s) or len(s.split()) < 3 or len(s) > 160:
            continue
        head = re.match(r"[A-Z][a-z'\-]+", s)
        if _CLAIM.search(s) or _NAME.search(s) or (head and head[0].removesuffix("'s") in known_names):
            continue
        return s[0].upper() + s[1:]
    return ""


def answer(engine, messages: list[dict], lead: str, stats, unwanted=lambda sentence: False) -> Iterator[str]:
    """The lead at once, then a remark if the model finds a harmless one. `unwanted`: his worn-out phrases."""
    yield lead
    names = set(re.findall(r"\b[A-Z][a-z\-]+", messages[0]["content"].split("WHAT YOU KNOW OF YOUR FRIEND'S JOURNEY")[-1])
                ) - {"You", "The", "That", "Then", "What", "There", "This", "Want", "Are", "Shall", "Not", "And", "But"}
    for attempt in range(TRIES):
        text = "".join(engine.stream(messages + [{"role": "assistant", "content": lead}], temperature=0.7 + 0.1 * attempt,
                                     max_tokens=REMARK_TOKENS, stats=stats))
        remark = remark_from(text, names)
        if remark and not unwanted(remark):
            yield " " + remark
            return
