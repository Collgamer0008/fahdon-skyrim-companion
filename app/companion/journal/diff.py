"""Save lineage (which save follows which) and events from the difference between two snapshots."""
from __future__ import annotations

from dataclasses import dataclass

from .snapshot import Snapshot

# Stats worth an event when they change, with a sentence template ({n} = increase, {total} = new value).
NOTABLE_STATS = {
    "Dragon Souls Collected": "Absorbed {n} dragon soul{s} ({total} in all)",
    "Words Of Power Learned": "Learned {n} new Word{s} of Power",
    "Shouts Learned": "Learned {n} new shout{s}",
    "Locations Discovered": "Discovered {n} new place{s}",
    "Dungeons Cleared": "Cleared {n} dungeon{s}",
    "Skill Books Read": "Read {n} skill book{s}",
    "Standing Stones Found": "Found {n} standing stone{s}",
    "Horses Owned": "Gained {n} horse{s}",
    "Houses Owned": "Bought {n} house{s}",
    "Times Jailed": "Was jailed {n} time{s}",
    "Murders": "Committed {n} murder{s}",
    "Days as a Vampire": "Spent {n} day{s} as a vampire",
    "Vampirism Cures": "Was cured of vampirism",
    "Werewolf Transformations": "Transformed into a werewolf {n} time{s}",
    "Daedric Artifacts Found": "Found {n} Daedric artifact{s}",
}


@dataclass
class Event:
    kind: str          # QUEST_STARTED | QUEST_ADVANCED | QUEST_COMPLETED | QUEST_ENDED | LEVEL_UP | STAT | BASELINE
    text: str
    quest: str | None = None
    quest_name: str | None = None


def _monotonic(stat: str) -> bool:
    """Lifetime counters only grow. Current per-hold bounties drop when paid; horses can die."""
    if stat.endswith(" Bounty") and stat not in ("Total Lifetime Bounty", "Largest Bounty"):
        return False
    return stat not in ("Horses Owned",)


def is_successor(parent: Snapshot, child: Snapshot) -> bool:
    """A save can follow another only if nothing went backwards: play time, lifetime counters, story quests.
    Repeatable Misc jobs (deliveries, dungeon delving) reset after completion, so they don't count."""
    if parent.character_id != child.character_id or parent.play_seconds > child.play_seconds:
        return False
    for k, v in parent.stats.items():
        if _monotonic(k) and child.stats.get(k, v) < v:
            return False
    for key, pq in parent.quests.items():
        if pq.type == "Misc":
            continue
        cq = child.quests.get(key)
        if pq.status == "completed" and (cq is None or cq.status != "completed"):
            return False
    return True


def find_parents(snaps: list[Snapshot]) -> dict[str, str | None]:
    """Map save file -> parent save file (latest compatible earlier save of the same character)."""
    parents: dict[str, str | None] = {}
    ordered = sorted(snaps, key=lambda s: (s.character_id, s.play_seconds, s.saved_at))
    for i, s in enumerate(ordered):
        parent = None
        for cand in reversed(ordered[:i]):
            if cand.character_id == s.character_id and is_successor(cand, s):
                parent = cand.file
                break
        parents[s.file] = parent
    return parents


def baseline_events(s: Snapshot) -> list[Event]:
    done = [q for q in s.quests.values() if q.status == "completed" and q.type != "Misc"]
    ev = [Event("BASELINE", f"By this save, {s.player_name} had reached level {s.level} and completed "
                            f"{len(done)} quests.")]
    for q in sorted(done, key=lambda q: q.name):
        ev.append(Event("QUEST_COMPLETED", f"Had completed \"{q.name}\" ({q.type})", None, q.name))
    return ev


def diff(parent: Snapshot, child: Snapshot) -> list[Event]:
    events: list[Event] = []
    if child.level > parent.level:
        events.append(Event("LEVEL_UP", f"Reached level {child.level}"
                                        + (f" (from {parent.level})" if child.level - parent.level > 1 else "")))
    for key, cq in child.quests.items():
        pq = parent.quests.get(key)
        named = cq.type != "Misc"
        label = f"\"{cq.name}\"" if named else "a task"
        new_logs = [cq.log[i] for i in sorted(cq.log) if pq is None or i not in pq.log]
        if pq is None:
            if named:
                events.append(Event("QUEST_STARTED", f"Started {label} ({cq.type})", key, cq.name))
            elif cq.objectives:
                events.append(Event("QUEST_STARTED", f"New task: {'; '.join(cq.objectives)}", key, cq.name))
        for text in new_logs:
            if named:
                events.append(Event("QUEST_ADVANCED", f"{cq.name}: {text}", key, cq.name))
        was_done = pq is not None and pq.status == "completed"
        if cq.status == "completed" and not was_done:
            events.append(Event("QUEST_COMPLETED", f"Completed {label}" if named else
                                f"Finished a task ({cq.name})", key, cq.name))
        elif named and pq is not None and pq.status == "in progress" and cq.status == "no longer active":
            events.append(Event("QUEST_ENDED", f"\"{cq.name}\" came to an end", key, cq.name))
    for stat, template in NOTABLE_STATS.items():
        delta = child.stats.get(stat, 0) - parent.stats.get(stat, 0)
        if delta > 0:
            events.append(Event("STAT", template.format(n=delta, s="" if delta == 1 else "s",
                                                        total=child.stats.get(stat))))
    return events
