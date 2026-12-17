"""A second opinion on what a message asks for, from the local model with Fahdon's fine-tune switched off.

The router compares sentences by meaning, which is fast but misses loose wording and follow-ups ("nah i mean all of it").
Plain Qwen3-4B reads those well and answers with one label in about 0.1 s. It calls too many things a story, so the
router checks its verdict (Router._story). It never writes anything the player sees."""
from __future__ import annotations

from typing import Callable

LABELS = {
    "STORY": "Wants the player's own story or journey told or summarised from the start up to now",
    "PROGRESS_OVERVIEW": "Where the player stands now: where they left off, how far along, which quests are open",
    "NEXT_STEP": "What the player should do next, what lies ahead, or a hint for the current objective",
    "GUIDE": "How to do or find one specific thing: a place, item, boss or puzzle",
    "HISTORY": "When something happened, or what the player did in a recent or specific session",
    "QUEST_DETAIL": "The state of one particular quest or questline",
    "NPC": "About a particular Skyrim character",
    "LORE": "The world's history, races, gods, books and background, not the player's own progress",
    "LOCATION": "A named place in relation to the player: been there, what they did there",
    "SURROUNDINGS": "Where the player is standing right now, who is near, the time or the weather",
    "STATS": "Counts and numbers from the player's save",
    "DISCOVERY": "Wants a random or interesting fact",
    "META_HELP": "What the companion app can do and how to use it",
    "CHITCHAT": "Greetings, insults, jokes, thanks, anything about Fahdon himself (his past, wife, name, feelings), and "
                "off-topic things from the real world",
}

SYSTEM = ("A Skyrim player is texting Fahdon, their in-character companion, often with typos and shorthand (u = you, "
          "ur = your). Say what kind of message it is. Use the previous message only if the new one is a short "
          "follow-up. Labels:\n" + "\n".join(f"- {k}: {v}" for k, v in LABELS.items()) +
          "\nNotes: \"you/your\" means Fahdon, so his own story or life is CHITCHAT. The story of a character, race or "
          "place is NPC or LORE, not STORY. \"Where was I\" is PROGRESS_OVERVIEW.\nAnswer with one label only.")

Judge = Callable[[str, str], "str | None"]


def make_judge(engine) -> Judge:
    """None whenever the model is down, busy or slow: the router then decides alone."""
    def judge(message: str, previous: str) -> str | None:
        if not engine.available():
            return None
        return engine.choose([{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": f"Previous message: {previous or '(none)'}\nMessage: {message}"}],
                             list(LABELS))
    return judge
