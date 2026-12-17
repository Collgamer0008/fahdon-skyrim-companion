"""What kind of question is this? Asked of Jev, TypeSafe's hosted decision model, before the local router.

Jev picks from the same LABELS as judge.py and is much better at messy phone-style wording (92% against 68%, see
eval/router/compare_jev.py). It only sorts: Fahdon's answer still comes from the local model. Each call sends the
player's message and the one before it to api.typesafe.ai, and nothing else. It also decides which notes about earlier
talks are worth keeping (memory.py), which sends each new note and the player's line behind it. Without a key, offline or when Jev is slow,
the local router decides alone.

Key: TYPESAFE_API_KEY in the environment or LLM-Companion/.env. FAHDON_JEV=off switches it off (the tests do)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import httpx

from .judge import LABELS

ROOT = Path(__file__).resolve().parents[3]
URL, MODEL = "https://api.typesafe.ai/v1/systemone", "jev-1.14.0"
SECOND = 0.25           # labels after the first count when they are at least this likely
BACKED = 0.5            # a note at least this likely to be backed by the player's lines counts as true
KEEP = 0.7              # a note at least this likely to matter later is kept (real junk reached 0.69)
SURE = 0.8              # a label this likely needs no second opinion from the router's rules
REST_S = 60.0           # after a failure, don't make every question wait for it again
REST_REFUSED_S = 900.0  # bad key, no credit, or too many requests

INSTRUCTIONS = ("A Skyrim player is texting Fahdon, their in-character companion, often with typos. What is `message` "
                "asking for? `previous_message` is what the player said just before; use it only if `message` is a "
                "short follow-up.")


def api_key() -> str | None:
    key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "TYPESAFE_API_KEY":
                key = value.strip().strip("\"'")
    return key or None


def request_body(message: str, previous: str) -> dict:
    return {"model": MODEL, "state": {"message": message, "previous_message": previous or "(none)"},
            "questions": {"kind": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": LABELS}}}


REMEMBER = ("Fahdon, an in-character companion in the game Skyrim, re-reads his notes about the player in every later talk. "
            "Does `note` record something lasting that will matter in a later talk? Yes for: a name the player gave; a "
            "choice, plan or goal; a like, dislike or play style; a lasting fact about the player or their character; "
            "where they are stuck; how they want to be treated; a promise Fahdon can keep by saying something later. No "
            "for: an insult, tease, joke, boast or absurd statement; a greeting, mood or passing moment; a one-off "
            "question or off-topic curiosity; being back after a break from the game; the player's real-life sexuality, "
            "health, religion or politics; something Fahdon doesn't know; a vague promise such as staying near.")


TRUE_NOTE = ("`note` sums up what the player wrote in `player_said` (casual chat, with typos and slang). Does `player_said` "
             "support everything `note` says? Yes for a fair paraphrase. No if the note reverses the meaning, tells a "
             "plan, wish or question as something done, changes who or what it is about, or adds a detail the player "
             "didn't write. The player often insults Fahdon: a bare word or insult such as 'Gay' or 'Idiot' is aimed at "
             "him and says nothing about the player, so a note that turns it into a fact about the player is a No.")


def note_body(note: str, said: str, check: bool = True) -> dict:
    """check: also ask whether the player's own lines back the note."""
    questions = {"remember": {"type": "noul", "instructions": REMEMBER}}
    if check:
        questions["backed"] = {"type": "noul", "instructions": TRUE_NOTE}
    return {"model": MODEL, "state": {"note": note, "player_said": said}, "questions": questions}


def read_note(reply: dict) -> tuple[float, float]:
    """(will matter later, backed by the player's lines; 1.0 when that wasn't asked)"""
    answers = reply["answers"]
    return float(answers["remember"]["noul"]), float(answers["backed"]["noul"]) if "backed" in answers else 1.0


def read_reply(reply: dict) -> dict[str, float]:
    """The chosen label first, then any other likely one, with their probabilities."""
    answer = reply["answers"]["kind"]
    first, p = answer["choice"], answer["probabilities"]
    if first not in LABELS:
        raise ValueError(f"unknown label {first!r}")
    rest = sorted((n for n in p if n != first and n in LABELS and p[n] >= SECOND), key=p.get, reverse=True)
    return {n: float(p.get(n, 0.0)) for n in [first, *rest]}


class Jev:
    def __init__(self, key: str, client: httpx.Client | None = None):
        self._headers = {"Authorization": f"Bearer {key}", "User-Agent": "skyrim-companion"}
        self.client = client or httpx.Client(timeout=httpx.Timeout(2.0, connect=1.5))
        self._rest_until = 0.0

    def __call__(self, message: str, previous: str = "") -> dict[str, float] | None:
        """{label: probability}, best first; None when the local router should decide."""
        return self._ask(request_body(message, previous), read_reply)

    def worth_remembering(self, note: str, said: str, check: bool = True) -> bool | None:
        """Should Fahdon keep this note about an earlier talk: will it matter later and (check) did the player really say
        it? None when the rules in memory.py should decide."""
        p = self._ask(note_body(note, said, check), read_note)
        return None if p is None else p[0] >= KEEP and p[1] >= BACKED

    def _ask(self, body: dict, read):
        if time.monotonic() < self._rest_until:
            return None
        try:
            r = self.client.post(URL, json=body, headers=self._headers)
            if r.status_code != 200:
                self._rest(REST_REFUSED_S if r.status_code in (401, 402, 403, 429) else REST_S, f"HTTP {r.status_code}")
                return None
            return read(r.json())
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as e:
            self._rest(REST_S, e.__class__.__name__)
            return None

    def _rest(self, seconds: float, why: str) -> None:
        self._rest_until = time.monotonic() + seconds
        print(f"Jev didn't answer ({why}); deciding locally for {seconds:.0f} s")


def make_jev() -> Jev | None:
    if os.environ.get("FAHDON_JEV", "").strip().lower() in ("off", "0", "no"):
        return None
    key = api_key()
    return Jev(key) if key else None
