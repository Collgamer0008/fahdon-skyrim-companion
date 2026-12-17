"""Compare the ways the app can sort a question: the local router, Jev alone, and the app's router with Jev in front.

Cases are YAML lines: {q, expect: LABEL, prev: "the message before", also: [other acceptable labels]}.
A case passes when the expected (or an `also`) label is among the labels given and no label that would spoil the answer
is: STORY when it wasn't asked for, or any question about the player's own game when they were only chatting.

`--jev` sends every question in the file to api.typesafe.ai (key: see companion/nlu/jev.py); replies are cached, so a
re-run costs nothing.

Usage:
    python eval/router/compare_jev.py CASES.yaml [--jev] [--no-judge] [--show-misses]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_router_eval import ROOT, load_router  # noqa: E402

import yaml  # noqa: E402

from companion.llm.local import LocalEngine  # noqa: E402
from companion.nlu.jev import MODEL, URL, Jev, api_key, read_reply, request_body  # noqa: E402
from companion.nlu.judge import make_judge  # noqa: E402

CACHE = ROOT / "eval" / "answers" / "results" / "jev_cache.json"       # git-ignored: may hold real questions
OWN_GAME = {"STORY", "PROGRESS_OVERVIEW", "HISTORY", "NEXT_STEP", "QUEST_DETAIL", "STATS", "SURROUNDINGS"}


class CachedJev(Jev):
    """The app's Jev client, remembering replies on disk and timing new ones."""
    def __init__(self):
        key = api_key()
        if not key:
            sys.exit("TYPESAFE_API_KEY is not in .env")
        super().__init__(key)
        self.tokens, self.ms = 0, []
        self.cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}

    def __call__(self, message: str, previous: str = "") -> dict[str, float] | None:
        body = request_body(message, previous)
        k = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if k not in self.cache:
            t = time.perf_counter()
            r = self.client.post(URL, json=body, headers=self._headers, timeout=30)
            r.raise_for_status()
            self.cache[k] = {"reply": r.json(), "ms": (time.perf_counter() - t) * 1000}
            self.tokens += self.cache[k]["reply"].get("usage", {}).get("input_tokens", 0)
            CACHE.write_text(json.dumps(self.cache), encoding="utf-8")
        self.ms.append(self.cache[k]["ms"])
        return read_reply(self.cache[k]["reply"])


class Local:
    """The app's router; with `judge`, it also gets the local model's second opinion, as in the app."""
    def __init__(self, judge: bool):
        self.router, self.speller = load_router()
        engine = LocalEngine()
        if judge and not engine.available():
            sys.exit("llama-server isn't running: start it, or use --no-judge")
        self.router.judge = make_judge(engine) if judge else None
        self.ms = []

    def labels(self, case: dict) -> list[str]:
        self.router.forget()
        if case.get("prev"):
            self.router.understand(self.speller.correct(case["prev"]), typed=case["prev"])
        t = time.perf_counter()
        u = self.router.understand(self.speller.correct(case["q"]), typed=case["q"])
        self.ms.append((time.perf_counter() - t) * 1000)
        return (["STORY"] if u.story else []) + list(u.intents)


def passes(case: dict, got: list[str]) -> bool:
    fine = {case["expect"], *case.get("also", [])}
    spoils = OWN_GAME if case["expect"] == "CHITCHAT" else {"STORY"}
    return bool(fine & set(got)) and not (spoils - fine) & set(got)


def report(name: str, cases: list[dict], got: list[list[str]], ms: list[float], show: bool) -> None:
    ok = [passes(c, g) for c, g in zip(cases, got)]
    by = defaultdict(list)
    for c, o in zip(cases, ok):
        by[c["expect"]].append(o)
    story = [c["expect"] == "STORY" for c in cases]
    said = ["STORY" in g for g in got]
    ms = sorted(ms)
    print(f"\n== {name}: {sum(ok)}/{len(ok)} = {sum(ok) / len(ok):.0%}   median {ms[len(ms) // 2]:.0f} ms, "
          f"slowest 5% {ms[int(len(ms) * .95)]:.0f} ms")
    print(f"   story: found {sum(a and b for a, b in zip(story, said))}/{sum(story)}, "
          f"false alarms {sum(b and not a for a, b in zip(story, said))}/{len(story) - sum(story)}")
    print("   " + ", ".join(f"{k} {sum(v)}/{len(v)}" for k, v in sorted(by.items())))
    if show:
        for c, g, o in zip(cases, got, ok):
            if not o:
                print(f"   MISS {c['q']!r}" + (f" (after {c['prev']!r})" if c.get("prev") else "") +
                      f"  want {c['expect']}  got {g}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", type=Path)
    ap.add_argument("--jev", action="store_true", help="also ask Jev (sends the questions to api.typesafe.ai)")
    ap.add_argument("--no-judge", action="store_true", help="the router alone, as when the model is busy")
    ap.add_argument("--show-misses", action="store_true")
    args = ap.parse_args()
    cases = yaml.safe_load(args.cases.read_text(encoding="utf-8"))
    local = Local(not args.no_judge)
    report("local router", cases, [local.labels(c) for c in cases], local.ms, args.show_misses)
    if args.jev:
        jev = CachedJev()
        report(f"Jev alone ({MODEL})", cases, [list(jev(c["q"], c.get("prev") or "")) for c in cases], jev.ms,
               args.show_misses)
        local.router.jev, times = jev, jev.ms
        report("the app: Jev, then entities and follow-ups", cases, [local.labels(c) for c in cases], times, args.show_misses)
        print(f"   {jev.tokens} new input tokens = ${jev.tokens * 0.042e-6:.5f} at $0.042 per million")


if __name__ == "__main__":
    main()
