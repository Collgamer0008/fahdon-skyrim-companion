"""Terminal chat with your Skyrim save (Phase 1, first usable version).

Usage:
    python tools/chat.py [save.ess]

Commands:  /recap [new]   /spoiler 0-3   /sources   /debug   /help   /quit
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.discovery import discover  # noqa: E402
from companion.facts.recipes import SPOILER_NAMES  # noqa: E402
from companion.llm.gateway import LLMError  # noqa: E402
from companion.orchestrator.session import HELP_TEXT, Session  # noqa: E402

GOLD = "\033[38;5;179m"
DIM = "\033[2m"
RESET = "\033[0m"


def show_sources(s: Session) -> None:
    t = s.last
    if not t or t.fast_path:
        print(f"{DIM}(answered directly from your save){RESET}")
        return
    for tag in t.cited:
        print(f"{DIM}  [{tag}] {t.sources.get(tag, '?')}{RESET}")


def show_debug(s: Session) -> None:
    t = s.last
    if not t:
        return
    u = t.understanding
    print(f"{DIM}intents={u.intents} entities={[(e.entity.name, e.entity.kind) for e in u.entities]} "
          f"questlines={u.questline_types} context={u.resolved_from_context}")
    print(f"timings={ {k: round(v, 1) for k, v in t.timings.items()} }")
    if t.stats:
        print(f"model={t.stats.model} first_token={t.stats.first_token_s and round(t.stats.first_token_s, 2)}s "
              f"total={round(t.stats.total_s, 2)}s tokens in/out={t.stats.prompt_tokens}/{t.stats.completion_tokens}")
    for i, f in enumerate(t.evidence.facts, 1):
        print(f"  F{i}: {f.text[:160]}")
    for i, h in enumerate(t.evidence.lore, 1):
        print(f"  L{i}: {h.chunk.header}")
    print(RESET, end="")


def main(argv: list[str]) -> None:
    if os.name == "nt":
        os.system("")                       # enable ANSI colours in Windows terminals
    env = discover()
    save = Path(argv[0]) if argv else None
    s = Session(env, save, progress=lambda m: print(f"{DIM}{m}{RESET}"))
    h = s.save.header
    print(f"\n{GOLD}Fahdon{RESET} — {h.player_name}, level {h.player_level}, "
          f"last seen in {h.player_location}  {DIM}(ready in {s.startup_seconds:.1f} s; "
          f"spoilers: {SPOILER_NAMES[s.spoiler_level]}; /help for commands){RESET}\n")
    while True:
        try:
            q = input(f"{GOLD}You:{RESET} ").lstrip("﻿").strip()     # piped input may start with a BOM
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            continue
        if q in ("/quit", "/exit"):
            return
        if q == "/help":
            print(HELP_TEXT + "\nCommands: /recap (\"Previously in Skyrim...\", /recap new to rewrite it), /spoiler 0-3 (none, hints, directions, full), /sources, /debug, /quit")
            continue
        if q.startswith("/spoiler"):
            try:
                s.set_spoiler_level(int(q.split()[1]))
                print(f"{DIM}Spoiler level: {SPOILER_NAMES[s.spoiler_level]}{RESET}")
            except (IndexError, ValueError, KeyError):
                print("Usage: /spoiler 0|1|2|3")
            continue
        if q == "/sources":
            show_sources(s)
            continue
        if q == "/debug":
            show_debug(s)
            continue
        if q in ("/recap", "/recap new"):
            print(f"{GOLD}Fahdon:{RESET} ", end="", flush=True)
            for piece in s.recap(refresh=q.endswith("new")):
                print(piece, end="", flush=True)
            print("\n")
            continue
        print(f"{GOLD}Fahdon:{RESET} ", end="", flush=True)
        t = time.perf_counter()
        try:
            for piece in s.ask(q):
                print(piece, end="", flush=True)
        except LLMError as e:
            print(f"\n{DIM}[{e.code}] {e}{RESET}")
        print(f"\n{DIM}({time.perf_counter() - t:.1f} s){RESET}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
