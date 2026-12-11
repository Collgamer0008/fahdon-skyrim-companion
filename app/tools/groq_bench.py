"""Phase 0 spike S7: grounded answers from Groq models, with latency measurements.

Usage:
    python tools/groq_bench.py ["question"]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx
import keyring

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.facts.progress import build_report  # noqa: E402
from companion.formats.ess import read_save  # noqa: E402
from companion.formats.gamedata import GameData  # noqa: E402

GAME_DATA = Path(r"D:\Games\TES - Skyrim - Anniversary Edition\Data")
SAVES = Path.home() / "Documents" / "My Games" / "Skyrim Special Edition" / "Saves"
URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]

SYSTEM = """You help a Skyrim player remember their own playthrough.
Rules:
1. Use ONLY the facts in <facts>. If they don't answer the question, say so. Never invent quests, people, places or events.
2. Cite facts inline with their tag, like [F2].
3. Do not reveal story events the player hasn't reached.
4. Answer in 3-5 sentences, addressing the player as "you"."""


def build_facts() -> str:
    path = max(SAVES.glob("*.ess"), key=lambda p: p.stat().st_mtime)
    save = read_save(path)
    rep = build_report(save, GameData(GAME_DATA))
    h = save.header
    lines = [f"Character: {h.player_name}, {h.player_race.replace('Race', '')}, level {h.player_level}, "
             f"currently in {h.player_location}."]
    for sl in rep.storylines:
        if not sl.started:
            lines.append(f"{sl.title}: not started.")
            continue
        qp = sl.current
        objs = "; ".join(qp.objective_texts(qp.state.active_objectives()))
        lines.append(f"{sl.title}: step {sl.step} of {sl.total}, quest \"{qp.quest.name}\" {qp.status}. "
                     f"Current objective: {objs or 'none'}. Latest journal entry: \"{qp.latest_journal() or ''}\"")
    done = [qp.quest.name for qp in rep.completed_quests() if qp.quest.type_name == "Main Quest"]
    lines.append("Completed main quests: " + ", ".join(done) + ".")
    for k in ("Dragon Souls Collected", "Shouts Learned", "Days as a Vampire", "Quests Completed"):
        lines.append(f"{k}: {rep.stats.get(k)}.")
    return "\n".join(f"[F{i + 1}] {l}" for i, l in enumerate(lines))


def stream(client: httpx.Client, key: str, model: str, facts: str, question: str) -> None:
    body = {
        "model": model,
        "stream": True,
        "temperature": 0.3,
        "max_completion_tokens": 600,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"<facts>\n{facts}\n</facts>\n\nQuestion: {question}"},
        ],
    }
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"
    elif model.startswith("qwen/"):
        body["reasoning_effort"] = "none"
    t0 = time.perf_counter()
    first = None
    text = []
    usage = None
    with client.stream("POST", URL, json=body, headers={"Authorization": f"Bearer {key}"}) as r:
        if r.status_code != 200:
            print(f"\n### {model}: HTTP {r.status_code} {r.read().decode()[:300]}")
            return
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("x_groq", {}).get("usage"):
                usage = chunk["x_groq"]["usage"]
            for c in chunk.get("choices", []):
                d = c.get("delta", {}).get("content")
                if d:
                    if first is None:
                        first = time.perf_counter() - t0
                    text.append(d)
    total = time.perf_counter() - t0
    toks = usage.get("completion_tokens") if usage else None
    print(f"\n### {model}  first text: {first:.2f} s  total: {total:.2f} s  completion tokens: {toks}")
    print("".join(text).strip())


def main(argv: list[str]) -> None:
    question = argv[0] if argv else "I haven't played in 2 years. Where was I in the story, and what should I do next?"
    key = keyring.get_password("LLMCompanion", "groq_api_key")
    facts = build_facts()
    print("FACTS SENT:\n" + facts)
    print(f"\nQUESTION: {question}")
    with httpx.Client(timeout=60) as client:
        client.get("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {key}"})  # warm
        for m in MODELS:
            stream(client, key, m, facts, question)


if __name__ == "__main__":
    main(sys.argv[1:])
