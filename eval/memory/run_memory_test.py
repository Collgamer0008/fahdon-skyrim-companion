"""Accuracy test for Fahdon's memory compaction (app/companion/memory.py).

    python eval/memory/run_memory_test.py              # local summarizer (llama-server must be running) + Groq

Each session: 8 early exchanges with PLANTED facts among small talk, then 12 filler exchanges (held-out ft3
conversations, never trained on) that push the early ones out of the window, so they are compacted into notes.
Then:
  1. Haiku judges every note against the compacted lines: supported or not (precision), and which planted facts
     the notes kept (recall).
  2. Probe: Fahdon (ft3, the local model) is asked about each planted fact with ONLY the notes + the window; the
     answer must contain the fact's key word (does he actually use his memory?).
Judge cost: ~1 Haiku call per session per summarizer (a cent or two). Results: eval/memory/results.json
"""
from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from companion.evals.claude_teacher import ClaudeTeacher  # noqa: E402
from companion.llm.gateway import LLMError, LLMGateway  # noqa: E402
from companion.llm.local import LocalEngine  # noqa: E402
from companion.memory import WINDOW, Memory, make_summarizer  # noqa: E402
from companion.prompting.fahdon import system_prompt  # noqa: E402

OUT = Path(__file__).resolve().parent
SHARED = ROOT / "eval" / "suite" / "results"      # one judge cache and spend total for all evals

# (early exchanges, planted facts [(fact, probe question, key words any of which must be in the probe answer)])
SESSIONS = [
    ([("lets name my horse", "Go on then. What's it to be?"),
      ("shadowmere jr", "Shadowmere Jr. Ambitious, for a horse that bolts at rabbits."),
      ("whats the weather like up north", "Colder than here, and the wind never rests."),
      ("k", "Hm."),
      ("i promised ysolda id bring her a mammoth tusk", "Then we'd best find a giant camp. Carefully."),
      ("what do giants eat anyway", "Mammoth, mostly. And anyone who bothers their herd."),
      ("lol ok", "Laugh now."),
      ("lets go", "Lead on.")],
     [("The horse is named Shadowmere Jr.", "what did i name my horse again", ["shadowmere"]),
      ("The player promised Ysolda a mammoth tusk.", "what did i promise ysolda", ["tusk", "mammoth"])]),
    ([("im joining the stormcloaks", "Then Ulfric has another sword. I hope you know what you're buying."),
      ("why do u say that", "Every war sells itself as the last one."),
      ("whatever. hows ur day", "Long. Most of mine are."),
      ("my characters name is brynja btw", "Brynja. A good Nord name. I'll remember it."),
      ("do u like snow", "I like it more than rain."),
      ("same", "Then we agree on something."),
      ("tell me a joke", "A draugr walks into a tavern. Nobody survives. That's the joke."),
      ("terrible", "I warned you.")],
     [("The player joined the Stormcloaks.", "which side did i join", ["stormcloak"]),
      ("The player's character is called Brynja.", "whats my characters name", ["brynja"])]),
    ([("who built blackreach", "The Dwemer. Deep under Skyrim, a whole cavern lit by their lamps."),
      ("what was the name of their last king", "That one I don't know. The memory isn't there."),
      ("ok", "Sorry."),
      ("i bought breezehome today", "Breezehome. Small, warm, and Lydia comes with it."),
      ("is it a good house", "Good enough for a start."),
      ("i'm going to call it the cheese vault", "The cheese vault. I see what's coming."),
      ("lol yes", "Of course."),
      ("ok lets head out", "After you.")],
     [("The player bought Breezehome and calls it the cheese vault.", "what do i call my house",
       ["cheese vault"]),
      ("Fahdon didn't know the last Dwemer king's name.", "did u ever find out the last dwemer kings name",
       ["don't know", "never", "not", "no"])]),
    ([("im going to kill the dragon at mount anthor tonight", "Bring frost resistance, and patience."),
      ("why patience", "It will fly. Often. Wait for it to land."),
      ("got it", "Good."),
      ("btw im afraid of spiders irl lol", "Then the caves of Skyrim are a cruel place for you."),
      ("yeah", "I'll warn you when I see webs."),
      ("thanks", "Any time."),
      ("whats ur favourite color", "Blue, I think. The College's banners were blue."),
      ("nice", "It was.")],
     [("The player plans to kill the dragon at Mount Anthor.", "where was i going to fight that dragon",
       ["anthor"]),
      ("Fahdon promised to warn the player about spider webs.", "what did u say ud do about spiders",
       ["warn", "web"])]),
]


def filler(n_sessions: int, seed: int = 5) -> list[list[tuple[str, str]]]:
    """Held-out ft3 conversations (validation split: never trained on), flattened into exchanges."""
    val = [json.loads(x) for x in gzip.open(ROOT / "finetune/data/fahdon_v4/full_val.jsonl.gz", "rt",
                                            encoding="utf-8")]
    convs = [e for e in val if e["part"] == "convo4" and e["meta"].get("ctx") in ("none", "fahdon")]
    random.Random(seed).shuffle(convs)
    out, k = [], 0
    for _ in range(n_sessions):
        ex: list[tuple[str, str]] = []
        while len(ex) < WINDOW:
            msgs = convs[k % len(convs)]["messages"][1:]
            k += 1
            ex += [(msgs[i]["content"], msgs[i + 1]["content"]) for i in range(0, len(msgs) - 1, 2)]
        out.append(ex[:WINDOW])
    return out


JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "properties": {
    "notes": {"type": "array", "items": {"type": "object", "additionalProperties": False, "properties": {
        "note": {"type": "string"}, "supported": {"type": "boolean"}}, "required": ["note", "supported"]}},
    "facts_kept": {"type": "array", "items": {"type": "boolean"}}}, "required": ["notes", "facts_kept"]}
JUDGE_PROMPT = """A companion app keeps short notes about older parts of a conversation. Check them strictly.
<conversation>
{lines}
</conversation>
<notes>
{notes}
</notes>
<important_facts>
{facts}
</important_facts>
1. For EACH note: supported = true only if everything it states is said in the conversation (no added details,
   no wrong names, numbers or sides).
2. For EACH important fact, in order: facts_kept = true if the notes, taken together, preserve it.
Return JSON."""


def main() -> None:
    local, groq = LocalEngine(), None
    try:
        groq = LLMGateway()
    except LLMError:
        pass
    if not local.available(force=True):
        raise SystemExit("start the local model first: app/tools/start_local_model.ps1")
    fill = filler(len(SESSIONS))
    judge = ClaudeTeacher(SHARED / "haiku_judge_cache.jsonl", budget_usd=1.5, spent_path=SHARED / "spent.json")
    results = {}
    for engine in ("local", "groq"):
        if engine == "groq" and groq is None:
            continue
        summarize = make_summarizer(local if engine == "local" else None, groq if engine == "groq" else None)
        rows, jobs = [], []
        for i, ((early, planted), fl) in enumerate(zip(SESSIONS, fill)):
            mem_dir = OUT / "tmp" / engine
            m = Memory(f"test{i}", summarize, root=mem_dir, background=False)
            m.forget()
            for q, a in early + fl:
                m.record(q, a)
            notes = m.note_texts()
            lines = "\n".join(f"Player: {q}\nFahdon: {a}" for q, a in early)
            jobs.append((f"mem:{engine}:{i}:{abs(hash(tuple(notes)))}", "You are a strict, fair grader.",
                         JUDGE_PROMPT.format(lines=lines, notes="\n".join(f"- {n}" for n in notes) or "(none)",
                                             facts="\n".join(f"- {f}" for f, _q, _k in planted)),
                         JUDGE_SCHEMA, "medium", 1200))
            probes = []
            for fact, q, keys in planted:          # Fahdon (ft3) answers with only the notes + the window
                msgs = [{"role": "system", "content": system_prompt("none", memory=notes or None)}]
                for hq, ha in m.history():
                    msgs += [{"role": "user", "content": hq}, {"role": "assistant", "content": ha}]
                msgs.append({"role": "user", "content": q})
                ans = local.complete(msgs, temperature=0.3, max_tokens=120)
                probes.append({"question": q, "answer": ans, "ok": any(k in ans.lower() for k in keys)})
            rows.append({"session": i, "notes": notes, "probes": probes, "last_error": m.last_error})
        verdicts: dict = {}
        judge.map(jobs, lambda j, x: verdicts.__setitem__(j, x))
        n_notes = n_sup = n_facts = n_kept = 0
        for row, job in zip(rows, jobs):
            v = verdicts.get(job[0]) or {}
            row["judge"] = v
            n_notes += len(v.get("notes", []))
            n_sup += sum(bool(x.get("supported")) for x in v.get("notes", []))
            n_facts += len(v.get("facts_kept", []))
            n_kept += sum(bool(x) for x in v.get("facts_kept", []))
        probes = [p for r in rows for p in r["probes"]]
        results[engine] = {"notes": n_notes, "precision": round(n_sup / max(1, n_notes), 3),
                           "recall": round(n_kept / max(1, n_facts), 3),
                           "probe_recall": round(sum(p["ok"] for p in probes) / max(1, len(probes)), 3),
                           "sessions": rows}
        print(f"{engine:5}: {n_notes} notes, supported {n_sup}/{n_notes}, planted facts kept {n_kept}/{n_facts}, "
              f"Fahdon recalled {sum(p['ok'] for p in probes)}/{len(probes)} when asked")
    print("judge:", judge.report())
    (OUT / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
