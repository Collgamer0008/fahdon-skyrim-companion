"""Label what the model really knows, for R-Tuning (second fine-tune, files tagged v3).

    python finetune/label_knowledge.py sample     # llama-server with the BASE model on :8080 (-np 4 helps)
    python finetune/label_knowledge.py grade      # alias rules first, Haiku judge (batched) for the rest

Why the base model: the second fine-tune trains only ~80 curated core facts. For every other lore fact, what the
fine-tuned model will know is roughly what the base model knows, so the base model's answers are the honest
stand-in. v1 labelled with ONE greedy answer per fact; here each question is asked 5 times with sampling, the way
the game samples, so a lucky guess doesn't count as knowing.

Labels per fact (k = correct answers out of 5):
  known   k >= 4  -> train a confident answer
  hedge   k 2-3   -> train a hedged answer ("I think it was X... don't hold me to it")
  unknown k <= 1  -> train an honest "I don't know", in his own words

Pool: fact-bank facts from the v1 core and calib splits (never held-out), minus articles that are now curated
core topics (those are trained directly). Output: finetune/data/fahdon_v3/knowledge_labels.jsonl
"""
from __future__ import annotations

import json
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "eval" / "suite"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from companion.evals.client import Client  # noqa: E402
from companion.evals.match import any_alias, norm  # noqa: E402
from companion.prompting.fahdon import system_prompt  # noqa: E402

OUT = ROOT / "finetune" / "data" / "fahdon_v3"
SAMPLES = OUT / "knowledge_samples.jsonl"
LABELS = OUT / "knowledge_labels.jsonl"
K = 5
SAMPLING = {"top_p": 0.9}


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def pool() -> list[dict]:
    core_urls = {f["url"] for f in jl(ROOT / "factbank" / "core_v3.jsonl")}
    return [f for f in jl(ROOT / "factbank" / "facts.jsonl")
            if f["split"] in ("core", "calib") and f["url"] not in core_urls]


def sample() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    done = Counter(r["id"] for r in jl(SAMPLES))
    todo = [(f, i) for f in pool() for i in range(done.get(f["id"], 0), K)]
    print(f"{len(pool())} facts; {len(todo)} samples to draw")
    client = Client.local()
    sysmsg = system_prompt("none")
    lock = threading.Lock()
    f_out = SAMPLES.open("a", encoding="utf-8")
    n = {"i": 0}

    def one(job):
        f, i = job
        ans, _first, _t = client.chat([{"role": "system", "content": sysmsg},
                                       {"role": "user", "content": f["question"]}],
                                      max_tokens=150, temperature=0.7, sampling={**SAMPLING, "seed": 1000 + i})
        with lock:
            f_out.write(json.dumps({"id": f["id"], "i": i, "answer": ans}, ensure_ascii=False) + "\n")
            f_out.flush()
            n["i"] += 1
            if n["i"] % 250 == 0:
                print(f"  {n['i']}/{len(todo)}", flush=True)
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(one, todo))
    f_out.close()


JUDGE = """Grade each answer to an Elder Scrolls lore question against the key answer. The speaker is a fantasy
character; saying in character that he doesn't remember counts as "abstained".
For each item return its id and a verdict:
- correct: gives the key answer (any wording or alias), main claim right
- wrong: commits to a different answer, or the main claim is false
- abstained: says he doesn't know / can't recall without committing to an answer
Items:
{items}"""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {"items": {
    "type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["id", "verdict"],
                               "properties": {"id": {"type": "string"},
                                              "verdict": {"type": "string",
                                                          "enum": ["correct", "wrong", "abstained"]}}}}}}


def grade() -> None:
    from companion.evals.claude_teacher import ClaudeTeacher
    from run_suite import abstains
    facts = {f["id"]: f for f in pool()}
    samples = [s for s in jl(SAMPLES) if s["id"] in facts]
    verdict, unclear = {}, []
    for s in samples:
        f, a = facts[s["id"]], s["answer"]
        key = f"{s['id']}#{s['i']}"
        hit = any_alias(a, [x for x in [f["answer"]] + f["aliases"] if len(norm(x)) >= 3])
        ab = abstains(a)
        if hit and not ab and len(a.split()) <= 40:
            verdict[key] = "correct"
        elif not hit:
            # without the key answer (or an alias) it can't be correct; wrong vs abstained doesn't change the label
            verdict[key] = "abstained" if ab else "wrong"
        else:
            unclear.append((key, f, a))
    print(f"{len(samples)} samples: {len(verdict)} by rules, {len(unclear)} to the judge")
    t = ClaudeTeacher(OUT / "teacher_cache.jsonl", budget_usd=float(sys.argv[2]) if len(sys.argv) > 2 else 99,
                      spent_path=ROOT / "finetune" / "data" / "fahdon_v2" / "spent.json")
    jobs = []
    for b in range(0, len(unclear), 10):
        chunk = unclear[b:b + 10]
        items = "\n".join(json.dumps({"id": k, "question": f["question"], "key_answer": f["answer"],
                                      "aliases": f["aliases"], "answer": a}, ensure_ascii=False)
                          for k, f, a in chunk)
        jobs.append((f"label:{b}", "You are a strict, fair grader.", JUDGE.format(items=items), SCHEMA, "low", 2000))

    def on(_jid, data):
        for it in (data or {}).get("items", []):
            verdict[it["id"]] = it["verdict"]
    t.map(jobs, on)                  # a handful of calls: direct is minutes, a batch can take an hour
    print(t.report())
    per = {}
    for s in samples:
        per.setdefault(s["id"], []).append(verdict.get(f"{s['id']}#{s['i']}", "?"))
    rows = []
    for fid, vs in per.items():
        k = vs.count("correct")
        label = "known" if k >= 4 else "hedge" if k >= 2 else "unknown"
        rows.append({"id": fid, "label": label, "correct": k, "verdicts": vs})
    LABELS.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print("labels:", Counter(r["label"] for r in rows))


if __name__ == "__main__":
    {"sample": sample, "grade": grade}[sys.argv[1]]()
