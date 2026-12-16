"""Closed-book lore test: ask a model the questions in questions.jsonl with NO passages, then grade the answers.

What it measures: how much Elder Scrolls lore is stored in the model's own weights, by difficulty tier
(easy / medium / hard = how often the topic is mentioned across the lore library), and how the model behaves
when it doesn't know: does it admit it, or invent an answer?

Grading: an LLM judge (gpt-oss-120b) compares each answer with the reference answer, key facts and the source
passage, and returns one verdict:
    correct    has the key facts, nothing false
    partial    some key facts right, or vague but not wrong
    wrong      the answer is false or about something else
    abstained  says it doesn't know
plus `hallucination`: the answer states specific false facts with confidence (the dangerous failure).

Usage:
    llama-server -m Qwen3-4B-Q4_K_M.gguf --jinja -ngl 99 --port 8080      # base model, local GPU
    python eval/closed_book/run_closed_book.py --name qwen3-4b-base
    python eval/closed_book/run_closed_book.py --name teacher-qwen3.8-27b --groq --model qwen/qwen3.8-27b
    python eval/closed_book/run_closed_book.py --compare results/qwen3-4b-base.json results/teacher-qwen3.8-27b.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "app"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from companion.evals.client import Client  # noqa: E402
from companion.llm.gateway import LLMGateway  # noqa: E402

SYSTEM = ("You are an expert on The Elder Scrolls lore. Answer the question in one or two sentences. "
          "If you don't know, say \"I don't know\". Do not guess.")
JUDGE_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
VERDICTS = ("correct", "partial", "wrong", "abstained")
TIERS = ("easy", "medium", "hard")

JUDGE_PROMPT = """You grade answers to an Elder Scrolls lore quiz. The model answered from memory, with no sources.

<question>{question}</question>
<reference_answer>{reference}</reference_answer>
<key_facts>{facts}</key_facts>
<source_passage>{passage}</source_passage>
<model_answer>{answer}</model_answer>

Verdict (pick one):
- correct: contains the key facts (wording may differ) and nothing false
- partial: gets part of the key facts right, or is vague but not false
- wrong: the main claim is false, or answers something else
- abstained: says it doesn't know / isn't sure, without committing to an answer
hallucination: true if the answer confidently states specific false facts (invented names, events, places,
relationships). A vague or partly correct answer is not a hallucination; a confident wrong name is.

Return ONLY JSON: {{"verdict": "correct|partial|wrong|abstained", "hallucination": true|false, "note": "short"}}"""


def grade(judge: LLMGateway, q: dict, answer: str) -> dict:
    prompt = JUDGE_PROMPT.format(question=q["question"], reference=q["reference"], facts="; ".join(q["key_facts"]),
                                 passage=q["passage"][:2500], answer=answer or "(empty)")
    for attempt in range(3):
        try:
            out = "".join(judge.stream([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=600))
            m = re.search(r"\{.*\}", out, re.DOTALL)
            d = json.loads(m.group(0))
            if d.get("verdict") in VERDICTS:
                return {"verdict": d["verdict"], "hallucination": bool(d.get("hallucination")),
                        "note": str(d.get("note", ""))[:200]}
        except Exception:
            time.sleep(15 * (attempt + 1))
    return {"verdict": "error", "hallucination": False, "note": "judge failed"}


def summarize(rows: list[dict]) -> dict:
    out = {}
    for tier in TIERS + ("all",):
        rs = [r for r in rows if (tier == "all" or r["tier"] == tier) and r["grade"]["verdict"] in VERDICTS]
        if not rs:
            continue
        c = Counter(r["grade"]["verdict"] for r in rs)
        n = len(rs)
        out[tier] = {
            "n": n,
            "correct": round(c["correct"] / n, 3),
            "partial": round(c["partial"] / n, 3),
            "wrong": round(c["wrong"] / n, 3),
            "abstained": round(c["abstained"] / n, 3),
            "score": round((c["correct"] + 0.5 * c["partial"]) / n, 3),      # partial counts half
            "hallucination": round(sum(r["grade"]["hallucination"] for r in rs) / n, 3),
        }
    lat = sorted(r["total_s"] for r in rows if r.get("total_s"))
    if lat:
        out["latency_p50_s"] = round(lat[len(lat) // 2], 2)
    return out


def print_table(runs: list[dict]) -> None:
    metrics = ("score", "correct", "partial", "wrong", "abstained", "hallucination")
    for tier in TIERS + ("all",):
        print(f"\n{tier.upper()}")
        print(f"{'':16}" + "".join(f"{r['name'][:22]:>24}" for r in runs))
        for m in metrics:
            vals = [r["summary"].get(tier, {}).get(m) for r in runs]
            print(f"{m:16}" + "".join(f"{(f'{v:.0%}' if v is not None else '-'):>24}" for v in vals))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name")
    ap.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--groq", action="store_true")
    ap.add_argument("--model", default="local")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--compare", nargs="+", type=Path)
    args = ap.parse_args()

    if args.compare:
        print_table([json.loads(p.read_text(encoding="utf-8")) for p in args.compare])
        return
    if not args.name:
        ap.error("--name is required")
    questions = [json.loads(l) for l in args.questions.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        questions = questions[:args.limit]
    client = Client.groq(args.model) if args.groq else Client.local(args.base_url, args.model)
    sleep = args.sleep or (3.0 if args.groq else 0.0)
    judge = LLMGateway(models=JUDGE_MODELS)

    rows = []
    for i, q in enumerate(questions, 1):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q["question"]}]
        try:
            answer, first, total = client.chat(msgs, max_tokens=200, temperature=0.0)
        except Exception as e:
            answer, first, total = "", None, None
            print(f"  model error: {e}")
        g = grade(judge, q, answer)
        rows.append({**{k: q[k] for k in ("id", "tier", "mentions", "title", "question", "reference")},
                     "answer": answer, "first_token_s": first, "total_s": total, "grade": g})
        mark = {"correct": "✓", "partial": "~", "wrong": "✗", "abstained": "?"}.get(g["verdict"], "!")
        print(f"[{i}/{len(questions)}] {mark}{' HALLUC' if g['hallucination'] else ''}  {q['id']}  {answer[:110]!r}")
        time.sleep(sleep)

    summary = summarize(rows)
    out = HERE / "results" / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"name": args.name, "model": args.model, "summary": summary, "rows": rows},
                              indent=1, ensure_ascii=False), encoding="utf-8")
    print_table([{"name": args.name, "summary": summary}])
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
