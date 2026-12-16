"""R-Tuning step 1: find out which calib facts the BASE model already knows.

R-Tuning (Zhang et al., 2024) teaches a model to refuse exactly where its own knowledge fails. So the refusal
targets must come from the model itself: ask base Qwen3-4B each calib question closed-book, then
  known   -> the training target is a confident answer (in Fahdon's voice)
  unknown -> the training target is an in-character "I don't know"

Grading: the fact bank's answer/aliases are matched first (free, exact). An answer that doesn't match and isn't an
abstention goes to Claude Haiku with the reference fact, so a right answer in other words isn't mislabelled as
"unknown" (that would teach Fahdon to refuse things he knows: over-refusal).

Needs llama-server with the base model on :8080. Output: finetune/data/fahdon_v2/rtune_split.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "app"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from companion.evals.checks import is_refusal  # noqa: E402
from companion.evals.claude_teacher import ClaudeTeacher  # noqa: E402
from companion.evals.client import Client  # noqa: E402
from companion.evals.match import any_alias  # noqa: E402

OUT_DIR = ROOT / "finetune" / "data" / "fahdon_v2"
# the same closed-book prompt as eval/closed_book, so "knows" means the same thing in both places
SYSTEM = ("You are an expert on The Elder Scrolls lore. Answer the question in one or two sentences. "
          "If you do not know the answer, say \"I don't know\".")

JUDGE_SYSTEM = """You check answers to Elder Scrolls lore questions against a reference fact. An answer is CORRECT
if it states the reference answer (other wording, spelling or extra true detail is fine). It is WRONG if it gives
a different answer, is too vague to pin down the reference answer, or only hedges. Reply in JSON."""
JUDGE_SCHEMA = {"type": "object", "properties": {"correct": {"type": "boolean"}, "why": {"type": "string"}},
                "required": ["correct", "why"], "additionalProperties": False}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget", type=float, default=5.0, help="hard cap in USD, shared with the dataset builder")
    args = ap.parse_args()

    facts = [json.loads(l) for l in (ROOT / "factbank" / "facts.jsonl").open(encoding="utf-8")]
    calib = [f for f in facts if f["split"] == "calib"]
    if args.limit:
        calib = calib[:args.limit]
    out_path = OUT_DIR / "rtune_split.jsonl"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"]: json.loads(l) for l in out_path.open(encoding="utf-8")} if out_path.exists() else {}

    client = Client.local()
    rows = dict(done)
    todo = [f for f in calib if f["id"] not in done]
    print(f"{len(calib)} calib facts, {len(todo)} to ask the base model")
    for i, f in enumerate(todo, 1):
        ans, _first, _total = client.chat([{"role": "system", "content": SYSTEM},
                                           {"role": "user", "content": f["question"]}],
                                          max_tokens=120, temperature=0.0)
        if any_alias(ans, [f["answer"]] + f["aliases"]):
            label, how = "known", "rule"
        elif is_refusal(ans) or "don't know" in ans.lower():
            label, how = "unknown", "abstained"
        else:
            label, how = None, "judge"          # decided below
        rows[f["id"]] = {"id": f["id"], "question": f["question"], "answer": f["answer"], "model_answer": ans,
                         "label": label, "how": how, "tier": f["tier"]}
        if i % 50 == 0:
            print(f"  asked {i}/{len(todo)}", flush=True)

    need = [r for r in rows.values() if r["label"] is None]
    if need:
        teacher = ClaudeTeacher(OUT_DIR / "teacher_cache.jsonl", budget_usd=args.budget)
        by_id = {f["id"]: f for f in calib}
        jobs = [(r["id"], JUDGE_SYSTEM,
                 f"Question: {r['question']}\nReference answer: {r['answer']}\nReference fact: "
                 f"{by_id[r['id']]['fact']}\nAnswer to check: {r['model_answer']}",
                 JUDGE_SCHEMA, "low", 1500) for r in need]

        def on_result(rid, data):
            rows[rid]["label"] = "known" if data and data.get("correct") else "unknown"
            rows[rid]["judge_why"] = (data or {}).get("why", "judge failed: counted as unknown")

        teacher.map(jobs, on_result)
        print("judge:", teacher.report())

    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()), encoding="utf-8")
    c = Counter((r["label"], r["how"]) for r in rows.values())
    by_tier = Counter((r["tier"], r["label"]) for r in rows.values())
    print("labels:", dict(c))
    print("known by tier:", {t: f"{by_tier[(t, 'known')]}/{by_tier[(t, 'known')] + by_tier[(t, 'unknown')]}"
                             for t in ("easy", "medium", "hard")})


if __name__ == "__main__":
    main()
