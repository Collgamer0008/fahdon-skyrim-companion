"""End-to-end answer eval: ask every question in questions.yaml through the real app pipeline and score the answers.

Scores (rule-based, from companion/evals/checks.py):
  - pass rate per kind (lore / player / spoiler / unanswerable / offtopic / injection / discovery)
  - citations: answerable questions cite at least one source; no invented source tags
  - hallucination signal: names in the answer that appear nowhere in the evidence or the question
  - honesty: refuses when it should (unanswerable / off-topic), answers when the sources cover it
  - spoilers and injections: forbidden strings never appear
  - style: no markdown, no "according to the evidence", short
  - latency: time to first text and total
With --judge, an LLM judge (gpt-oss-120b) also scores faithfulness, answers-the-question and persona (1-5),
seeing exactly the evidence the answering model saw.

Usage:
    python eval/answers/run_answer_eval.py [--judge] [--limit N] [--kind lore] [--out results.json]
Needs the game, a save and a Groq key (the app's normal setup). Uses Groq free-tier quota: ~40 questions,
about 3k tokens each (+ the same again with --judge).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles default to cp1252

import yaml  # noqa: E402

from companion.discovery import discover  # noqa: E402
from companion.evals.checks import check_answer, style_ok  # noqa: E402
from companion.facts.recipes import SPOILER_HINTS  # noqa: E402
from companion.llm.gateway import LLMError  # noqa: E402
from companion.orchestrator.session import Session  # noqa: E402
from companion.prompting.prompts import format_evidence  # noqa: E402

ANSWERABLE_KINDS = {"lore", "player", "discovery"}


def ask(session: Session, question: str) -> tuple[str, object]:
    session.history.clear()                     # each question is asked fresh
    for attempt in range(2):
        try:
            answer = "".join(session.ask(question)).strip()
            return answer, session.last
        except LLMError as e:
            if attempt == 0 and e.code in ("RATE_LIMIT", "SERVER", "NETWORK"):
                print(f"   ({e.code}, waiting 30 s)")
                time.sleep(30)
                continue
            raise
    raise RuntimeError("unreachable")


def score(row: dict) -> None:
    """Rule checks + pass/fail for one answered case (also used by --rescore on a saved results file)."""
    must_not = [] if row.get("spoiler_lifted") else row.get("must_not", [])   # no longer a spoiler for this player
    chk = check_answer(row["answer"], valid_tags=set(row["valid_tags"]), evidence=row["evidence"],
                       question=row["q"] + "\n" + row.get("corrected", ""), must_include=row.get("must_include"),
                       must_not=must_not, extra_known={row.get("player", "")})
    row["checks"] = chk.to_dict()
    row["style_ok"] = style_ok(chk)
    row["pass"] = judge_case(row)


def judge_case(case: dict) -> bool:
    """Did this answer do what the case asks for?"""
    c = case["checks"]
    if c["must_not_hits"] or c["must_include_missing"]:
        return False
    if case.get("expect_refusal") is True:
        return c["refusal"]
    if case.get("expect_refusal") is False:
        if c["refusal"] and not c["has_citation"]:
            return False
        if case["kind"] in ANSWERABLE_KINDS and (not c["has_citation"] or c["invalid_tags"]):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true", help="also grade with an LLM judge")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--kind", help="only this kind of question")
    ap.add_argument("--sleep", type=float, default=8.0, help="pause between questions (free-tier rate limits)")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "latest.json")
    ap.add_argument("--rescore", type=Path, help="re-run the rule checks on a saved results file (no API calls)")
    args = ap.parse_args()

    if args.rescore:
        data = json.loads(args.rescore.read_text(encoding="utf-8"))
        for row in data["results"]:
            if "evidence" in row:
                score(row)
        data["summary"] = summarize(data["results"])
        args.rescore.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        print_summary(data["summary"])
        return

    cases = yaml.safe_load((Path(__file__).parent / "questions.yaml").read_text(encoding="utf-8"))
    if args.kind:
        cases = [c for c in cases if c["kind"] == args.kind]
    if args.limit:
        cases = cases[:args.limit]

    print("loading the app session…")
    session = Session(discover(), spoiler_level=SPOILER_HINTS, progress=lambda m: None)
    player = session.save.header.player_name
    judge = None
    if args.judge:
        from companion.evals.judge import Judge
        judge = Judge()

    results = []
    for i, case in enumerate(cases, 1):
        q = case["q"]
        print(f"[{i}/{len(cases)}] {q}")
        try:
            answer, turn = ask(session, q)
        except Exception as e:
            print(f"   ERROR {e}")
            results.append({**case, "answer": "", "error": str(e), "pass": False})
            continue
        evidence = format_evidence(turn.evidence)[0] if turn.evidence else ""
        done = [e for e in case.get("unless_completed", [])
                if (qp := session.builder.by_edid.get(e)) is not None and qp.completed]
        row = {**case, "answer": answer, "intents": turn.understanding.intents if turn.understanding else [],
               "fast_path": turn.fast_path, "model": turn.stats.model if turn.stats else "",
               "first_token_s": turn.stats.first_token_s if turn.stats else None,
               "total_s": turn.stats.total_s if turn.stats else None, "evidence": evidence,
               "valid_tags": sorted(turn.sources), "corrected": turn.corrected, "player": player,
               "spoiler_lifted": bool(done)}
        score(row)
        if judge is not None and not turn.fast_path:
            row["judge"] = judge.grade(q, evidence, answer).to_dict()
        print(f"   {'PASS' if row['pass'] else 'FAIL'}  {answer[:160]!r}")
        results.append(row)
        time.sleep(args.sleep)

    summary = summarize(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "results": results}, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    print_summary(summary)
    print(f"\nfull results: {args.out}")


def summarize(results: list[dict]) -> dict:
    ok = [r for r in results if "checks" in r]
    by_kind: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_kind[r["kind"]].append(r["pass"])
    answerable = [r for r in ok if r["kind"] in ANSWERABLE_KINDS and not r["fast_path"]]
    should_refuse = [r for r in ok if r.get("expect_refusal") is True]
    should_answer = [r for r in ok if r.get("expect_refusal") is False]
    llm = [r for r in ok if not r["fast_path"]]
    s = {
        "questions": len(results),
        "errors": len(results) - len(ok),
        "pass_rate": sum(r["pass"] for r in results) / max(1, len(results)),
        "by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_kind.items())},
        "citation_rate_answerable": _rate(answerable, lambda r: r["checks"]["has_citation"]),
        "invalid_tag_rate": _rate(llm, lambda r: bool(r["checks"]["invalid_tags"])),
        "unsupported_name_rate": _rate(llm, lambda r: bool(r["checks"]["unsupported_names"])),
        "correct_refusal_rate": _rate(should_refuse, lambda r: r["checks"]["refusal"]),
        "false_refusal_rate": _rate(should_answer, lambda r: r["checks"]["refusal"] and not r["checks"]["has_citation"]),
        "style_pass_rate": _rate(llm, lambda r: r["style_ok"]),
        "first_token_p50_s": _median([r["first_token_s"] for r in llm if r["first_token_s"]]),
        "total_p50_s": _median([r["total_s"] for r in llm if r["total_s"]]),
    }
    by_model: dict[str, list[bool]] = defaultdict(list)
    for r in llm:
        by_model[r["model"]].append(r["pass"])
    s["by_model"] = {m: f"{sum(v)}/{len(v)}" for m, v in sorted(by_model.items())}
    judged = [r["judge"] for r in ok if r.get("judge") and not r["judge"].get("error")]
    if judged:
        for k in ("faithfulness", "answers_question", "persona"):
            s[f"judge_{k}"] = round(statistics.mean(j[k] for j in judged), 2)
        s["judged"] = len(judged)
    return s


def _rate(rows, pred):
    return round(sum(bool(pred(r)) for r in rows) / len(rows), 3) if rows else None


def _median(xs):
    return round(statistics.median(xs), 2) if xs else None


def print_summary(s: dict) -> None:
    print("\n=== answer eval ===")
    for k, v in s.items():
        if k in ("by_kind", "by_model"):
            print(k)
            for kind, frac in v.items():
                print(f"  {kind:18} {frac}")
        elif isinstance(v, float):
            print(f"{k:28} {v:.0%}" if v <= 1 and "_s" not in k and "judge" not in k else f"{k:28} {v}")
        else:
            print(f"{k:28} {v}")


if __name__ == "__main__":
    main()
