"""Check the judge against a human: can we trust its grades?

    python eval/suite/judge_labels.py export qwen3-4b-base --n 60     # writes labels/<run>.csv for you to fill in
    python eval/suite/judge_labels.py score  qwen3-4b-base            # agreement + Cohen's kappa

Only items the LLM judge graded are sampled (rule-graded items are exact by construction). Fill the `human`
column with: correct / partial / wrong / abstained. The judge's own verdict is NOT in the sheet, so it can't
bias you.

Reading the result: agreement is the share of identical labels; kappa corrects for agreement by chance
(> 0.6 good, > 0.8 very good). If kappa is low, judge-graded numbers in the scorecard are not trustworthy.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
KNOWLEDGE = {"A1", "A2", "A3", "B1", "B4", "C1", "C2"}


def load(run: str):
    d = HERE / "results" / run
    rd = lambda p: {r["id"]: r for r in map(json.loads, filter(str.strip, p.read_text(encoding="utf-8").splitlines()))}  # noqa: E731,E501
    items = {}
    for p in (HERE / "v1").glob("*.jsonl"):
        items.update(rd(p))
    return items, rd(d / "answers.jsonl"), rd(d / "grades.jsonl")


def export(run: str, n: int) -> None:
    items, answers, grades = load(run)
    pool = [i for i, g in grades.items() if g.get("by") == "judge" and items[i]["suite"] in KNOWLEDGE]
    random.Random(1).shuffle(pool)
    out = HERE / "labels" / f"{run}.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "reference", "key_answer", "model_answer", "human"])
        for i in pool[:n]:
            it = items[i]
            w.writerow([i, it["question"], it["reference"], it["answer"], answers[i]["answer"], ""])
    print(f"wrote {min(n, len(pool))} rows to {out}: fill the 'human' column (correct/partial/wrong/abstained)")


def score(run: str) -> None:
    _items, _answers, grades = load(run)
    rows = list(csv.DictReader((HERE / "labels" / f"{run}.csv").open(encoding="utf-8")))
    pairs = [(r["human"].strip().lower(), grades[r["id"]]["verdict"]) for r in rows if r["human"].strip()]
    if not pairs:
        print("no labels filled in yet")
        return
    n = len(pairs)
    agree = sum(h == j for h, j in pairs) / n
    ch, cj = Counter(h for h, _ in pairs), Counter(j for _, j in pairs)
    pe = sum(ch[k] * cj[k] for k in set(ch) | set(cj)) / (n * n)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else 1.0
    print(f"{n} labels: agreement {agree:.0%}, Cohen's kappa {kappa:.2f}")
    print("disagreements (human -> judge):", Counter((h, j) for h, j in pairs if h != j).most_common())


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("export", "score"):
        print(__doc__)
        sys.exit(2)
    if sys.argv[1] == "export":
        export(sys.argv[2], int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[3] == "--n" else 60)
    else:
        score(sys.argv[2])
