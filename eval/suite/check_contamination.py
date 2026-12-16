"""Fail loudly if any eval item leaked into training data. Run before EVERY fine-tune.

    python eval/suite/check_contamination.py finetune/data/<name>/train.jsonl.gz [more files...]

Checks every training example (chat JSON lines with "messages"; optional "meta" with "fact_id" / "url"):
  1. exact      an eval question/prompt appears inside a training message (after normalising case and punctuation)
  2. near       >= 50% of an eval question's 8-word sequences appear in training text (catches light rewording)
  3. metadata   a training example is built from a held-out article or uses an eval-only wording of a core fact
Exit code 1 if anything is found, so a training script can refuse to start.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "app"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from companion.evals.match import norm  # noqa: E402

N = 8


def grams(tokens: list[str]) -> set[tuple]:
    return {tuple(tokens[i:i + N]) for i in range(len(tokens) - N + 1)}


def eval_texts() -> list[tuple[str, str]]:
    """Every question / prompt / player turn of every suite version (v2 = v1 + A0, larger D, G)."""
    out, seen = [], set()
    for p in sorted((HERE / "v1").glob("*.jsonl")) + sorted((HERE / "v2").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            it = json.loads(line)
            for t in [it.get("question"), it.get("prompt")] + list(it.get("turns", [])):
                # short chat turns ("what happened", "k") are generic: any conversation data contains them, and
                # finding one proves nothing. Longer turns and every question/prompt are still checked.
                if it.get("suite") in ("D", "G") and t in it.get("turns", []) and len(t.split()) < 5:
                    continue
                if t and (it["id"], t) not in seen:
                    seen.add((it["id"], t))
                    out.append((it["id"], t))
    return out


def forbidden_meta() -> tuple[set[str], set[str]]:
    """held-out article urls, and eval-only wordings (core paraphrases / reversals)"""
    urls, wordings = set(), set()
    fb = ROOT / "factbank" / "facts.jsonl"
    for line in fb.read_text(encoding="utf-8").splitlines():
        f = json.loads(line)
        if f["split"] == "heldout":
            urls.add(f["url"])
        elif f["split"] == "core":
            wordings |= {norm(p) for p in f["paraphrases"]}
            if f["reverse"]:
                wordings.add(norm(f["reverse"]["question"]))
    return urls, wordings


def read_train(p: Path):
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                yield i, json.loads(line)


def main() -> None:
    files = [Path(a) for a in sys.argv[1:]]
    if not files:
        print(__doc__)
        sys.exit(2)
    evals = eval_texts()
    held_urls, eval_wordings = forbidden_meta()
    problems = []
    train_norm, train_grams, n_rows = [], set(), 0
    for p in files:
        for i, row in read_train(p):
            n_rows += 1
            texts = [m.get("content", "") for m in row.get("messages", [])]
            for t in texts:
                nt = norm(t)
                train_norm.append(nt)
                train_grams |= grams(nt.split())
                if nt in eval_wordings:
                    problems.append(("metadata", f"{p.name}:{i}", "uses an eval-only wording", t[:100]))
            meta = row.get("meta", {})
            if meta.get("url") in held_urls:
                problems.append(("metadata", f"{p.name}:{i}", "built from a held-out article", meta["url"]))
    blob = "\n".join(train_norm)
    for iid, q in evals:
        nq = norm(q)
        if len(nq) >= 12 and nq in blob:
            problems.append(("exact", iid, "eval text found in training data", q[:100]))
            continue
        g = grams(nq.split())
        if g:
            share = len(g & train_grams) / len(g)
            if share >= 0.5:
                problems.append(("near", iid, f"{share:.0%} of its 8-grams are in training data", q[:100]))

    print(f"checked {n_rows} training examples against {len(evals)} eval texts")
    if not problems:
        print("CLEAN: no contamination found")
        return
    by = {}
    for kind, *_ in problems:
        by[kind] = by.get(kind, 0) + 1
    print(f"CONTAMINATED: {len(problems)} problems {by}")
    for kind, where, why, text in problems[:25]:
        print(f"  [{kind}] {where}: {why}: {text!r}")
    sys.exit(1)


if __name__ == "__main__":
    main()
