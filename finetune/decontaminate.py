"""Drop training examples that would leak eval items, using the same rules as eval/suite/check_contamination.py.

    python finetune/decontaminate.py full        # rewrites finetune/data/fahdon_v2/full_{all,train,val}

An example is dropped if any of its messages
  - contains an eval question/prompt exactly (normalised), or
  - covers >= 30% of an eval question's 8-word sequences (the checker fails at 50% over ALL training text
    combined, so each contributing example has to go, not only the single worst one), or
  - is an eval-only wording of a core fact, or comes from a held-out article.
The checker must then report CLEAN; build_fahdon_dataset.py runs clean() before writing its files.
"""
from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "eval" / "suite"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from check_contamination import eval_texts, forbidden_meta, grams  # noqa: E402
from companion.evals.match import norm  # noqa: E402

OUT = ROOT / "finetune" / "data" / "fahdon_v2"
SHARE = 0.3


def clean(examples: list[dict]) -> tuple[list[dict], list[tuple[dict, str]]]:
    evals = [(iid, norm(q)) for iid, q in eval_texts()]
    evals = [(iid, nq, grams(nq.split())) for iid, nq in evals]
    held_urls, eval_wordings = forbidden_meta()
    # index eval 8-grams so each message is checked against only the eval items it shares a gram with
    by_gram: dict[tuple, list[int]] = {}
    for k, (_iid, _nq, g) in enumerate(evals):
        for t in g:
            by_gram.setdefault(t, []).append(k)
    kept, dropped = [], []
    for e in examples:
        why = None
        if e.get("meta", {}).get("url") in held_urls:
            why = "held-out article"
        for m in e["messages"]:
            if why:
                break
            nt = norm(m["content"])
            if nt in eval_wordings:
                why = "eval-only wording"
                break
            mg = grams(nt.split())
            counts: dict[int, int] = {}
            for t in mg:
                for k in by_gram.get(t, ()):
                    counts[k] = counts.get(k, 0) + 1
            for k, c in counts.items():
                if c / len(evals[k][2]) >= SHARE:
                    why = f"near {evals[k][0]} ({m['role']})"
                    break
            if why:
                break
            for iid, nq, _g in evals:
                if len(nq) >= 12 and nq in nt:
                    why = f"exact {iid} ({m['role']})"
                    break
        if why:
            dropped.append((e, why))
        else:
            kept.append(e)
    return kept, dropped


def write(name: str, examples: list[dict], seed: int = 13) -> None:
    rng = random.Random(seed)
    rng.shuffle(examples)
    n_val = max(1, len(examples) // 20)
    for i, e in enumerate(examples):
        e["id"] = f"{name}-{i:05d}"
    for split, rows in (("val", examples[:n_val]), ("train", examples[n_val:])):
        with gzip.open(OUT / f"{name}_{split}.jsonl.gz", "wt", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    (OUT / f"{name}_all.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples),
                                           encoding="utf-8")


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "full"
    src = OUT / f"{name}_all.jsonl"
    examples = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    kept, dropped = clean(examples)
    for e, why in dropped:
        print(f"  drop {e['part']}/{e['kind']}: {why}")
    print(f"kept {len(kept)} of {len(examples)}; dropped {len(dropped)}")
    write(name, kept)


if __name__ == "__main__":
    main()
