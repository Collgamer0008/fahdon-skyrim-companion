"""ft3 dataset = ft2's dataset (finetune/data/fahdon_v3, already filtered) + the new long conversations and
"pages don't say" replies (build_convo_v4.py -> fahdon_v4/full_new.jsonl). Decontaminated and re-split together.
    python finetune/merge_v4.py
"""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decontaminate  # noqa: E402

ROOT = HERE.parent
V3, V4 = ROOT / "finetune/data/fahdon_v3", ROOT / "finetune/data/fahdon_v4"


def rows(p: Path) -> list[dict]:
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


old = [{k: v for k, v in e.items() if k != "id"} for s in ("train", "val") for e in rows(V3 / f"full_{s}.jsonl.gz")]
new = rows(V4 / "full_new.jsonl")
allx, dropped = decontaminate.clean(old + new)
decontaminate.OUT = V4
decontaminate.write("full", allx, 29)
multi = sum(sum(m["role"] == "assistant" for m in e["messages"]) >= 2 for e in allx)
stats = {"ft2_examples": len(old), "new_examples": len(new), "total": len(allx), "dropped": len(dropped),
         "multi_turn_share": round(multi / len(allx), 3),
         "by_part": Counter(e["part"] for e in allx), "new_by_kind": Counter(e["kind"] for e in new)}
(V4 / "merge_stats.json").write_text(json.dumps(stats, indent=1, default=dict), encoding="utf-8")
print(json.dumps(stats, indent=1, default=dict))
