"""Export a UESP XML dump as organised JSONL (+ Markdown) per namespace.

Usage:
    python tools/export_uesp.py path\\to\\uespwiki-YYYY-MM-DD-current.xml [--no-markdown]

Output: LLM-Companion\\uesp\\export\\  (Lore.jsonl, Skyrim.jsonl, Morrowind.jsonl, Oblivion.jsonl,
redirects.jsonl, markdown\\<namespace>\\<page>.md, summary.json, LICENSE.txt)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.lore.uesp_export import export  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "uesp" / "export"


def main(argv: list[str]) -> None:
    args = [a for a in argv if not a.startswith("--")]
    if not args:
        print(__doc__)
        sys.exit(1)
    summary = export(Path(args[0]), OUT, markdown="--no-markdown" not in argv)
    print(json.dumps(summary, indent=2))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
