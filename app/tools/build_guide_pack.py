"""Build the guide pack (UESP quest walkthroughs) from the organised UESP export.

Usage:
    python tools/export_uesp.py <dump.xml>     (first, if not done yet)
    python tools/build_guide_pack.py

Writes %LOCALAPPDATA%\\LLMCompanion\\packs\\uesp_guide.jsonl.gz.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.guide.pack import GUIDE_PACK, build_guide_pack  # noqa: E402

EXPORT = Path(__file__).resolve().parents[2] / "uesp" / "export" / "Skyrim.jsonl"

if __name__ == "__main__":
    if not EXPORT.is_file():
        sys.exit(f"Run tools/export_uesp.py first (missing {EXPORT})")
    n = build_guide_pack(EXPORT)
    print(f"{n} quest walkthroughs -> {GUIDE_PACK}")
