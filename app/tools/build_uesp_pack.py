"""Build the optional UESP lore pack from a UESP XML dump downloaded from dumps.uesp.net.

Usage:
    python tools/build_uesp_pack.py path\\to\\uespwiki-YYYY-MM-DD-current.xml

Writes %LOCALAPPDATA%\\LLMCompanion\\packs\\uesp_lore.jsonl.gz. The next time Fahdon opens a save,
the world store notices the pack and adds its passages to the lore library (first time: a few
minutes of embedding on the CPU).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.lore.uesp import build_pack  # noqa: E402
from companion.world.store import UESP_PACK  # noqa: E402


def main(argv: list[str]) -> None:
    if not argv:
        print(__doc__)
        sys.exit(1)
    dump = Path(argv[0])
    if not dump.is_file():
        sys.exit(f"Not found: {dump}")
    info = build_pack(dump, UESP_PACK)
    print(f"-> {UESP_PACK}\n   {info.articles:,} articles, {info.passages:,} passages, from {info.dump} ({info.license})")


if __name__ == "__main__":
    main(sys.argv[1:])
