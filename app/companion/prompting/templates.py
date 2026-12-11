"""Load prompt text files from data/prompts/ ('#' lines are comments; placeholders use ${name})."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from string import Template

PROMPT_DIR = Path(__file__).resolve().parents[2] / "data" / "prompts"


@lru_cache(maxsize=None)
def load(name: str) -> str:
    """Read data/prompts/<name>, dropping comment lines and surrounding blank lines."""
    text = (PROMPT_DIR / name).read_text(encoding="utf-8")
    return "\n".join(line for line in text.splitlines() if not line.startswith("#")).strip()


def render(name: str, **values: str) -> str:
    """Fill ${placeholders}; a missing value raises KeyError so broken templates fail loudly."""
    return Template(load(name)).substitute(values)


def spoiler_rule(level: int) -> str:
    matches = sorted(PROMPT_DIR.glob(f"spoilers/{level}_*.txt"))
    if not matches:
        raise FileNotFoundError(f"no prompt file for spoiler level {level}")
    return load(matches[0].relative_to(PROMPT_DIR).as_posix())


def dovahzul_words() -> str:
    """'fahdon (friend), mid (loyal), ...' from dovahzul.txt."""
    pairs = [line.split("=", 1) for line in load("dovahzul.txt").splitlines() if "=" in line]
    return ", ".join(f"{w.strip()} ({m.strip()})" for w, m in pairs)


def reload() -> None:
    """Pick up edited prompt files without restarting."""
    load.cache_clear()
