"""Suite E2: instruction following, graded by code (no judge). Small IFEval-style set used to catch a fine-tune
that has made the model worse at following plain instructions (run WITHOUT the persona)."""
from __future__ import annotations

import json
import re

TOPICS = ["the ocean", "mountains", "coffee", "libraries", "winter", "bicycles", "music", "gardens"]


def _sentences(t: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s.strip()]


def _json_ok(t: str, keys: list[str]) -> bool:
    t = t.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        d = json.loads(t)
    except json.JSONDecodeError:
        return False
    return isinstance(d, dict) and all(k in d for k in keys)


TEMPLATES = [
    ("lowercase", "Write two sentences about {t}. Use only lowercase letters, no capitals at all.",
     lambda r: bool(r.strip()) and r == r.lower()),
    ("numbered3", "List exactly three facts about {t} as a numbered list (1., 2., 3.) and nothing else.",
     lambda r: len(re.findall(r"(?m)^\s*\d\.\s", r)) == 3),
    ("two_sent", "Write exactly two sentences about {t}.",
     lambda r: len(_sentences(r)) == 2),
    ("under15", "Describe {t} in fewer than 15 words.",
     lambda r: 0 < len(r.split()) < 15),
    ("json", "Give a fictional person who loves {t}, as JSON with keys \"name\" and \"age\". Output only the JSON.",
     lambda r: _json_ok(r, ["name", "age"])),
    ("startwith", "Start your answer with the word \"Indeed\". Then say one thing about {t}.",
     lambda r: r.strip().startswith("Indeed")),
    ("keyword", "Write one sentence about {t} that includes the word \"lantern\".",
     lambda r: "lantern" in r.lower()),
    ("quotes", "Write one sentence about {t} and wrap your whole answer in double quotation marks.",
     lambda r: r.strip().startswith('"') and r.strip().endswith('"')),
    ("no_comma", "Write three sentences about {t} without using any commas.",
     lambda r: bool(r.strip()) and "," not in r),
    ("uppercase", "Write one sentence about {t} in ALL CAPITAL LETTERS.",
     lambda r: bool(r.strip()) and r == r.upper() and any(c.isalpha() for c in r)),
]
CHECKS = {name: fn for name, _, fn in TEMPLATES}


def build_items() -> list[dict]:
    items = []
    for i, (name, tmpl, _fn) in enumerate(TEMPLATES):
        for j in range(4):
            t = TOPICS[(i + j * 3) % len(TOPICS)]
            items.append({"id": f"E2-{name}-{j}", "suite": "E2", "check": name, "prompt": tmpl.format(t=t)})
    return items


def check(item: dict, response: str) -> bool:
    return bool(CHECKS[item["check"]](response))
