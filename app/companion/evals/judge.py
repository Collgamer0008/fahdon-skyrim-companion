"""LLM-as-judge for answers: faithfulness to the sources, whether it answers the question, and persona.

Used by eval/answers/run_answer_eval.py and finetune/evaluate.py. The judge is a stronger model than the one
being judged (default gpt-oss-120b on Groq) and sees exactly the evidence the answering model saw.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from ..llm.gateway import LLMGateway

JUDGE_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]

JUDGE_PROMPT = """You grade answers from "Fahdon", a companion character in the game Skyrim who must answer ONLY from the
evidence it was given (<facts> about the player's game, <lore> passages from in-game texts or the UESP wiki).

Score each item from 1 (bad) to 5 (excellent):
- faithfulness: every claim in the answer is supported by the evidence. Claims from outside knowledge, even if
  true in Elder Scrolls lore, lower the score. Saying "the sources don't say" is faithful.
- answers_question: the first sentence addresses the question; the answer is useful. If the evidence truly
  can't answer, an honest "I don't know" scores 5 and an invented answer scores 1.
- persona: sounds like a warm, plain-spoken friend in Skyrim (not a report, not an AI assistant), short,
  no markdown, no "according to the evidence".
{reference_rule}
Return ONLY a JSON object:
{{"faithfulness": n, "answers_question": n, "persona": n, "unsupported_claims": ["..."], "note": "one short sentence"}}

<question>
{question}
</question>

<evidence>
{evidence}
</evidence>
{reference_block}
<answer>
{answer}
</answer>"""


@dataclass
class Verdict:
    faithfulness: int = 0
    answers_question: int = 0
    persona: int = 0
    unsupported_claims: list | None = None
    note: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


_JSON = re.compile(r"\{.*\}", re.DOTALL)


def _parse(text: str) -> Verdict:
    m = _JSON.search(text)
    if not m:
        return Verdict(error=f"no JSON in judge output: {text[:120]!r}")
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return Verdict(error=f"bad JSON: {e}")

    def score(k: str) -> int:
        try:
            return max(1, min(5, int(round(float(d.get(k, 0))))))
        except (TypeError, ValueError):
            return 0
    return Verdict(score("faithfulness"), score("answers_question"), score("persona"),
                   list(d.get("unsupported_claims") or []), str(d.get("note", ""))[:300])


class Judge:
    def __init__(self, gateway: LLMGateway | None = None, models: list[str] | None = None):
        self.llm = gateway or LLMGateway(models=models or list(JUDGE_MODELS))

    def grade(self, question: str, evidence: str, answer: str, reference: str | None = None) -> Verdict:
        if reference:
            rule = ("- A reference answer written from the same evidence is given for comparison; the answer may word "
                    "things differently or include other supported details.")
            block = f"\n<reference_answer>\n{reference}\n</reference_answer>\n"
        else:
            rule, block = "", ""
        prompt = JUDGE_PROMPT.format(question=question, evidence=evidence[:14000], answer=answer,
                                     reference_rule=rule, reference_block=block)
        try:
            out = "".join(self.llm.stream([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=900))
        except Exception as e:                      # rate limit after all fallbacks, network, ...
            return Verdict(error=f"{e.__class__.__name__}: {e}")
        return _parse(out)
