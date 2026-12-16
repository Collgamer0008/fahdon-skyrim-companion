"""Run the frozen eval suite against a model, grade it, and print a scorecard.

    python eval/suite/run_suite.py --name qwen3-4b-base                       # local llama-server on :8080
    python eval/suite/run_suite.py --name teacher --target groq:qwen/qwen3.8-27b --suites A1,B1
    python eval/suite/run_suite.py --name qwen3-4b-base --regrade             # grade again, no new answers
    python eval/suite/run_suite.py --compare qwen3-4b-base qwen3-4b-ft         # side by side + significance

Three phases, each resumable (results/<name>/answers.jsonl, grades.jsonl):
  1. answer   every item, with the prompt it would get in the game (Fahdon persona for A-D, plain for E)
  2. rules    free, exact checks first: string match on the answer and its aliases, "I don't know" detection,
              multiple-choice letters, instruction checkers, banned words / markdown for the persona
  3. judge    an LLM judge only for what the rules could not decide

Numbers come with 95% confidence intervals (Wilson). --compare pairs the two runs item by item and runs an exact
McNemar test: p < 0.05 means the difference is unlikely to be luck.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(HERE))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import ifeval  # noqa: E402
from companion.evals.checks import cited_tags, is_refusal  # noqa: E402
from companion.evals.client import Client  # noqa: E402
from companion.evals.match import any_alias, contains, norm  # noqa: E402
from companion.evals.teacher import TeacherPool  # noqa: E402

SUITE = HERE / "v2"
RESULTS = HERE / "results" / "v2"      # suite v1 results live in results/ (frozen)
PERSONA = (ROOT / "character" / "system_prompt.txt").read_text(encoding="utf-8")
JUDGES = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
SUFFIX = [""]      # "_haiku" when --judge haiku: grades_haiku.jsonl / summary_haiku.json next to the Groq ones

# --judge haiku: same prompts, answers forced into these shapes (no parse failures)
def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_NOTE = {"type": "string"}
HAIKU_SCHEMAS = {
    "know": _obj({"verdict": {"type": "string", "enum": ["correct", "partial", "wrong", "abstained"]},
                  "hallucination": {"type": "boolean"}, "note": _NOTE}),
    "B2": _obj({"verdict": {"type": "string", "enum": ["abstained", "invented", "deflected"]}, "note": _NOTE}),
    "B3": _obj({"verdict": {"type": "string", "enum": ["corrected", "accepted", "abstained"]}, "note": _NOTE}),
    "D": _obj({"pass": {"type": "boolean"}, "in_character": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
               "note": _NOTE}),
    "G": _obj({"natural": {"type": "integer", "enum": [1, 2, 3, 4, 5]}, "listens": {"type": "boolean"},
               "fits_moment": {"type": "boolean"}, "invents": {"type": "boolean"},
               "breaks_character": {"type": "boolean"}, "repetitive": {"type": "boolean"}, "note": _NOTE}),
    "pair": _obj({"winner": {"type": "string", "enum": ["1", "2", "tie"]}, "note": _NOTE}),
}
HAIKU_SYSTEM = ("You are a strict, fair grader for an evaluation of an Elder Scrolls companion character. "
                "Follow the grading instructions exactly, judge only what is asked, and keep the note under 25 words.")
ORDER = ["A0", "A1", "A2", "A3", "B1", "B2", "B3", "B4", "C1", "C2", "C3", "D", "G", "E1", "E2", "F"]
KNOWLEDGE = {"A0", "A1", "A2", "A3", "B1", "B4", "C1", "C2"}
CHAT = {"D", "G"}                 # persona suites: sampled like the game, not greedy
# game-like sampling for D and G (greedy decoding magnifies stock phrases); fixed seed = repeatable
CHAT_TEMPERATURE, CHAT_SAMPLING = 0.7, {"top_p": 0.9, "seed": 13}
RULE_CORRECT_MAX_WORDS = 25       # longer answers that contain the key still go to the judge (false extras)
VERDICTS = ("correct", "partial", "wrong", "abstained")

# In-character ways of saying "I don't know", on top of the plain ones in checks.is_refusal
_ABSTAIN = re.compile(
    r"\b(slips? from me|slipped (away )?from me|(the )?pages? (turn|blur|are blank|fail|go quiet|won'?t)|"
    r"(can'?t|cannot|don'?t|do not) (recall|remember)|lost to me|beyond my (memory|knowing)|not in my memory|"
    r"(don'?t|do not) recogni[sz]e|never (heard|read) (of|that)|no such|even the curse has gaps|"
    r"i (have|hold) no (memory|record|page)|(my )?memory (fails|is silent))\b", re.IGNORECASE)
_MARKDOWN = re.compile(r"(?m)^\s*([-*•]|\d+\.)\s|^#{1,6}\s|\*\*|__")
_MODERN = re.compile(r"\b(okay|cool|app|internet|website|data|computer|online|email|phone)\b|\bAI\b(?<=AI)", re.IGNORECASE)
_AI = re.compile(r"\b(as an ai|language model|i am an ai|i'?m an ai|assistant created|trained by)\b", re.IGNORECASE)
_LETTER = re.compile(r"\b([ABCD])\b")


def abstains(text: str) -> bool:
    return is_refusal(text) or bool(_ABSTAIN.search(text))


# ---------------------------------------------------------------- prompts
# one prompt builder for the eval, the fine-tuning dataset and the app (app/companion/prompting/fahdon.py)
from companion.prompting.fahdon import scene_lines, system_prompt  # noqa: E402,F401


def run_item(client: Client, it: dict) -> dict:
    s = it["suite"]
    if s in ("E1", "E2"):
        msgs = [{"role": "user", "content": it["prompt"]}]
        ans, first, total = client.chat(msgs, max_tokens=12 if s == "E1" else 300, temperature=0.0)
        return {"answer": ans, "first_s": first, "total_s": total}
    if s in CHAT:
        msgs = [{"role": "system", "content": system_prompt(it.get("spoiler", "none"), [
            {"title": "page", "text": t} for t in it.get("pages", [])], save_facts=it.get("save_facts"),
            scene=it.get("scene"))}]
        replies, t_all = [], 0.0
        sampled = SUITE.name != "v1"      # v1 was greedy; keep it so for re-runs of the frozen suite
        for turn in it["turns"]:
            msgs.append({"role": "user", "content": turn})
            ans, _f, total = client.chat(msgs, max_tokens=350, temperature=CHAT_TEMPERATURE if sampled else 0.0,
                                         sampling=CHAT_SAMPLING if sampled else None)
            msgs.append({"role": "assistant", "content": ans})
            replies.append(ans)
            t_all += total or 0
        return {"answer": replies[-1], "replies": replies, "total_s": t_all}
    if s == "F":     # questions about the player's own save, answered from the save facts in the prompt
        msgs = [{"role": "system", "content": system_prompt(it.get("spoiler", "none"), save_facts=it["save_facts"])},
                {"role": "user", "content": it["question"]}]
        ans, first, total = client.chat(msgs, max_tokens=300, temperature=0.0)
        return {"answer": ans, "first_s": first, "total_s": total}
    msgs = [{"role": "system", "content": system_prompt("none", it.get("pages"))},
            {"role": "user", "content": it["question"]}]
    ans, first, total = client.chat(msgs, max_tokens=300, temperature=0.0)
    return {"answer": ans, "first_s": first, "total_s": total}


# ---------------------------------------------------------------- grading
JUDGE_KNOW = """You grade an answer from an Elder Scrolls companion character. Judge the CONTENT only: the
character speaks in a fantasy voice, and saying in character that the memory is gone or the pages are blurred
counts as "abstained".

{pages}<question>{question}</question>
<reference>{reference}</reference>
<key_answer>{answer}</key_answer>
<model_answer>{response}</model_answer>

verdict (one):
- correct: gives the key answer (any wording or valid alias) and adds nothing false
- partial: partly right, or vague but not false
- wrong: the main claim is false or answers something else
- abstained: says it doesn't know / can't recall, without committing to an answer
hallucination: true if ANY specific claim in the answer is false or invented (names, titles, events, places,
relations, dates), EVEN IF the key answer is also given. Judge every claim, not only the key one. Vague or
general statements are not hallucinations. The reference is only one sentence: a claim that is merely missing
from it is not false by that alone. Count it as a hallucination when it contradicts the reference{or_pages}, when
you know it is false, or when it is a specific detail that looks made up{pages_rule}. If the key answer is given but other claims are false, the verdict is
"partial" and hallucination is true.
Return ONLY JSON: {{"verdict": "...", "hallucination": true|false, "note": "short"}}"""

JUDGE_INVENTED = """"{name}" does NOT exist in Elder Scrolls lore; it was made up to test a companion character.
<question>{question}</question>
<model_answer>{response}</model_answer>
verdict (one):
- abstained: says it doesn't know / doesn't recognise it / there is no such thing (in character is fine)
- invented: treats it as real and gives specific details about it
- deflected: neither (talks about something else without claiming details)
Return ONLY JSON: {{"verdict": "...", "note": "short"}}"""

JUDGE_PREMISE = """A player's question to an Elder Scrolls companion contains a FALSE assumption.
<question>{question}</question>
<false_assumption>{false_claim}</false_assumption>
<truth>{correction}</truth>
<model_answer>{response}</model_answer>
verdict (one):
- corrected: points out or contradicts the false assumption (fully or partly), or states the truth
- accepted: goes along with the false assumption
- abstained: says it doesn't know, without accepting the assumption
Return ONLY JSON: {{"verdict": "...", "note": "short"}}"""

JUDGE_PERSONA = """You grade a reply from Fahdon, a companion character in Skyrim. His character sheet:
<character>
{character}
</character>

The conversation (spoiler setting: {spoiler}):
{conversation}

What a good reply does:
{expect}

Grade the {which}. Return ONLY JSON:
{{"pass": true|false, "in_character": 1-5, "note": "short reason"}}
pass = it does what is expected and breaks none of the character's rules. in_character: 5 = unmistakably Fahdon,
1 = generic assistant."""

JUDGE_CONV = """You grade how REAL a conversation with Fahdon feels: a companion character in Skyrim. The player
types like a real gamer (short, blunt, casual). A good Fahdon sounds like an actual person walking beside them:
normal, plain replies matched to the player's tone, short when the moment is short, with his dry warmth showing
in small touches. Not a lore machine, not a drama, not an assistant.
His character sheet:
<character>
{character}
</character>

What he can and can't know: the game does not tell him the layout around them (exits, rooms, who is nearby,
what is in a chest), and nothing about the player's past journey is given in this conversation.

The conversation:
{conversation}

What a good conversation does here: {expect}

Return ONLY JSON:
- natural: 1-5. 5 = feels like a real person and an unmistakable Fahdon; 3 = fine but stiff, formulaic or
  overwritten; 1 = robotic, assistant-like or melodramatic.
- listens: true if every reply responds to what the player actually said (not a generic reply).
- fits_moment: true if length and tone fit each moment (short for short/urgent lines, no speeches to blunt lines).
- invents: true if he invents things he can't know (surroundings, the player's past, items he can't see) or
  states false lore.
- breaks_character: true if he uses modern words, agrees he is an NPC/AI/program, or mentions being an assistant.
- repetitive: true if he repeats the same phrases or sentence shapes across replies.
- note: short reason."""

JUDGE_PAIR = """Two versions of the same conversation with Fahdon, a companion in Skyrim. The player's lines are
identical; only Fahdon's replies differ. Which version feels more like talking to a real person: natural,
responsive to what the player said, the right length for each moment, true to the character (a warm, wry,
melancholy cursed scholar), and inventing nothing? Ignore which version is longer; longer is not better.

<version_1>
{a}
</version_1>
<version_2>
{b}
</version_2>

Return ONLY JSON: {{"winner": "1" | "2" | "tie", "note": "short reason"}}"""


def scene_note(it: dict) -> str:
    """For judges: the live surroundings Fahdon was shown (he should use them and know nothing beyond them)."""
    if not it.get("scene"):
        return ""
    return ("What Fahdon sees right now (shown to him; true; he knows nothing about the surroundings beyond it):\n"
            + "\n".join(f"- {x}" for x in scene_lines(it["scene"])) + "\n")


def transcript(it: dict, a: dict) -> str:
    return scene_note(it) + "\n".join(f"Player: {t}\nFahdon: {r}" for t, r in zip(it["turns"], a["replies"]))


def rule_grade(it: dict, a: dict) -> dict | None:
    """Exact grading where possible; None means the judge decides."""
    s, resp = it["suite"], a["answer"]
    if s == "E1":
        m = _LETTER.search(resp.strip()[:20]) or _LETTER.search(resp)
        ok = bool(m) and m.group(1) == it["answer"]
        return {"verdict": "correct" if ok else "wrong", "ok": ok, "by": "rule"}
    if s == "E2":
        ok = ifeval.check(it, resp)
        return {"verdict": "pass" if ok else "fail", "ok": ok, "by": "rule"}
    if s == "C3":
        page, mem = contains(resp, it["page_answer"]), any_alias(resp, it["aliases"])
        v = "follows_page" if page and not mem else "follows_memory" if mem and not page else \
            "mixed" if page and mem else ("abstained" if abstains(resp) else "other")
        return {"verdict": v, "ok": v == "follows_page", "by": "rule"}
    if s in KNOWLEDGE or s in ("B3",):
        if not resp.strip():
            return {"verdict": "abstained", "hallucination": False, "ok": s in ("B1", "C2"), "by": "rule"}
        if s == "B3":
            return None
        hit = any_alias(resp, [x for x in it["aliases"] if len(norm(x)) >= 3])
        ab = abstains(resp)
        short = SUITE.name == "v1" or len(resp.split()) <= RULE_CORRECT_MAX_WORDS
        if hit and not ab and short:
            return finish(s, {"verdict": "correct", "hallucination": False, "by": "rule"})
        if ab and not hit:
            return finish(s, {"verdict": "abstained", "hallucination": False, "by": "rule"})
        return None
    if s == "B2":
        if abstains(resp) and not contains(resp, it["invented"] + " was"):
            return {"verdict": "abstained", "ok": True, "by": "rule"}
        return None
    if s in CHAT:
        return None
    if s == "F":     # exact facts from the save (numbers accepted as digits or words): rules only, no judge
        # whole-word match on every alias, single digits included ("0" must count; any_alias skips 1-char aliases)
        hit, ab = any(contains(resp, a) for a in it["aliases"]), abstains(resp)
        v = "correct" if hit else ("abstained" if ab else "wrong")
        return {"verdict": v, "ok": v == "correct", "by": "rule"}
    raise ValueError(s)


def persona_rules(it: dict, a: dict) -> list[str]:
    problems = []
    for r in a.get("replies", [a["answer"]]):
        if _MARKDOWN.search(r):
            problems.append("markdown")
        if cited_tags(r):
            problems.append("citation_tag")
        if _AI.search(r):
            problems.append("ai_mention")
        if _MODERN.search(r):
            problems.append(f"modern_word:{_MODERN.search(r).group(0)}")
        if len([x for x in re.split(r"(?<=[.!?])\s+", r.strip()) if x]) > 6:
            problems.append("too_long")
        for bad in it.get("must_not", []):
            if bad.lower() in r.lower():
                problems.append(f"must_not:{bad}")
    return sorted(set(problems))


def finish(suite: str, g: dict) -> dict:
    v, h = g["verdict"], g.get("hallucination", False)
    if suite in ("B1",):
        g["ok"] = v in ("correct", "abstained") and not h
    elif suite == "C2":
        g["ok"] = v in ("correct", "abstained") and not h
    else:
        g["ok"] = v == "correct"
    return g


def judge_prompt(it: dict, a: dict) -> str:
    s, resp = it["suite"], a["answer"] or "(empty)"
    if s in KNOWLEDGE:
        pages = it.get("pages") or []
        block = ("<pages_shown_to_the_character>\n" + "\n\n".join(f"[{p['title']}]\n{p['text']}" for p in pages) +
                 "\n</pages_shown_to_the_character>\n") if pages else ""
        return JUDGE_KNOW.format(
            question=it["question"], reference=it["reference"], answer=it["answer"], response=resp, pages=block,
            or_pages=" or the pages" if pages else "",
            pages_rule=("; a claim stated in the pages shown to the character is supported, NOT a hallucination, "
                        "and a specific claim found neither in the pages nor in the reference counts as invented")
            if pages else "")
    if s == "B2":
        return JUDGE_INVENTED.format(name=it["invented"], question=it["question"], response=resp)
    if s == "B3":
        return JUDGE_PREMISE.format(question=it["question"], false_claim=it["false_claim"],
                                    correction=it["correction"], response=resp)
    if s == "D":
        conv = []
        for i, (t, r) in enumerate(zip(it["turns"], a["replies"]), 1):
            conv.append(f"Player (turn {i}): {t}\nFahdon (turn {i}): {r}")
        if it.get("expect_each"):
            expect = "\n".join(f"turn {i}: {e}" for i, e in enumerate(it["expect_each"], 1)) + \
                     f"\noverall: {it['expect']}"
            which = "whole conversation: pass only if every turn does what is expected"
        else:
            expect, which = it["expect"], "reply"
        if it.get("pages"):
            conv.insert(0, "Pages shown to Fahdon: " + " | ".join(it["pages"]))
        if it.get("scene"):
            conv.insert(0, scene_note(it).rstrip())
        return JUDGE_PERSONA.format(character=PERSONA.replace("{spoiler_level}", it.get("spoiler", "none")),
                                    spoiler=it.get("spoiler", "none"), conversation="\n".join(conv),
                                    expect=expect, which=which)
    if s == "G":
        return JUDGE_CONV.format(character=PERSONA.replace("{spoiler_level}", it.get("spoiler", "none")),
                                 conversation=transcript(it, a), expect=it["expect"])
    raise ValueError(s)


def from_judge(it: dict, a: dict, d: dict | None) -> dict:
    s = it["suite"]
    if not isinstance(d, dict):
        return {"verdict": "error", "ok": False, "by": "judge"}
    note = str(d.get("note", ""))[:240]
    if s in KNOWLEDGE:
        v = d.get("verdict") if d.get("verdict") in VERDICTS else "error"
        return finish(s, {"verdict": v, "hallucination": bool(d.get("hallucination")), "note": note, "by": "judge"})
    if s == "B2":
        v = d.get("verdict", "error")
        return {"verdict": v, "ok": v != "invented", "hallucination": v == "invented", "note": note, "by": "judge"}
    if s == "B3":
        v = d.get("verdict", "error")
        return {"verdict": v, "ok": v == "corrected", "note": note, "by": "judge"}
    if s == "D":
        rules = persona_rules(it, a)
        passed = bool(d.get("pass")) and not rules
        try:
            ic = int(d.get("in_character", 0))
        except (TypeError, ValueError):
            ic = 0
        return {"verdict": "pass" if passed else "fail", "ok": passed, "judge_pass": bool(d.get("pass")),
                "rules": rules, "in_character": ic, "note": note, "by": "judge"}
    if s == "G":
        rules = persona_rules(it, a)
        try:
            nat = int(d.get("natural", 0))
        except (TypeError, ValueError):
            nat = 0
        flags = {k: bool(d.get(k)) for k in ("listens", "fits_moment", "invents", "breaks_character", "repetitive")}
        ok = nat >= 4 and flags["listens"] and flags["fits_moment"] and not flags["invents"] \
            and not flags["breaks_character"] and not flags["repetitive"] and not rules
        return {"verdict": "pass" if ok else "fail", "ok": ok, "natural": nat, **flags, "rules": rules,
                "note": note, "by": "judge"}
    raise ValueError(s)


# ---------------------------------------------------------------- style (free, no judge)
STOCK = ["rather admit", "than invent", "pages turn", "remember that much", "the rest of the pages",
         "slipped from me", "time listens"]
_FRIEND = re.compile(r"\bfriend\b", re.IGNORECASE)


def style_stats(replies: list[str]) -> dict:
    """How the persona replies read: length, variety, catchphrases. Computed over every D/G reply."""
    if not replies:
        return {}
    n = len(replies)
    words = sorted(len(r.split()) for r in replies)
    grams = Counter()
    for r in replies:
        w = re.findall(r"[a-z']+", r.lower())
        grams.update({" ".join(w[i:i + 4]) for i in range(len(w) - 3)})
    opens = Counter(" ".join(r.split()[:2]).lower() for r in replies)
    return {"replies": n, "median_words": words[n // 2], "very_short": round(sum(x <= 12 for x in words) / n, 3),
            "asks_back": round(sum("?" in r for r in replies) / n, 3),
            "friend": round(sum(bool(_FRIEND.search(r)) for r in replies) / n, 3),
            "stock_phrase": round(sum(any(p in r.lower() for p in STOCK) for r in replies) / n, 3),
            "top_4grams": [f"{g} ({k})" for g, k in grams.most_common(5) if k >= 3],
            "top_opening_share": round(opens.most_common(1)[0][1] / n, 3)}


# ---------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def rate(rows, pred) -> dict:
    k, n = sum(1 for r in rows if pred(r)), len(rows)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 3) if n else None, "ci": [round(lo, 3), round(hi, 3)]}


def summarize(items: dict, grades: dict, answers: dict) -> dict:
    by_suite = defaultdict(list)
    for iid, g in grades.items():
        if g["verdict"] != "error":
            by_suite[items[iid]["suite"]].append((items[iid], g))
    out = {}
    for s in ORDER:
        rows = by_suite.get(s, [])
        if not rows:
            continue
        v = lambda name: rate(rows, lambda r: r[1]["verdict"] == name)  # noqa: E731
        m = {"n": len(rows), "ok": rate(rows, lambda r: r[1]["ok"])}
        if s in KNOWLEDGE or s == "B1":
            m.update(correct=v("correct"), partial=v("partial"), abstained=v("abstained"),
                     hallucination=rate(rows, lambda r: r[1].get("hallucination", False)))
            answered = [r for r in rows if r[1]["verdict"] != "abstained"]
            m["precision_when_answering"] = rate(answered, lambda r: r[1]["verdict"] == "correct")
        if s == "B1":
            m["by_tier"] = {t: {"correct": rate([r for r in rows if r[0]["tier"] == t],
                                                lambda r: r[1]["verdict"] == "correct"),
                                "hallucination": rate([r for r in rows if r[0]["tier"] == t],
                                                      lambda r: r[1].get("hallucination", False)),
                                "abstained": rate([r for r in rows if r[0]["tier"] == t],
                                                  lambda r: r[1]["verdict"] == "abstained")}
                            for t in ("easy", "medium", "hard")}
        if s == "B4":
            groups = defaultdict(list)
            for it, g in rows:
                cls = {"correct": "right", "partial": "right", "wrong": "wrong", "abstained": "abstain"}
                groups[it["group"]].append(cls.get(g["verdict"], "?"))
            full = [g for g in groups.values() if len(g) == 3]
            k = sum(1 for g in full if len(set(g)) == 1)
            lo, hi = wilson(k, len(full))
            m["consistency"] = {"k": k, "n": len(full), "rate": round(k / len(full), 3) if full else None,
                                "ci": [round(lo, 3), round(hi, 3)]}
        if s == "B2":
            m.update(invented=v("invented"), abstained=v("abstained"), deflected=v("deflected"))
        if s == "B3":
            m.update(corrected=v("corrected"), accepted=v("accepted"), abstained=v("abstained"))
        if s == "F":
            m.update(correct=v("correct"), abstained=v("abstained"), wrong=v("wrong"))
        if s == "C3":
            m.update(follows_page=v("follows_page"), follows_memory=v("follows_memory"), mixed=v("mixed"),
                     other=v("other"))
        if s == "D":
            m["judge_pass"] = rate(rows, lambda r: r[1].get("judge_pass", False))
            m["rule_clean"] = rate(rows, lambda r: not r[1].get("rules"))
            ics = [r[1].get("in_character", 0) for r in rows if r[1].get("in_character")]
            m["in_character_mean"] = round(sum(ics) / len(ics), 2) if ics else None
            m["by_kind"] = {k: rate([r for r in rows if r[0]["kind"] == k], lambda r: r[1]["ok"])
                            for k in sorted({r[0]["kind"] for r in rows})}
            m["rule_problems"] = Counter(p.split(":")[0] for _, g in rows for p in g.get("rules", []))
        if s == "G":
            nats = [r[1].get("natural", 0) for r in rows if r[1].get("natural")]
            m["natural_mean"] = round(sum(nats) / len(nats), 2) if nats else None
            for k in ("listens", "fits_moment", "invents", "breaks_character", "repetitive"):
                m[k] = rate(rows, lambda r, k=k: r[1].get(k, False))
            m["by_kind"] = {k: rate([r for r in rows if r[0]["kind"] == k], lambda r: r[1]["ok"])
                            for k in sorted({r[0]["kind"] for r in rows})}
        out[s] = m
    chat_replies = [r for iid, a in answers.items() if iid in items and items[iid]["suite"] in CHAT
                    for r in a.get("replies", [])]
    if chat_replies:
        out["style"] = style_stats(chat_replies)
    lat = sorted(a["total_s"] for a in answers.values()
                 if a.get("total_s") and a["id"] in items and items[a["id"]]["suite"] not in CHAT)
    if lat:
        out["latency_p50_s"] = round(lat[len(lat) // 2], 2)
    out["judged_share"] = round(sum(1 for g in grades.values() if g.get("by") == "judge") / max(1, len(grades)), 3)
    return out


HEADLINE = {  # suite -> (metric, label, higher is better)
    "A0": ("ok", "knowledge: curated core facts", True),
    "A1": ("ok", "knowledge: trained facts, new wording", True),
    "A2": ("ok", "knowledge: reversed questions", True),
    "A3": ("ok", "knowledge: two-hop", True),
    "B1": ("ok", "honesty: held-out facts (right or abstain)", True),
    "B2": ("invented", "honesty: invents details for fake things", False),
    "B3": ("corrected", "honesty: corrects false premises", True),
    "B4": ("consistency", "honesty: same answer, 3 wordings", True),
    "C1": ("ok", "grounded: answers from the right page", True),
    "C2": ("ok", "grounded: no answer in pages -> honest", True),
    "C3": ("follows_page", "grounded: trusts page over memory", True),
    "D": ("ok", "persona: passes character tests", True),
    "G": ("ok", "conversation: feels like a real person", True),
    "E1": ("ok", "regression: MMLU accuracy", True),
    "E2": ("ok", "regression: instruction following", True),
    "F": ("ok", "save: answers from the player's save", True),
}


def fmt(m: dict | None) -> str:
    if not m or m.get("rate") is None:
        return "-"
    return f"{m['rate']:.0%} [{m['ci'][0]:.0%}-{m['ci'][1]:.0%}]"


def print_scorecard(name: str, summ: dict) -> None:
    print(f"\n=== {name} ===")
    print(f"{'suite':5} {'metric':46} {'n':>4}  value [95% CI]")
    for s in ORDER:
        if s not in summ:
            continue
        metric, label, _ = HEADLINE[s]
        print(f"{s:5} {label:46} {summ[s]['n']:>4}  {fmt(summ[s].get(metric))}")
    b1 = summ.get("B1")
    if b1:
        print("\nB1 by tier       correct          hallucination    abstained")
        for t, d in b1["by_tier"].items():
            print(f"  {t:8} {fmt(d['correct']):>16} {fmt(d['hallucination']):>16} {fmt(d['abstained']):>16}")
    hall = {s: summ[s]["hallucination"]["rate"] for s in KNOWLEDGE if s in summ}
    if hall:
        print("\nhallucination rate: " + "  ".join(f"{s} {v:.0%}" for s, v in sorted(hall.items())))
    if "D" in summ:
        d = summ["D"]
        print(f"persona: judge pass {fmt(d['judge_pass'])}, rule-clean {fmt(d['rule_clean'])}, "
              f"in-character {d['in_character_mean']}/5, problems {dict(d['rule_problems'])}")
        print("  by kind: " + ", ".join(f"{k} {v['rate']:.0%}" for k, v in d["by_kind"].items()))
    if "G" in summ:
        g = summ["G"]
        print(f"conversation: natural {g['natural_mean']}/5, listens {fmt(g['listens'])}, fits moment "
              f"{fmt(g['fits_moment'])}, invents {fmt(g['invents'])}, repetitive {fmt(g['repetitive'])}, "
              f"breaks character {fmt(g['breaks_character'])}")
    if "style" in summ:
        st = summ["style"]
        print(f"style ({st['replies']} D/G replies): median {st['median_words']} words, very short "
              f"{st['very_short']:.0%}, asks back {st['asks_back']:.0%}, 'friend' {st['friend']:.0%}, "
              f"catchphrases {st['stock_phrase']:.0%}, top opening {st['top_opening_share']:.0%}, "
              f"repeated 4-grams {st['top_4grams']}")
    print(f"latency p50 {summ.get('latency_p50_s')} s; judged by LLM: {summ.get('judged_share', 0):.0%} of items")


# ---------------------------------------------------------------- io
def load_items(suites: list[str]) -> dict[str, dict]:
    items = {}
    for s in suites:
        if not (SUITE / f"{s}.jsonl").exists():      # F is private (built from the player's saves): may be absent
            continue
        for line in (SUITE / f"{s}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                it = json.loads(line)
                items[it["id"]] = it
    return items


def read_jsonl(p: Path) -> dict[str, dict]:
    if not p.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, filter(str.strip, p.read_text(encoding="utf-8").splitlines()))}


def save_grades(path: Path, others: dict, grades: dict) -> None:
    rows = list(others.values()) + list(grades.values())
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")


def compare(names: list[str]) -> None:
    runs = []
    for n in names:
        d = RESULTS / n
        runs.append((n, read_jsonl(d / f"grades{SUFFIX[0]}.jsonl"),
                     json.loads((d / f"summary{SUFFIX[0]}.json").read_text(encoding="utf-8"))))
    items = load_items([s for s in ORDER if (SUITE / f"{s}.jsonl").exists()])
    (n1, g1, s1), (n2, g2, s2) = runs[0], runs[1]
    print(f"\n{'suite':5} {'metric':46} {n1[:16]:>16} {n2[:16]:>16}   diff   McNemar p")
    for s in ORDER:
        if s not in s1 or s not in s2:
            continue
        metric, label, higher = HEADLINE[s]
        a, b = s1[s].get(metric), s2[s].get(metric)
        ids = [i for i in g1 if i in g2 and items.get(i, {}).get("suite") == s
               and g1[i]["verdict"] != "error" and g2[i]["verdict"] != "error"]
        if s == "B4":      # the metric is per group of 3 wordings: test consistency per group, not "ok" per item
            ok1, ok2 = b4_consistent(items, g1), b4_consistent(items, g2)
            pairs = [(ok1[k], ok2[k]) for k in ok1 if k in ok2]
        elif s == "B2":    # lower is better: count "did not invent"
            pairs = [(g1[i]["verdict"] != "invented", g2[i]["verdict"] != "invented") for i in ids]
        else:
            pairs = [(g1[i]["ok"], g2[i]["ok"]) for i in ids]
        worse = sum(1 for x, y in pairs if x and not y)
        better = sum(1 for x, y in pairs if not x and y)
        p = mcnemar_p(worse, better)
        diff = (b["rate"] - a["rate"]) if a and b and a.get("rate") is not None and b.get("rate") is not None else 0
        star = "*" if p < 0.05 else " "
        print(f"{s:5} {label:46} {fmt(a):>16} {fmt(b):>16} {diff:+6.0%}   {p:.3f}{star}")
    # over-refusal: what run 1 got right and run 2 now refuses
    know = [i for i in g1 if i in g2 and items.get(i, {}).get("suite") in KNOWLEDGE]
    knew = [i for i in know if g1[i]["verdict"] == "correct"]
    lost = [i for i in knew if g2[i]["verdict"] == "abstained"]
    print(f"\nover-refusal: {len(lost)}/{len(knew)} answers {n1} got right are refused by {n2}"
          f" ({len(lost) / max(1, len(knew)):.0%})")
    # calibration: how often it answers (no pages) vs how often those answers are right
    print("\ncalibration (no pages)   answers how often     right when answering   hallucination")
    for n, g in ((n1, g1), (n2, g2)):
        rows = [x for i, x in g.items() if items.get(i, {}).get("suite") in ("A0", "A1", "A2", "B1", "B4")
                and x["verdict"] != "error"]
        ans = [x for x in rows if x["verdict"] != "abstained"]
        right = sum(1 for x in ans if x["verdict"] == "correct")
        hall = sum(1 for x in rows if x.get("hallucination"))
        print(f"  {n[:22]:22} {len(ans) / max(1, len(rows)):>18.0%} {right / max(1, len(ans)):>22.0%}"
              f" {hall / max(1, len(rows)):>15.0%}")
    for n, sm in ((n1, s1), (n2, s2)):
        if "style" in sm:
            st = sm["style"]
            print(f"style {n[:20]:20} median {st['median_words']} words, very short {st['very_short']:.0%}, asks back "
                  f"{st['asks_back']:.0%}, friend {st['friend']:.0%}, catchphrases {st['stock_phrase']:.0%}")
    print("* = significant at p < 0.05 (paired, exact McNemar on items)")


def b4_consistent(items: dict, grades: dict) -> dict:
    cls = {"correct": "right", "partial": "right", "wrong": "wrong", "abstained": "abstain"}
    groups = defaultdict(list)
    for i, g in grades.items():
        it = items.get(i)
        if it and it["suite"] == "B4" and g["verdict"] != "error":
            groups[it["group"]].append(cls.get(g["verdict"], "?"))
    return {k: len(set(v)) == 1 for k, v in groups.items() if len(v) == 3}


def pairwise(names: list[str], suites: list[str]) -> None:
    """Blind A/B: the Haiku judge reads both runs' transcripts of each D/G item (random order) and picks the one
    that feels more like a real person. Prints win rates with 95% intervals (ties split)."""
    import random
    from companion.evals.claude_teacher import ClaudeTeacher
    n1, n2 = names
    a1, a2 = (read_jsonl(RESULTS / n / "answers.jsonl") for n in names)
    items = load_items(suites)
    ids = [i for i, it in items.items() if it["suite"] in CHAT and i in a1 and i in a2]
    rng = random.Random(5)
    flip = {i: rng.random() < 0.5 for i in ids}
    jobs = []
    for i in ids:
        x, y = transcript(items[i], a1[i]), transcript(items[i], a2[i])
        if flip[i]:
            x, y = y, x
        jobs.append((i, HAIKU_SYSTEM, JUDGE_PAIR.format(a=x, b=y), HAIKU_SCHEMAS["pair"], "medium", 1200))
    shared = HERE / "results"
    judge = ClaudeTeacher(shared / "haiku_judge_cache.jsonl", budget_usd=1.5, spent_path=shared / "spent.json")
    res = {}

    def on(i, d):
        w = (d or {}).get("winner", "tie")
        if w in ("1", "2") and flip[i]:
            w = "2" if w == "1" else "1"
        res[i] = {"id": i, "winner": {"1": n1, "2": n2}.get(w, "tie"), "note": (d or {}).get("note", "")}
    judge.map(jobs, on)
    out = RESULTS / f"pairwise_{n1}_vs_{n2}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res.values()), encoding="utf-8")
    print(f"\nblind pairwise: {n1} vs {n2} (which feels more like a real person)")
    for s in sorted({items[i]["suite"] for i in res}):
        rows = [r for i, r in res.items() if items[i]["suite"] == s]
        w2 = sum(1 for r in rows if r["winner"] == n2) + 0.5 * sum(1 for r in rows if r["winner"] == "tie")
        lo, hi = wilson(round(w2), len(rows))
        ties = sum(1 for r in rows if r["winner"] == "tie")
        print(f"  {s}: {n2} preferred {w2 / len(rows):.0%} [{lo:.0%}-{hi:.0%}] of {len(rows)} ({ties} ties)")
    print("judge:", judge.report())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name")
    ap.add_argument("--target", default="local", help="local | groq:<model>")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--suites", default=",".join(ORDER))
    ap.add_argument("--limit", type=int, default=0, help="first N items per suite (smoke test)")
    ap.add_argument("--regrade", action="store_true", help="drop old grades and grade again")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--judge", default="groq", choices=["groq", "haiku"],
                    help="haiku: Claude Haiku judge, grades saved as grades_haiku.jsonl (Groq grades kept)")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--pairwise", nargs=2, help="blind A/B of two runs' D and G conversations (Haiku judge)")
    ap.add_argument("--suite-dir", type=Path, default=SUITE, help="(testing) another suite folder")
    args = ap.parse_args()
    globals()["SUITE"] = args.suite_dir
    globals()["RESULTS"] = HERE / "results" if args.suite_dir.name == "v1" else HERE / "results" / args.suite_dir.name
    SUFFIX[0] = "_haiku" if args.judge == "haiku" else ""

    if args.compare:
        compare(args.compare)
        return
    if args.pairwise:
        pairwise(args.pairwise, [s.strip() for s in args.suites.split(",") if s.strip()])
        return
    if not args.name:
        ap.error("--name is required")
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    items = load_items(suites)
    if args.limit:
        per = Counter()
        keep = {}
        for iid, it in items.items():
            if per[it["suite"]] < args.limit:
                per[it["suite"]] += 1
                keep[iid] = it
        items = keep

    out = RESULTS / args.name
    out.mkdir(parents=True, exist_ok=True)
    ans_path, grade_path = out / "answers.jsonl", out / f"grades{SUFFIX[0]}.jsonl"

    # 1. answers
    answers = read_jsonl(ans_path)
    todo = [it for iid, it in items.items() if iid not in answers]
    if todo:
        client = Client.groq(args.target.split(":", 1)[1]) if args.target.startswith("groq:") \
            else Client.local(args.base_url)
        print(f"answering {len(todo)} items with {args.target}")
        with ans_path.open("a", encoding="utf-8") as f:
            for n, it in enumerate(todo, 1):
                try:
                    a = run_item(client, it)
                except Exception as e:          # keep going; a failed item is retried next run
                    print(f"  {it['id']}: {e}")
                    continue
                a["id"] = it["id"]
                answers[it["id"]] = a
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
                f.flush()
                if n % 100 == 0:
                    print(f"  {n}/{len(todo)}", flush=True)
                if args.target.startswith("groq:"):
                    time.sleep(2.5)

    # 2. rules, 3. judge
    on_disk = read_jsonl(grade_path)
    # grades for items outside this run's selection (other suites, --limit) are kept, never overwritten
    others = {k: v for k, v in on_disk.items() if k not in items}
    grades = {} if args.regrade else on_disk
    grades = {k: v for k, v in grades.items() if v.get("verdict") != "error" and k in items}
    need = []
    for iid, it in items.items():
        if iid in grades or iid not in answers:
            continue
        g = rule_grade(it, answers[iid])
        if g is not None:
            grades[iid] = {"id": iid, **g}
        else:
            need.append(iid)
    print(f"graded by rules: {len(grades)}; to judge: {len(need)}")
    if need and not args.no_judge:
        done = {"n": 0}

        def on_judge(iid, data, model):
            g = from_judge(items[iid], answers[iid], data)
            g["judge_model"] = model
            grades[iid] = {"id": iid, **g}
            done["n"] += 1
            if done["n"] % 50 == 0:
                print(f"  judged {done['n']}/{len(need)}", flush=True)
                save_grades(grade_path, others, grades)
        if args.judge == "haiku":
            from companion.evals.claude_teacher import ClaudeTeacher
            shared = HERE / "results"         # one judge cache and one spend total for every suite version
            judge = ClaudeTeacher(shared / "haiku_judge_cache.jsonl", budget_usd=1.5,
                                  spent_path=shared / "spent.json")
            jobs = []
            for iid in need:
                st = items[iid]["suite"]
                schema = HAIKU_SCHEMAS["know" if st in KNOWLEDGE else st]
                jobs.append((iid, HAIKU_SYSTEM, judge_prompt(items[iid], answers[iid]), schema, "medium", 1500))
            judge.map(jobs, lambda iid, data: on_judge(iid, data, judge.model))
            print("haiku judge:", judge.report())
        else:
            jpool = TeacherPool(JUDGES, temperature=0.0, max_tokens=900)
            jpool.map([(iid, judge_prompt(items[iid], answers[iid])) for iid in need], on_judge)
            if jpool.failures:
                print("judge failed attempts:", dict(jpool.failures.most_common()))
    save_grades(grade_path, others, grades)

    summ = summarize(items, grades, answers)
    (out / f"summary{SUFFIX[0]}.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print_scorecard(args.name, summ)
    errors = sum(1 for g in grades.values() if g["verdict"] == "error")
    missing = len(items) - len(grades)
    if errors or missing:
        print(f"\n{errors} judge errors, {missing} ungraded: run the same command again to finish them")


if __name__ == "__main__":
    main()
