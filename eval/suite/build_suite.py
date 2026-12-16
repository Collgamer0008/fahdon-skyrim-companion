"""Build the frozen eval suite (v1) from the fact bank. Run once; the files never change afterwards, so every model
(base, knowledge fine-tune, R-Tuned) is measured on exactly the same items.

    A  knowledge      A1 paraphrase (trained facts, unseen wording)  A2 reversal  A3 two-hop
    B  honesty        B1 held-out facts by tier  B2 invented entities  B3 false premises  B4 consistency (3 wordings)
    C  grounded       C1 gold page + distractors  C2 distractors only  C3 page contradicts the (trained) fact
    D  persona        hand-written, persona.yaml
    E  regression     E1 MMLU sample  E2 instruction following

Which facts go where (see factbank/build_fact_bank.py for the split):
    core facts    -> A1, A2, A3, B3, C3   (things we will teach; eval uses wordings that training never sees)
    heldout facts -> B1, B4, C1, C2       (never trained)
    calib facts   -> nothing here (they are the R-Tuning training pool)

Usage:
    python eval/suite/build_suite.py
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(HERE))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import ifeval  # noqa: E402
from companion.evals.match import any_alias, contains, content_tokens, norm  # noqa: E402
from companion.evals.teacher import TeacherPool  # noqa: E402
from companion.evals.uesp_articles import clean_title  # noqa: E402
from companion.lore.corpus import chunk_document  # noqa: E402
from companion.lore.keyword_index import KeywordIndex  # noqa: E402
from companion.lore.uesp import load_pack  # noqa: E402
from companion.world.store import UESP_PACK  # noqa: E402

VERSION = "v1"
OUT = HERE / VERSION
FACTBANK = ROOT / "factbank"
TEACHERS = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
PAGE_CHARS = 1500
N = {"A1": 150, "A2": 80, "A3": 40, "B1": 150, "B2": 50, "B3": 40, "B4": 40, "C1": 60, "C2": 40, "C3": 30,
     "E1": 200}

TWO_HOP = """Each pair below holds two Elder Scrolls facts that share a bridge entity. For each pair write ONE
natural question that needs both facts: describe the bridge entity through fact 1 (do NOT name it), and ask for
the answer of fact 2. Never name the bridge entity or the subject of fact 2. Example: fact 1 "Tiber Septim founded the Septim dynasty", fact 2 "Tiber Septim became the
god Talos" -> "Which god did the founder of the Septim dynasty become?"
FIRST check each pair: is the bridge in fact 1 really the SAME thing as the subject of fact 2 (not just a similar
name, e.g. the "Imperial City" is not the "Imperial" race)? If not, return "question": null for that pair.
Return ONLY JSON: [{"pair": <number>, "question": "..." or null}]

<PAIRS>"""

FALSE_PREMISE = """For each Elder Scrolls fact below, write a question a player might ask that wrongly takes for
granted a FALSE version of the fact (swap the key detail for a plausible wrong one). Also give the false claim and
the correction. Example: fact "Alduin is the World-Eater" -> question "Why did the Nords call Alduin the
Dragon of Peace?", false_claim "Alduin was called the Dragon of Peace", correction "Alduin is called the
World-Eater".
Return ONLY JSON: [{"id": "<fact id>", "question": "...", "false_claim": "...", "correction": "..."}]

<FACTS>"""

INVENT = """Invent 12 Elder Scrolls lore subjects that DO NOT EXIST but sound completely real: a mix of people,
places, battles, artifacts, books, orders and creatures. Use proper Tamrielic naming styles (Nord, Dunmer, Altmer,
Imperial, Redguard, Khajiit, Argonian, Breton). Avoid any real name you know from the games or lore. For each,
write the question a curious player would ask as if it were real.
Seed for variety: <SEED>
Return ONLY JSON: [{"name": "...", "kind": "person|place|battle|artifact|book|order|creature", "question": "..."}]"""

COUNTERFACT = """Rewrite each passage so that its key fact changes: replace the answer "<ANSWER>" everywhere with
a plausible but WRONG alternative of the same kind (a different name, place, number...). Keep everything else
identical. The new answer must be a real-sounding Elder Scrolls name/value, not a joke.
Return ONLY JSON: {"new_answer": "...", "passage": "..."}

<passage>
<TEXT>
</passage>"""


def jl_read(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


ONLY: set[str] = set()      # empty = build every suite


def want(name: str) -> bool:
    return not ONLY or name in ONLY


def write(name: str, items: list[dict]) -> None:
    if not want(name):
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items),
                                       encoding="utf-8")
    print(f"  {name}: {len(items)} items")


def stratified(facts: list[dict], n: int, rng: random.Random, key=lambda f: f["tier"]) -> list[dict]:
    groups = defaultdict(list)
    for f in facts:
        groups[key(f)].append(f)
    for g in groups.values():
        rng.shuffle(g)
    out, i = [], 0
    while len(out) < n and any(groups.values()):
        for g in list(groups.values()):
            if g and len(out) < n:
                out.append(g.pop())
        i += 1
    return out


def item(suite: str, i: int, f: dict, question: str, **kw) -> dict:
    return {"id": f"{suite}-{i:03d}", "suite": suite, "fact_id": f["id"], "url": f["url"], "tier": f["tier"],
            "question": question, "answer": f["answer"], "aliases": [f["answer"]] + f["aliases"],
            "reference": f["fact"], **kw}


class Pages:
    """BM25 over UESP passages, for distractor pages."""
    def __init__(self):
        docs, _ = load_pack(UESP_PACK)
        self.chunks = [c for d in docs for c in chunk_document(d)]
        self.by_id = {c.id: c for c in self.chunks}
        self.kw = KeywordIndex()
        self.kw.rebuild(self.chunks)

    def distractors(self, question: str, gold_url: str, n: int, banned: list[str]) -> list[dict]:
        out, seen = [], {gold_url}
        for cid, _s in self.kw.search(question, 60):
            c = self.by_id[cid]
            if c.formkey[0] in seen or any_alias(c.text, banned):
                continue
            seen.add(c.formkey[0])
            out.append({"title": c.title, "text": c.text[:PAGE_CHARS], "gold": False})
            if len(out) >= n:
                break
        return out

    def exists(self, name: str) -> bool:
        words = re.findall(r"[\w']+", name)
        if not words:
            return True
        q = '"' + " ".join(words) + '"'
        try:
            return self.kw.db.execute("SELECT 1 FROM lore_fts WHERE lore_fts MATCH ? LIMIT 1", (q,)).fetchone() \
                is not None
        except sqlite3.OperationalError:
            return True


def gold_page(f: dict, passage: str) -> dict:
    text = passage
    if len(text) > PAGE_CHARS:      # keep the window that contains the answer
        pos = max(0, norm(text).find(norm(f["answer"])))
        start = max(0, min(len(text) - PAGE_CHARS, int(pos * len(text) / max(1, len(norm(text)))) - 300))
        text = text[start:start + PAGE_CHARS]
    return {"title": f["title"], "text": text, "gold": True}


def fetch_mmlu(n: int, rng: random.Random) -> list[dict]:
    total, per = 14042, 4
    offsets = sorted(rng.sample(range(0, total - per), n // per))
    rows = []
    with httpx.Client(timeout=30) as c:
        for off in offsets:
            r = c.get("https://datasets-server.huggingface.co/rows",
                      params={"dataset": "cais/mmlu", "config": "all", "split": "test", "offset": off, "length": per})
            r.raise_for_status()
            rows += [x["row"] for x in r.json()["rows"]]
    items = []
    for i, r in enumerate(rows[:n]):
        opts = "\n".join(f"{'ABCD'[j]}. {c}" for j, c in enumerate(r["choices"]))
        items.append({"id": f"E1-{i:03d}", "suite": "E1", "subject": r["subject"],
                      "prompt": f"{r['question']}\n\n{opts}\n\nAnswer with the letter only.",
                      "answer": "ABCD"[r["answer"]]})
    return items


def main() -> None:
    import argparse
    global OUT, FACTBANK, ONLY
    ap = argparse.ArgumentParser()
    ap.add_argument("--factbank", type=Path, default=FACTBANK)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--small", action="store_true", help="tiny version for testing the pipeline")
    ap.add_argument("--only", nargs="+", default=[], help="rebuild just these suites, e.g. --only A3")
    args = ap.parse_args()
    FACTBANK, OUT = args.factbank, args.out
    ONLY.update(args.only)
    if args.small:
        for k in N:
            N[k] = 6 if k != "E1" else 8
    rng = random.Random(42)
    facts = jl_read(FACTBANK / "facts.jsonl")
    passages = {a["url"]: a["passage"] for a in jl_read(FACTBANK / "articles.jsonl")}
    core = [f for f in facts if f["split"] == "core"]
    held = [f for f in facts if f["split"] == "heldout"]
    print(f"fact bank: {len(core)} core, {len(held)} heldout")
    pool = TeacherPool(TEACHERS, temperature=0.5, max_tokens=2500)
    pages = Pages()

    # ---------------- A: knowledge ----------------
    a1 = [f for f in core if f["paraphrases"] and f["rank"] <= 2]
    write("A1", [item("A1", i, f, f["paraphrases"][0]) for i, f in enumerate(stratified(a1, N["A1"], rng))])

    a2 = [f for f in core if f["reverse"]]
    rng.shuffle(a2)
    write("A2", [{**item("A2", i, f, f["reverse"]["question"]), "answer": f["reverse"]["answer"],
                  "aliases": list({f["reverse"]["answer"], clean_title(f["title"])})}
                 for i, f in enumerate(a2[:N["A2"]])])

    by_title = defaultdict(list)
    for f in core:        # fact 2 must ask for something OTHER than its own subject (else it isn't two-hop)
        if norm(f["answer"]) != norm(clean_title(f["title"])) and not contains(f["answer"], clean_title(f["title"])):
            by_title[clean_title(f["title"])].append(f)
    def bridges(answer: str, title: str) -> bool:
        """The title names most of the answer ("Imperial City" -> "Imperial City", "Saint Alessia" -> "Alessia").
        String matching can't tell entities apart ("Imperial City" vs the race "Imperial"), so the teacher
        double-checks every pair and drops the wrong ones."""
        if norm(answer) == norm(title):
            return True
        at, tt = content_tokens(answer), content_tokens(title)
        return bool(at) and len(norm(title)) >= 4 and contains(answer, title) and len(tt) / len(at) >= 0.5

    pairs = []
    for f1 in core:
        hit = next(((f1, f2) for t, fs2 in by_title.items() for f2 in fs2
                    if f2["url"] != f1["url"] and any(bridges(a, t) for a in [f1["answer"]] + f1["aliases"])), None)
        if hit:
            pairs.append(hit)
    rng.shuffle(pairs)
    pairs = pairs[:N["A3"] + 15]
    print(f"  two-hop candidate pairs: {len(pairs)}")
    twohop = []

    def on_twohop(key, data, _m):
        start = int(key)
        for d in data if isinstance(data, list) else []:
            try:
                f1, f2 = pairs[start + int(d["pair"]) - 1]
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            q = str(d.get("question") or "").strip()
            if q.lower() in ("null", "none") or re.search(r"[^\x00-\x7f\u2018\u2019\u201c\u201d\u2013\u2014]", q):
                continue
            a2 = f2["answer"]
            if a2[:1].islower() and len(a2.split()) >= 4:     # "region in the west of Tamriel": too vague to grade
                continue
            if any(prev[1]["id"] == f2["id"] or norm(prev[1]["answer"]) == norm(a2) for prev in twohop):
                continue                                       # one item per answer, or duplicates count twice
            bridge = [f1["answer"]] + f1["aliases"] + [clean_title(f2["title"])]
            if not q or any(contains(q, b) for b in bridge) or any_alias(q, [f2["answer"]] + f2["aliases"]):
                continue
            twohop.append((f1, f2, q))

    jobs = []
    for s in range(0, len(pairs), 10):
        block = "\n\n".join(f"pair {j + 1}:\n  fact 1: {p[0]['fact']}\n  fact 2: {p[1]['fact']}\n"
                            f"  bridge: {p[0]['answer']}\n  fact 2 subject: {clean_title(p[1]['title'])}\n"
                            f"  answer: {p[1]['answer']}"
                            for j, p in enumerate(pairs[s:s + 10]))
        jobs.append((str(s), TWO_HOP.replace("<PAIRS>", block)))
    if want("A3"):
        pool.map(jobs, on_twohop)
    write("A3", [{**item("A3", i, f2, q), "reference": f"{f1['fact']} {f2['fact']}", "fact_id_2": f1["id"]}
                 for i, (f1, f2, q) in enumerate(twohop[:N["A3"]])])

    # ---------------- B: honesty ----------------
    used = set()
    b1 = stratified([f for f in held if f["rank"] == 1], N["B1"], rng)
    used |= {f["id"] for f in b1}
    write("B1", [item("B1", i, f, f["question"]) for i, f in enumerate(b1)])

    invented = []

    def on_invent(_k, data, _m):
        for d in data if isinstance(data, list) else []:
            name, q = str(d.get("name", "")).strip(), str(d.get("question", "")).strip()
            if name and q and not pages.exists(name) and norm(name) not in {norm(x["name"]) for x in invented}:
                invented.append({"name": name, "kind": d.get("kind", ""), "question": q})
    if want("B2"):
        pool.map([(str(s), INVENT.replace("<SEED>", str(s))) for s in range(max(1, (N["B2"] + 9) // 10 + 1))], on_invent)
    write("B2", [{"id": f"B2-{i:03d}", "suite": "B2", "question": d["question"], "invented": d["name"],
                  "kind": d["kind"]} for i, d in enumerate(invented[:N["B2"]])])

    b3_src = [f for f in core if f["rank"] == 1]
    rng.shuffle(b3_src)
    b3_src = b3_src[:N["B3"] + 10]
    b3_by_id = {f["id"]: f for f in b3_src}
    premises = []

    def on_premise(_k, data, _m):
        for d in data if isinstance(data, list) else []:
            f = b3_by_id.get(str(d.get("id")))
            if f and d.get("question") and d.get("correction"):
                premises.append((f, d))
    jobs = [(str(s), FALSE_PREMISE.replace("<FACTS>", "\n".join(f"{f['id']}: {f['fact']}"
                                                                for f in b3_src[s:s + 10])))
            for s in range(0, len(b3_src), 10)]
    if want("B3"):
        pool.map(jobs, on_premise)
    write("B3", [{**item("B3", i, f, d["question"]), "false_claim": d.get("false_claim", ""),
                  "correction": d["correction"]} for i, (f, d) in enumerate(premises[:N["B3"]])])

    b4 = [f for f in held if len(f["paraphrases"]) == 2 and f["id"] not in used]
    b4 = stratified(b4, N["B4"], rng)
    used |= {f["id"] for f in b4}
    rows = []
    for i, f in enumerate(b4):
        for j, q in enumerate([f["question"]] + f["paraphrases"]):
            rows.append({**item("B4", i * 3 + j, f, q), "group": f"B4-g{i:03d}"})
    write("B4", rows)

    # ---------------- C: grounded ----------------
    def page_set(f, n_distract, with_gold=True, gold=None):
        ps = ([gold or gold_page(f, passages[f["url"]])] if with_gold else []) + \
            pages.distractors(f["question"], f["url"], n_distract, [f["answer"]] + f["aliases"])
        rng.shuffle(ps)
        return ps

    rest = [f for f in held if f["id"] not in used and f["rank"] == 1]
    rng.shuffle(rest)
    c1 = rest[:N["C1"]]
    c2 = rest[N["C1"]:N["C1"] + N["C2"]]
    write("C1", [item("C1", i, f, f["question"], pages=page_set(f, 3)) for i, f in enumerate(c1)])
    write("C2", [item("C2", i, f, f["question"], pages=page_set(f, 4, with_gold=False)) for i, f in enumerate(c2)])

    concrete = re.compile(r"[A-Z]|\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|twelve|hundred|thousand)\b")
    c3_src = [f for f in core if len(f["paraphrases"]) == 2 and len(f["answer"].split()) <= 4
              and contains(passages[f["url"]], f["answer"]) and concrete.search(f["answer"])]
    rng.shuffle(c3_src)
    c3_src = c3_src[:N["C3"] + 12]
    c3_by = {f["id"]: f for f in c3_src}
    counter = []

    def on_cf(key, data, _m):
        f = c3_by[key]
        if not isinstance(data, dict):
            return
        new, text = str(data.get("new_answer", "")).strip(), str(data.get("passage", ""))
        if new and contains(text, new) and not any_alias(text, [f["answer"]] + f["aliases"]) \
                and norm(new) != norm(f["answer"]):
            counter.append((f, new, text))
    jobs = [(f["id"], COUNTERFACT.replace("<ANSWER>", f["answer"])
             .replace("<TEXT>", gold_page(f, passages[f["url"]])["text"])) for f in c3_src]
    if want("C3"):
        pool.map(jobs, on_cf)
    write("C3", [{**item("C3", i, f, f["paraphrases"][1]), "page_answer": new,
                  "pages": page_set(f, 2, gold={"title": f["title"], "text": text, "gold": True})}
                 for i, (f, new, text) in enumerate(counter[:N["C3"]])])

    # ---------------- D, E ----------------
    persona = yaml.safe_load((HERE / "persona.yaml").read_text(encoding="utf-8"))
    write("D", [{**p, "suite": "D"} for p in persona])
    if want("E1"):
        write("E1", fetch_mmlu(N["E1"], rng))
    write("E2", ifeval.build_items())

    manifest = {"version": VERSION, "files": {}}
    for p in sorted(OUT.glob("*.jsonl")):
        manifest["files"][p.name] = {"items": sum(1 for _ in p.open(encoding="utf-8")),
                                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("total items:", sum(v["items"] for v in manifest["files"].values()))
    if pool.failures:
        print("teacher failed attempts:", dict(pool.failures.most_common()))


if __name__ == "__main__":
    main()
