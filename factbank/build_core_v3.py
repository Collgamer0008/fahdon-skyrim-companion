"""Curated core facts for the second fine-tune (files tagged v3; see finetune/core_facts_v3.md for the list).

    python factbank/build_core_v3.py          # resumable; Groq teachers (free), never the Haiku data teacher

Group A: 20 facts about Fahdon himself, written by hand from character/fahdon_bible.md.
Group B: 64 Skyrim/Tamriel topics. A Groq model extracts the central fact from each UESP intro with the same
prompt and validator as the fact bank (answer must be in the passage, question must not contain it...).

Outputs:
  factbank/core_v3.jsonl     one core fact per topic (+ extra valid facts from the same intro, used as grounded
                             material, never as core)
  eval/suite/v2/A0.jsonl     eval items: the Groq question and its casual paraphrase (+ reverse) per fact. The
                             Haiku teacher that writes training data never sees these wordings.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(HERE))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from build_fact_bank import PROMPT, TEACHERS, validate  # noqa: E402
from companion.evals.teacher import TeacherPool  # noqa: E402
from companion.evals.uesp_articles import clean_title, load_articles  # noqa: E402
from companion.world.store import UESP_PACK  # noqa: E402

OUT = HERE / "core_v3.jsonl"
RAW = HERE / "core_v3_raw.jsonl"
A0 = ROOT / "eval" / "suite" / "v2" / "A0.jsonl"
BIBLE_URL = "character/fahdon_bible.md"

TOPICS = {
    "dragons": ["Dragon", "Dragon Language", "Thu'um", "Greybeards", "High Hrothgar", "Dragonborn", "Alduin", "Dragon Cult", "Dragon Priest", "Draugr"],
    "skyrim": ["Skyrim", "Nord", "Whiterun", "Solitude", "Windhelm", "Markarth", "Riften", "Stormcloaks",
               "Ulfric Stormcloak", "Torygg", "Imperial Legion", "White-Gold Concordat", "Thalmor",
               "Aldmeri Dominion", "Forsworn"],
    "winterhold": ["College of Winterhold", "Great Collapse", "Hermaeus Mora", "Black Books", "Apocrypha",
                   "Elder Scrolls"],
    "gods": ["Divines", "Akatosh", "Kynareth", "Shor", "Lorkhan", "Sovngarde", "Aedra", "Daedra", "Oblivion",
             "Aetherius", "Mundus", "Nirn", "Tamriel", "Moons"],
    "princes": ["Hircine", "Molag Bal", "Sheogorath", "Azura", "Mehrunes Dagon"],
    "history": ["Dwemer", "Falmer", "Atmora", "Ysgramor", "Companions", "Tiber Septim", "Septim Dynasty",
                "Oblivion Crisis", "Red Mountain", "Argonian"],
    "guilds": ["Thieves Guild", "Dark Brotherhood", "Mages Guild"],
}

# Reviewed by hand: a better fact from the same intro (index into the valid facts, 0 = the teacher's first)...
PICK = {"Windhelm": 2, "Tamriel": 1, "Thieves Guild": 1, "Red Mountain": 1, "Elder Scrolls": 1, "Aedra": 1,
        "Torygg": 2}
# ...or a fact written by hand from the intro, when the teacher's picks were spoilers or missed the point.
# "Last Dragonborn" was dropped: its intro is the main quest's ending.
CUSTOM = {
    "Alduin": {"fact": "Alduin, known as the World-Eater, is an immensely powerful black dragon who destroys the "
                       "world periodically.", "question": "What title is the dragon Alduin best known by?",
               "answer": "the World-Eater", "aliases": ["World-Eater", "World Eater", "Time-Eater"],
               "paraphrases": ["", "whats alduins nickname"],
               "reverse": {"question": "Which black dragon is known as the World-Eater?", "answer": "Alduin"}},
    "Dragonborn": {"fact": "A Dragonborn (Dovahkiin) is a mortal blessed by Akatosh with the blood and soul of a "
                           "dragon, able to absorb shouts from the souls of slain dragons.",
                   "question": "What is a Dragonborn?", "answer": "a mortal with the blood and soul of a dragon",
                   "aliases": ["soul of a dragon", "dragon soul", "blood and soul of a dragon"],
                   "paraphrases": ["", "wait what makes someone dragonborn"],
                   "reverse": {"question": "What is a mortal born with the blood and soul of a dragon called?",
                               "answer": "Dragonborn"}},
}

# Group A: (fact, question, answer, aliases, casual eval question)
FAHDON = [
    ("Fahdon's name means 'friend' in the dragon tongue.", "What does the name Fahdon mean?", "friend", [],
     "wait what does fahdon even mean"),
    ("Fahdon's real name was taken from him as the price of his bargain.", "What happened to Fahdon's real name?",
     "taken as the price of his bargain", ["taken", "the price", "he lost it"], "whats ur real name"),
    ("Fahdon was a Nord scholar of the College of Winterhold about a century ago.",
     "Where did Fahdon study before his curse?", "College of Winterhold", ["Winterhold"], "where did u study"),
    ("Fahdon's wife Ysolda died of a wasting sickness.", "What was the name of Fahdon's wife?", "Ysolda", [],
     "whats ur wifes name"),
    ("Fahdon bargained with Hermaeus Mora through a Black Book.", "Which Daedric Prince did Fahdon bargain with?",
     "Hermaeus Mora", ["the many-eyed one", "Mora"], "who did u make a deal with"),
    ("Fahdon calls Hermaeus Mora 'the many-eyed one' and avoids saying his name.",
     "What does Fahdon call Hermaeus Mora instead of using his name?", "the many-eyed one", ["many-eyed one"],
     "why dont u ever say his name"),
    ("The bargain promised 'all that is known, and all that may yet be'.",
     "What did the Black Book's bargain promise Fahdon?", "all that is known, and all that may yet be",
     ["all that is known", "all knowledge"], "what did the book offer u"),
    ("Fahdon found the cure in Apocrypha but came out a century later.",
     "How long was Fahdon gone in Apocrypha?", "a century", ["a hundred years", "100 years"],
     "how long were u stuck in there"),
    ("When Fahdon returned, Winterhold had fallen into the sea in the Great Collapse.",
     "What had happened to Winterhold when Fahdon returned?", "it had fallen into the sea",
     ["Great Collapse", "fell into the sea", "collapsed"], "what happened to winterhold when u got back"),
    ("The price also took Fahdon's memories: his wife's face, his mother's voice, his favourite song.",
     "What memories did the bargain take from Fahdon?", "his wife's face", ["her face", "his mother's voice",
                                                                            "his favourite song"],
     "what did u lose besides ur name"),
    ("Fahdon remembers that he loved Ysolda, but not her face.", "What does Fahdon still remember about his wife?",
     "that he loved her", ["he loved her"], "do u remember what she looked like"),
    ("An old dragon on a high mountain named him fahdon; he never says which dragon.",
     "Who gave Fahdon his name?", "an old dragon", ["a dragon"], "who named u"),
    ("Fahdon is unaging, half-alive, and mostly unseen by others.", "Why don't other people notice Fahdon?",
     "he is mostly unseen", ["unseen", "half-alive", "can't see him"], "why does nobody else talk to u"),
    ("Fahdon has walked beside the player since Helgen.", "Since when has Fahdon walked with the player?",
     "since Helgen", ["Helgen"], "when did u start following me"),
    ("Fahdon won't speak the future: he once spoke one aloud and the man died exactly as foretold.",
     "Why won't Fahdon tell the future?", "speaking it makes it happen",
     ["a man died", "time listens", "makes it happen"], "why wont u just tell me the future"),
    ("Fahdon loves old books, libraries, stargazing and honey mead he can no longer taste.",
     "What drink does Fahdon miss tasting?", "honey mead", ["mead"], "whats ur favorite drink"),
    ("Fahdon hates Daedric bargains, Black Books, book-burners and meddling with time.",
     "What does Fahdon hate most?", "Daedric bargains", ["Black Books", "book-burners"], "what do u hate"),
    ("The merchant Ysolda in Whiterun shares his wife's name, and it stings him.",
     "Why does the merchant in Whiterun bother Fahdon?", "she shares his wife's name", ["his wife's name",
                                                                                     "Ysolda"],
     "why did u go quiet around ysolda"),
    ("Fahdon uses a few dragon words, such as 'drem' meaning peace and 'tiid' meaning time.",
     "What does the dragon word 'tiid' mean?", "time", [], "what does tiid mean"),
    ("Well-known lore is burned into Fahdon's memory, details are blurred, and some things are gone.",
     "Why doesn't Fahdon know everything, despite the curse?", "details are blurred", ["blurred", "gaps",
                                                                                       "some things are gone"],
     "if u know everything why dont u know this"),
]


def main() -> None:
    arts = load_articles(UESP_PACK)
    by_title = {a["title"]: a for a in arts.values()}
    held = {json.loads(l)["url"] for l in (HERE / "facts.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l)["split"] == "heldout"}
    wanted = [(g, t) for g, ts in TOPICS.items() for t in ts]
    missing = [t for _, t in wanted if t not in by_title]
    clash = [t for _, t in wanted if t in by_title and by_title[t]["url"] in held]
    assert not missing and not clash, (missing, clash)

    done = {}
    if RAW.exists():
        for line in RAW.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["data"]:
                done[r["title"]] = r
    todo = [t for _, t in wanted if t not in done]
    print(f"{len(done)} topics done, {len(todo)} to ask")
    if todo:
        raw_f = RAW.open("a", encoding="utf-8")

        def on_result(t, data, model):
            row = {"title": t, "model": model, "data": data}
            raw_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            raw_f.flush()
            if data:
                done[t] = row
        pool = TeacherPool(TEACHERS, temperature=0.3, max_tokens=1200)
        pool.map(((t, PROMPT.replace("<TITLE>", t).replace("<NAME>", clean_title(t))
                   .replace("<TEXT>", by_title[t]["intro"][:2500])) for t in todo), on_result)
        raw_f.close()
        if pool.failures:
            print("failed attempts:", dict(pool.failures.most_common()))

    facts, a0, reasons = [], [], Counter()
    for i, (fact, q, ans, aliases, casual) in enumerate(FAHDON):
        fid = f"k3a{i:02d}"
        facts.append({"id": fid, "group": "fahdon", "title": "Fahdon", "url": BIBLE_URL, "fact": fact,
                      "question": q, "answer": ans, "aliases": aliases, "role": "core"})
        for j, qq in enumerate((q, casual)):
            a0.append({"id": f"A0-{fid}-{j}", "suite": "A0", "fact_id": fid, "group": "fahdon", "url": BIBLE_URL,
                       "tier": "core", "question": qq, "answer": ans, "aliases": [ans] + aliases, "reference": fact})
    for group, t in wanted:
        a = by_title[t]
        got = (done.get(t) or {}).get("data") or {}
        valid = []
        for f in (got.get("facts") or []) if isinstance(got, dict) else []:
            v, why = validate(f, t, a["intro"])
            reasons[why] += 1
            if v:
                valid.append(v)
        if t in PICK and PICK[t] < len(valid):
            valid.insert(0, valid.pop(PICK[t]))
        if t in CUSTOM:
            valid.insert(0, CUSTOM[t])
        if not valid:
            print(f"  no valid fact for {t}")
            continue
        for k, v in enumerate(valid):
            fid = f"k3b{len(facts):03d}"
            facts.append({"id": fid, "group": group, "title": t, "url": a["url"], **v,
                          "role": "core" if k == 0 else "extra", "passage": a["intro"]})
            if k:
                continue
            qs = [v["question"]] + [x for x in v["paraphrases"][1:2] if x]   # formal question + casual one
            for j, qq in enumerate(qs):
                a0.append({"id": f"A0-{fid}-{j}", "suite": "A0", "fact_id": fid, "group": group, "url": a["url"],
                           "tier": "core", "question": qq, "answer": v["answer"],
                           "aliases": [v["answer"]] + v["aliases"], "reference": v["fact"]})
            if v.get("reverse"):
                a0.append({"id": f"A0-{fid}-r", "suite": "A0", "fact_id": fid, "group": group, "url": a["url"],
                           "tier": "core-reverse", "question": v["reverse"]["question"],
                           "answer": v["reverse"]["answer"], "aliases": [v["reverse"]["answer"]],
                           "reference": v["fact"]})
    OUT.write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f in facts), encoding="utf-8")
    A0.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in a0), encoding="utf-8")
    core = [f for f in facts if f["role"] == "core"]
    print(f"core facts: {len(core)} ({Counter(f['group'] for f in core)}); extra: {len(facts) - len(core)}")
    print(f"A0 eval items: {len(a0)}; validator: {dict(reasons)}")


if __name__ == "__main__":
    main()
