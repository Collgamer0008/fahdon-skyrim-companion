"""Build the content-category map of the UESP lore library (see companion/lore/categories.py).

Steps:
  1. embed every UESP passage (cached) and cluster them into ~130 sub-categories (k-means on meaning)
  2. group the sub-categories into ~18 top categories (k-means on the sub-category centres)
  3. multi-label: a passage also joins categories that are almost as close as its best one (max 3)
  4. see-also links between sub-categories, from cross-mentions: passages in A that name articles living in B,
     weighted so that names mentioned everywhere ("Tamriel") count little; hub categories are not linked to
  5. an LLM names each category from its most central articles + distinctive words, and writes Fahdon's
     "let me think" lines for each top category

Usage:
    python app/tools/build_category_index.py [--subs 130 --tops 18]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

from companion.evals.teacher import TeacherPool  # noqa: E402
from companion.evals.uesp_articles import clean_title  # noqa: E402
from companion.lore.categories import Category, CategoryIndex  # noqa: E402
from companion.lore.corpus import chunk_document  # noqa: E402
from companion.lore.index import Embedder  # noqa: E402
from companion.lore.uesp import load_pack  # noqa: E402
from companion.world.store import UESP_PACK  # noqa: E402

NAMERS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]

SUB_PROMPT = """You are naming the sections of an Elder Scrolls lore library. Each group below is a cluster of
encyclopedia passages that are about similar things. For each group give:
- "name": short and specific, 2-5 words (e.g. "Dwemer cities and ruins", "Molag Bal and his realm")
- "summary": one sentence saying what knowledge lives there, naming the key subjects, so a librarian could
  decide whether a question belongs here.
Return ONLY JSON: {"<id>": {"name": "...", "summary": "..."}, ...}

<GROUPS>"""

TOP_PROMPT = """You are organising an Elder Scrolls lore library into wings. Each wing below groups these sections.
For each wing give:
- "name": 1-4 words (e.g. "Daedra and Oblivion")
- "summary": one sentence naming what the wing covers.
- "thinking": 3 short lines Fahdon says while searching his memory for this kind of knowledge. Fahdon is a Nord
  scholar cursed by a Daedric Prince to carry all knowledge; he is warm, wry and a little melancholy, and he
  speaks of what he knows as pages, ink and half-burned memories. Each line under 14 words, in-world, no
  modern words, different from each other, and tied to this wing's subject.
Return ONLY JSON: {"<id>": {"name": "...", "summary": "...", "thinking": ["...", "...", "..."]}, ...}

<WINGS>"""


def load_uesp_chunks():
    docs, _ = load_pack(UESP_PACK)
    chunks = [c for d in docs for c in chunk_document(d)]
    vecs = Embedder().encode_corpus([c.indexed_text for c in chunks]).astype(np.float32)
    return chunks, vecs


def see_also_links(chunks, labels, subs_order, n_links=3) -> dict[str, list[str]]:
    url_of = [c.formkey[0] for c in chunks]
    titles = {}
    for c in chunks:
        titles.setdefault(c.formkey[0], clean_title(c.title.split(" — ")[0]))
    # each article's home = most common primary label of its passages
    votes: dict[str, Counter] = defaultdict(Counter)
    for i, labs in enumerate(labels):
        votes[url_of[i]][labs[0]] += 1
    home = {u: v.most_common(1)[0][0] for u, v in votes.items()}

    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(i UNINDEXED, body)")
    db.executemany("INSERT INTO t VALUES (?, ?)", [(i, c.text) for i, c in enumerate(chunks)])
    w: dict[str, Counter] = defaultdict(Counter)
    n = len(chunks)
    for u, t in titles.items():
        words = re.findall(r"[\w']+", t)
        if not words or len(t) < 4:
            continue
        try:
            hits = [r[0] for r in db.execute("SELECT i FROM t WHERE t MATCH ?", ('"' + " ".join(words) + '"',))]
        except sqlite3.OperationalError:
            continue
        hits = [i for i in hits if url_of[i] != u]
        if not hits:
            continue
        idf = math.log(n / (1 + len(hits)))
        for i in hits:
            w[labels[i][0]][home[u]] += idf
    # passages that sit in two categories also tie them together
    for labs in labels:
        for a in labs:
            for b in labs:
                if a != b:
                    w[a][b] += 2.0

    # hubs: categories everything points to are not useful as "see also"
    top5 = Counter(t for s in subs_order for t, _ in [x for x in w[s].most_common(6) if x[0] != s][:5])
    hubs = {s for s, k in top5.items() if k > 0.15 * len(subs_order)}
    links = {}
    for s in subs_order:
        links[s] = [t for t, _ in w[s].most_common(20) if t != s and t not in hubs][:n_links]
    return links, hubs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", type=int, default=130)
    ap.add_argument("--tops", type=int, default=18)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    chunks, V = load_uesp_chunks()
    print(f"{len(chunks)} passages")
    km = KMeans(args.subs, n_init=3, random_state=args.seed).fit(V)
    C = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    top_km = KMeans(args.tops, n_init=10, random_state=args.seed).fit(C)

    sub_ids = [f"S{i:03d}" for i in range(args.subs)]
    top_ids = [f"T{i:02d}" for i in range(args.tops)]
    subs = {s: Category(s, "", "", parent=top_ids[top_km.labels_[i]]) for i, s in enumerate(sub_ids)}
    tops = {t: Category(t, "", "") for t in top_ids}
    for s in sub_ids:
        tops[subs[s].parent].children.append(s)

    idx = CategoryIndex(tops, subs, C, sub_ids)
    labels = idx.label_matrix(V)
    for labs in labels:
        for s in labs:
            subs[s].size += 1
    for t in tops.values():
        t.size = sum(subs[s].size for s in t.children)
    multi = sum(len(l) > 1 for l in labels) / len(labels)
    print(f"multi-label passages: {multi:.0%}")

    links, hubs = see_also_links(chunks, labels, sub_ids)
    for s, l in links.items():
        subs[s].see_also = l
    print(f"hub categories excluded from see-also: {sorted(hubs)}")

    # naming material
    members = defaultdict(list)
    for i, labs in enumerate(labels):
        members[labs[0]].append(i)
    tf = TfidfVectorizer(stop_words="english", min_df=3, max_df=0.3, token_pattern=r"(?u)\b[A-Za-z][A-Za-z'-]{2,}\b")
    X = tf.fit_transform([" ".join(chunks[i].text for i in members[s]) for s in sub_ids])
    vocab = np.array(tf.get_feature_names_out())
    material = {}
    for k, s in enumerate(sub_ids):
        rows = members[s]
        central = sorted(rows, key=lambda i: -float(V[i] @ C[k]))
        cen_titles = list(dict.fromkeys(chunks[i].title for i in central))[:8]
        freq = [t for t, _ in Counter(chunks[i].title.split(" — ")[0] for i in rows).most_common(8)]
        terms = vocab[np.argsort(-X[k].toarray()[0])[:12]].tolist()
        material[s] = (f"{s} ({len(rows)} passages)\n  central: {'; '.join(cen_titles)}\n"
                       f"  frequent articles: {'; '.join(freq)}\n  distinctive words: {', '.join(terms)}")

    pool = TeacherPool(NAMERS, temperature=0.2, max_tokens=2500)
    batches = [sub_ids[i:i + 10] for i in range(0, len(sub_ids), 10)]
    jobs = [(f"subs{i}", SUB_PROMPT.replace("<GROUPS>", "\n\n".join(material[s] for s in b)))
            for i, b in enumerate(batches)]

    def on_sub(_key, data, _model):
        for s, v in (data or {}).items():
            if s in subs and isinstance(v, dict):
                subs[s].name, subs[s].summary = v.get("name", ""), v.get("summary", "")
    pool.map(jobs, on_sub, workers=1)
    missing = [s for s in sub_ids if not subs[s].name]
    if missing:      # retry stragglers once
        pool.map([("retry", SUB_PROMPT.replace("<GROUPS>", "\n\n".join(material[s] for s in missing)))], on_sub, 1)

    wings = []
    for t in top_ids:
        names = "; ".join(f"{subs[s].name}" for s in tops[t].children)
        wings.append(f"{t} ({tops[t].size} passages): {names}")
    jobs = [(f"tops{i}", TOP_PROMPT.replace("<WINGS>", "\n".join(wings[i:i + 6]))) for i in range(0, len(wings), 6)]

    def on_top(_key, data, _model):
        for t, v in (data or {}).items():
            if t in tops and isinstance(v, dict):
                tops[t].name, tops[t].summary = v.get("name", ""), v.get("summary", "")
                tops[t].thinking = [str(x) for x in v.get("thinking", [])][:3]
    pool.map(jobs, on_top, workers=1)

    idx.save()
    print(f"saved {len(tops)} top / {len(subs)} sub categories; unnamed: "
          f"{[s for s in sub_ids if not subs[s].name] + [t for t in top_ids if not tops[t].name]}")


if __name__ == "__main__":
    main()
