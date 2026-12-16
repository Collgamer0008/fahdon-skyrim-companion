"""Content categories over the lore index: a two-level semantic map of the library, with "see also" links.

Why: a flat search over ~17k passages works well when the question names its subject ("Who founded the
Dragonguard?"), but struggles when it doesn't ("which dragon eats the world?"). Categories give retrieval a second
signal: first decide WHAT KIND of knowledge is needed (dragons, Dwemer, Daedric Princes...), then search with that
area boosted. Categories are built from content (embedding clusters), not from book or article boundaries, and a
passage may belong to up to 3 of them.

  top category (~18)  ->  sub-category (~130)  ->  passages
  sub-category --see also--> related sub-categories (from cross-mentions: the dragon pages mention Nord heroes)

Routing (choosing categories for a question):
  embedding router  query vector vs. category centroids: ~1 ms, no LLM
  LLM router        the model reads the category map and picks; slower, understands intent

Routed search is SOFT: the global search still runs, and passages in the chosen categories get extra votes in
the rank fusion. A wrong route costs a little ranking, never the answer.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "categories"
LABEL_MARGIN = 0.03          # a passage also joins categories within this similarity of its best one
MAX_LABELS = 3
RRF_K = 60


@dataclass
class Category:
    id: str
    name: str
    summary: str
    parent: str | None = None            # top-level id for sub-categories
    children: list[str] = field(default_factory=list)
    see_also: list[str] = field(default_factory=list)
    thinking: list[str] = field(default_factory=list)     # in-character "let me think" lines (top level)
    size: int = 0


class CategoryIndex:
    def __init__(self, tops: dict[str, Category], subs: dict[str, Category], sub_centroids: np.ndarray,
                 sub_order: list[str]):
        self.tops, self.subs = tops, subs
        self.sub_order = sub_order                       # row i of sub_centroids is sub_order[i]
        self.C = sub_centroids.astype(np.float32)
        self.labels: dict[str, list[str]] = {}           # chunk id -> sub ids
        self.members: dict[str, set[str]] = defaultdict(set)

    # ---------- persistence ----------
    def save(self, d: Path = DATA_DIR) -> None:
        d.mkdir(parents=True, exist_ok=True)
        (d / "categories.json").write_text(json.dumps({
            "tops": [vars(c) for c in self.tops.values()],
            "subs": [vars(c) for c in self.subs.values()],
            "sub_order": self.sub_order, "label_margin": LABEL_MARGIN, "max_labels": MAX_LABELS,
        }, indent=1, ensure_ascii=False), encoding="utf-8")
        np.save(d / "sub_centroids.npy", self.C.astype(np.float16))

    @classmethod
    def load(cls, d: Path = DATA_DIR) -> "CategoryIndex":
        j = json.loads((d / "categories.json").read_text(encoding="utf-8"))
        tops = {c["id"]: Category(**c) for c in j["tops"]}
        subs = {c["id"]: Category(**c) for c in j["subs"]}
        return cls(tops, subs, np.load(d / "sub_centroids.npy"), j["sub_order"])

    # ---------- labelling ----------
    def label_matrix(self, vectors: np.ndarray) -> list[list[str]]:
        """Multi-label assignment: best category + any within LABEL_MARGIN (max 3). Works for new passages too
        (e.g. the player's own game books), so the map never needs rebuilding for them."""
        sims = vectors.astype(np.float32) @ self.C.T
        out = []
        for row in sims:
            order = np.argsort(-row)[:MAX_LABELS]
            best = row[order[0]]
            out.append([self.sub_order[i] for i in order if row[i] >= best - LABEL_MARGIN])
        return out

    def attach(self, chunk_ids: list[str], vectors: np.ndarray) -> None:
        for cid, labs in zip(chunk_ids, self.label_matrix(vectors)):
            self.labels[cid] = labs
            for s in labs:
                self.members[s].add(cid)

    # ---------- routing ----------
    def route_embedding(self, qvec: np.ndarray, k: int = 2) -> list[tuple[str, float]]:
        sims = self.C @ qvec.astype(np.float32)
        order = np.argsort(-sims)[:k]
        return [(self.sub_order[i], float(sims[i])) for i in order]

    def expand_see_also(self, subs: list[str], limit: int = 2) -> list[str]:
        """One hop along see-also links, never back into the chosen set."""
        out: list[str] = []
        for s in subs:
            for t in self.subs[s].see_also:
                if t not in subs and t not in out:
                    out.append(t)
        return out[:limit]

    def map_text(self, level: str = "top", parents: list[str] | None = None) -> str:
        """The category map as the LLM router sees it."""
        if level == "top":
            return "\n".join(f"{c.id}: {c.name} — {c.summary}" for c in self.tops.values())
        rows = []
        for p in parents or []:
            for sid in self.tops[p].children:
                c = self.subs[sid]
                rows.append(f"{c.id}: {c.name} — {c.summary}")
        return "\n".join(rows)

    # ---------- routed search ----------
    def search(self, index, query: str, subs: list[str], k: int = 8, secondary: list[str] | None = None,
               allowed=None, candidates: int = 50):
        """Hybrid search with soft category boost. `index` is a LoreIndex; returns its Hit list."""
        from .index import MAX_PER_SOURCE, Hit

        qv = index.embedder.encode_query(query)
        dense_all = index._vectors32 @ qv
        global_dense = np.argsort(-dense_all)[:candidates]
        lists = [index.keyword.search(query, candidates),
                 [(index.chunks[i].id, float(dense_all[i])) for i in global_dense]]
        pos = getattr(self, "_pos", None)
        if pos is None:
            pos = self._pos = {c.id: i for i, c in enumerate(index.chunks)}

        def restricted(cat_ids: list[str], n: int) -> tuple[list, list]:
            ids = set().union(*(self.members[s] for s in cat_ids)) if cat_ids else set()
            if not ids:
                return [], []
            rows = np.fromiter((pos[c] for c in ids if c in pos), dtype=np.int64)
            top = rows[np.argsort(-dense_all[rows])[:n]]
            dense = [(index.chunks[i].id, float(dense_all[i])) for i in top]
            kw = [(cid, s) for cid, s in index.keyword.search(query, 300) if cid in ids][:n]
            return dense, kw

        weights = [1.0, 1.0]
        d, kw = restricted(subs, 30)
        lists += [d, kw]
        weights += [1.0, 1.0]
        if secondary:
            d2, kw2 = restricted(secondary, 20)
            lists += [d2, kw2]
            weights += [0.5, 0.5]

        fused: dict[str, float] = defaultdict(float)
        for w, lst in zip(weights, lists):
            for rank, (cid, _s) in enumerate(lst):
                fused[cid] += w / (RRF_K + rank + 1)
        ranked = sorted(fused.items(), key=lambda x: -x[1])
        if allowed is not None:
            ranked = [(cid, s) for cid, s in ranked if allowed(index.by_id[cid])]
        per_source: dict[str, int] = defaultdict(int)
        out = []
        for cid, s in ranked:
            src = cid.rsplit("#", 1)[0]
            if per_source[src] >= MAX_PER_SOURCE:
                continue
            per_source[src] += 1
            out.append(Hit(index.by_id[cid], s))
            if len(out) >= k:
                break
        return out
