"""Hybrid lore retrieval: BM25 (FTS5) + dense embeddings, fused with RRF, optional cross-encoder rerank.

Phase 0 uses sentence-transformers for convenience; the shipped app swaps in ONNX Runtime
behind the same Embedder/Reranker interfaces (technical-design §8.3, §11.5).
"""
from __future__ import annotations

import hashlib
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..formats.gamedata import GameData
from ..world.forms import FormIndex
from ..world.quests import QuestDef
from .corpus import Chunk, chunk_document, dedupe, extract_documents
from .dialogue import extract_dialogue
from .keyword_index import KeywordIndex

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

CACHE_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "LLMCompanion" / "cache"

RRF_K = 60
MAX_PER_SOURCE = 2


def build_chunks(gd: GameData, load_order: list[str], forms: FormIndex,
                 quests: dict[tuple[str, int], QuestDef]) -> list[Chunk]:
    docs = dedupe(extract_documents(gd, load_order)) + extract_dialogue(gd, load_order, forms, quests)
    return [c for d in docs for c in chunk_document(d)]


class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5",
                 query_prefix: str = "Represent this sentence for searching relevant passages: "):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.model = SentenceTransformer(model_name, device="cpu")

    def encode_corpus(self, texts: list[str]) -> np.ndarray:
        """Content-addressed cache: only new texts are embedded."""
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = CACHE_DIR / f"emb_{self.model_name.replace('/', '_')}.npz"
        cache: dict[str, np.ndarray] = {}
        if path.exists():
            z = np.load(path)
            cache = dict(zip(z["keys"].tolist(), z["vecs"]))
        keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in cache]
        if missing:
            vecs = self.model.encode([texts[i] for i in missing], batch_size=32,
                                     normalize_embeddings=True, show_progress_bar=False)
            for i, v in zip(missing, vecs):
                cache[keys[i]] = v.astype(np.float16)
            np.savez(path, keys=np.array(list(cache.keys())), vecs=np.stack(list(cache.values())))
        return np.stack([cache[k] for k in keys]).astype(np.float16)

    def encode_plain(self, texts: list[str]) -> np.ndarray:
        """Symmetric sentence embeddings (no query prefix), e.g. for intent kNN."""
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
                          dtype=np.float32)

    def encode_query(self, q: str) -> np.ndarray:
        return self.model.encode([self.query_prefix + q], normalize_embeddings=True)[0].astype(np.float32)


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device="cpu")

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        return np.asarray(self.model.predict([(query, p) for p in passages], batch_size=32,
                                             show_progress_bar=False))


@dataclass
class Hit:
    chunk: Chunk
    score: float


class LoreIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, reranker: Reranker | None = None,
                 keyword: KeywordIndex | None = None, vectors: np.ndarray | None = None):
        """Pass `keyword` and `vectors` to reuse a persisted index; otherwise both are built here."""
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        if keyword is None:
            keyword = KeywordIndex()
            keyword.rebuild(chunks)
        self.keyword = keyword
        self.embedder = embedder
        self.reranker = reranker
        self.vectors = vectors
        self.embed_seconds = 0.0
        if self.vectors is None and embedder is not None:
            t = time.perf_counter()
            self.vectors = embedder.encode_corpus([c.indexed_text for c in chunks])
            self.embed_seconds = time.perf_counter() - t
        self._vectors32 = self.vectors.astype(np.float32) if self.vectors is not None else None

    def _dense(self, query: str, k: int) -> list[tuple[str, float]]:
        q = self.embedder.encode_query(query)
        scores = self._vectors32 @ q
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.chunks[i].id, float(scores[i])) for i in top]

    def search(self, query: str, k: int = 8, mode: str = "hybrid",
               allowed=None, candidates: int = 30) -> list[Hit]:
        """mode: bm25 | dense | hybrid | hybrid+rerank. `allowed(chunk) -> bool` is the spoiler filter."""
        lists: list[list[tuple[str, float]]] = []
        if mode in ("bm25", "hybrid", "hybrid+rerank"):
            lists.append(self.keyword.search(query, 50))
        if mode in ("dense", "hybrid", "hybrid+rerank"):
            lists.append(self._dense(query, 50))

        fused: dict[str, float] = defaultdict(float)
        for lst in lists:
            for rank, (cid, _s) in enumerate(lst):
                fused[cid] += 1.0 / (RRF_K + rank + 1)
        ranked = sorted(fused.items(), key=lambda x: -x[1])
        if allowed is not None:
            ranked = [(cid, s) for cid, s in ranked if allowed(self.by_id[cid])]
        ranked = ranked[:candidates]

        if mode == "hybrid+rerank" and self.reranker is not None and ranked:
            chunks = [self.by_id[cid] for cid, _ in ranked]
            scores = self.reranker.score(query, [c.indexed_text for c in chunks])
            ranked = sorted(zip([c.id for c in chunks], scores.tolist()), key=lambda x: -x[1])

        # diversity: at most MAX_PER_SOURCE chunks from one document
        per_source: dict[str, int] = defaultdict(int)
        out: list[Hit] = []
        for cid, s in ranked:
            c = self.by_id[cid]
            src = cid.rsplit("#", 1)[0]
            if per_source[src] >= MAX_PER_SOURCE:
                continue
            per_source[src] += 1
            out.append(Hit(c, s))
            if len(out) >= k:
                break
        return out
