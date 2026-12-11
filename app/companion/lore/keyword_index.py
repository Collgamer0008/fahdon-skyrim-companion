"""SQLite FTS5 keyword index over lore chunks (BM25)."""
from __future__ import annotations

import re
import sqlite3

from .corpus import Chunk

_TOKEN = re.compile(r"[\w']+", re.UNICODE)


class KeywordIndex:
    def __init__(self, db: sqlite3.Connection | None = None):
        self.db = db if db is not None else sqlite3.connect(":memory:", check_same_thread=False)
        self.db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS lore_fts USING fts5("
            "chunk_id UNINDEXED, title, header, body, "
            "tokenize = 'unicode61 remove_diacritics 2')"
        )

    def rebuild(self, chunks: list[Chunk]) -> None:
        self.db.execute("DELETE FROM lore_fts")
        self.db.executemany(
            "INSERT INTO lore_fts(chunk_id, title, header, body) VALUES (?, ?, ?, ?)",
            [(c.id, c.title, c.header, c.text) for c in chunks],
        )
        self.db.commit()

    def add(self, chunks: list[Chunk]) -> None:
        self.rebuild(chunks)

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        terms = [t for t in _TOKEN.findall(query.lower()) if len(t) > 2 and t not in _STOP]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        # bm25 weights per column: chunk_id, title, header, body
        rows = self.db.execute(
            "SELECT chunk_id, bm25(lore_fts, 0, 4.0, 2.0, 1.0) AS s FROM lore_fts "
            "WHERE lore_fts MATCH ? ORDER BY s LIMIT ?",
            (match, k),
        ).fetchall()
        return [(cid, -s) for cid, s in rows]


_STOP = set("""
the and for are was were who what when where why how which this that these those with from into about
have has had not but you your they them their his her its our out any can could would should will
did does tell know more some there here than then also just like very much many been being
cool fact facts interesting something anything thing things lore random fun neat weird surprising
share please give little awesome info information
""".split())
