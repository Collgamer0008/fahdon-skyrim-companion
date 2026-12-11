"""World store: everything derived from the player's game files, cached on disk.

Layout (per game install, %LOCALAPPDATA%\\LLMCompanion\\world\\<install id>\\):
  world.db      SQLite: meta, quests (JSON), entity gazetteer, lore chunks, FTS5 keyword index
  forms.npz     sorted form-index arrays (~1M records)
  vectors.npy   fp16 lore embeddings, row i = chunk with ord i

The cache is valid while the fingerprint matches: schema version, language, embedding model,
load order, and size/mtime of every plugin and archive. Otherwise it is rebuilt (~10 s plus
embedding of new passages; embeddings themselves are cached by content hash).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..formats.gamedata import GameData
from ..lore.corpus import Chunk, chunk_document
from ..lore.uesp import load_pack
from ..lore.index import Embedder, LoreIndex, build_chunks
from ..lore.keyword_index import KeywordIndex
from .forms import FormArrays, FormIndex, build_form_arrays
from .quests import QuestDef, load_quests, quest_from_dict, quest_to_dict

SCHEMA_VERSION = 2          # 2: entities distinguish unique NPCs ("npc") from generic ones ("npc_generic")
NPC_UNIQUE = 0x20           # ACBS flag
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
ROOT = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "LLMCompanion" / "world"
# Optional UESP lore pack (built by tools/build_uesp_pack.py from a UESP dump). Included when present.
UESP_PACK = ROOT.parent / "packs" / "uesp_lore.jsonl.gz"

ENTITY_TYPES = {"NPC_": "npc", "LCTN": "location", "FACT": "faction", "BOOK": "book", "WRLD": "worldspace"}


@dataclass
class Entity:
    formkey: tuple[str, int]
    kind: str
    editor_id: str | None
    name: str


class World:
    """Loaded world: game data access + cached derived knowledge."""

    def __init__(self, gd: GameData, load_order: list[str], forms: FormIndex,
                 quests: dict[tuple[str, int], QuestDef], entities: list[Entity], lore: LoreIndex,
                 build_seconds: float, from_cache: bool):
        self.gd = gd
        self.load_order = load_order
        self.forms = forms
        self.quests = quests
        self.entities = entities
        self.lore = lore
        self.build_seconds = build_seconds
        self.from_cache = from_cache


def fingerprint(gd: GameData, load_order: list[str]) -> str:
    h = hashlib.sha256()
    h.update(f"{SCHEMA_VERSION}|{gd.language}|{EMBED_MODEL}|".encode())
    files = [gd.data_dir / n for n in load_order] + sorted(gd.data_dir.glob("*.bsa")) + [UESP_PACK]
    for f in files:
        try:
            st = f.stat()
            h.update(f"{f.name.lower()}|{st.st_size}|{st.st_mtime_ns};".encode())
        except FileNotFoundError:
            h.update(f"{f.name.lower()}|missing;".encode())
    return h.hexdigest()


def _install_dir(gd: GameData) -> Path:
    return Path(hashlib.sha1(str(gd.data_dir.resolve()).lower().encode()).hexdigest()[:12])


def _extract_entities(gd: GameData, load_order: list[str], quests: dict) -> list[Entity]:
    found: dict[tuple[str, int], Entity] = {}
    for name in load_order:
        plugin = gd.plugin(name)
        if plugin is None:
            continue
        for rec in plugin.records(set(ENTITY_TYPES)):
            full = gd.lstring(plugin, rec.first("FULL"))
            if not full:
                continue
            edid = rec.first("EDID")
            fk = plugin.formkey(rec.formid)
            kind = ENTITY_TYPES[rec.type]
            if kind == "npc":
                # The game flags named characters as Unique; bandits, guards and skeevers aren't.
                acbs = rec.first("ACBS")
                if not (acbs and struct.unpack_from("<I", acbs, 0)[0] & NPC_UNIQUE):
                    kind = "npc_generic"
            found[fk] = Entity(fk, kind, edid.split(b"\0")[0].decode("cp1252") if edid else None, full)
    for q in quests.values():
        if q.name:
            found[q.formkey] = Entity(q.formkey, "quest", q.editor_id, q.name)
    return list(found.values())


_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS quest(plugin TEXT, local_id INTEGER, data TEXT, PRIMARY KEY(plugin, local_id));
CREATE TABLE IF NOT EXISTS entity(plugin TEXT, local_id INTEGER, kind TEXT, editor_id TEXT, name TEXT);
CREATE TABLE IF NOT EXISTS chunk(ord INTEGER PRIMARY KEY, id TEXT UNIQUE, plugin TEXT, local_id INTEGER,
    kind TEXT, title TEXT, source_plugin TEXT, part INTEGER, parts INTEGER, body TEXT, header TEXT,
    speaker TEXT, quest TEXT);
"""


class WorldStore:
    def __init__(self, gd: GameData, root: Path | None = None):
        self.gd = gd
        self.dir = (root or ROOT) / _install_dir(gd).name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.dir / "world.db"

    def _connect(self) -> sqlite3.Connection:
        # The app opens the world on a loader thread and searches it from request threads. After the
        # build the connection is only read, and the server serialises requests, so sharing it is safe.
        db = sqlite3.connect(self.db_path, check_same_thread=False)
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(_SCHEMA)
        return db

    def open(self, load_order: list[str], embedder: Embedder | None = None, progress=print) -> World:
        """Load the world from cache, rebuilding first if the game files changed."""
        t0 = time.perf_counter()
        fp = fingerprint(self.gd, load_order)
        db = self._connect()
        row = db.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()
        fresh = row is not None and row[0] == fp and (self.dir / "forms.npz").exists() \
            and (self.dir / "vectors.npy").exists()
        if not fresh:
            self._build(db, load_order, fp, embedder or Embedder(EMBED_MODEL), progress)
        world = self._load(db, load_order, embedder)
        world.build_seconds = time.perf_counter() - t0
        world.from_cache = fresh
        return world

    # ---- build ---------------------------------------------------------------
    def _build(self, db: sqlite3.Connection, load_order: list[str], fp: str, embedder: Embedder, progress) -> None:
        gd = self.gd
        t = time.perf_counter()
        progress("Indexing game records…")
        arrays = build_form_arrays(gd, load_order)
        np.savez(self.dir / "forms.npz", keys=arrays.keys, src=arrays.src, offsets=arrays.offsets)
        forms = FormIndex(gd, arrays=arrays)

        progress("Reading quests…")
        quests = load_quests(gd, load_order)
        progress("Reading names…")
        entities = _extract_entities(gd, load_order, quests)
        progress("Building the lore library…")
        chunks = build_chunks(gd, load_order, forms, quests)
        if UESP_PACK.is_file():
            progress("Adding the UESP lore pack…")
            docs, _info = load_pack(UESP_PACK)
            chunks += [c for d in docs for c in chunk_document(d)]
        progress(f"Embedding {len(chunks)} lore passages (first run takes a few minutes)…")
        vectors = embedder.encode_corpus([c.indexed_text for c in chunks])
        np.save(self.dir / "vectors.npy", vectors)

        with db:
            for table in ("meta", "quest", "entity", "chunk"):
                db.execute(f"DELETE FROM {table}")
            db.executemany("INSERT INTO quest VALUES (?,?,?)",
                           [(fk[0], fk[1], json.dumps(quest_to_dict(q))) for fk, q in quests.items()])
            db.executemany("INSERT INTO entity VALUES (?,?,?,?,?)",
                           [(e.formkey[0], e.formkey[1], e.kind, e.editor_id, e.name) for e in entities])
            db.executemany("INSERT INTO chunk VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           [(i, c.id, c.formkey[0], c.formkey[1], c.kind, c.title, c.plugin, c.part, c.parts,
                             c.text, c.header, c.speaker, c.quest) for i, c in enumerate(chunks)])
            meta = {
                "schema": str(SCHEMA_VERSION), "embed_model": EMBED_MODEL, "load_order": json.dumps(load_order),
                "form_origins": json.dumps(arrays.origins), "form_sources": json.dumps(arrays.sources),
                "globals": json.dumps({k: list(v) for k, v in arrays.globals_by_edid.items()}),
                "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "fingerprint": fp,
            }
            db.executemany("INSERT INTO meta VALUES (?,?)", list(meta.items()))
        KeywordIndex(db).rebuild(chunks)
        progress(f"World built in {time.perf_counter() - t:.1f} s")

    # ---- load ----------------------------------------------------------------
    def _load(self, db: sqlite3.Connection, load_order: list[str], embedder: Embedder | None) -> World:
        gd = self.gd
        meta = dict(db.execute("SELECT key, value FROM meta").fetchall())
        z = np.load(self.dir / "forms.npz")
        arrays = FormArrays(json.loads(meta["form_origins"]), json.loads(meta["form_sources"]),
                            z["keys"], z["src"], z["offsets"],
                            {k: tuple(v) for k, v in json.loads(meta["globals"]).items()})
        forms = FormIndex(gd, arrays=arrays)
        quests = {}
        for plugin, local_id, data in db.execute("SELECT plugin, local_id, data FROM quest"):
            quests[(plugin, local_id)] = quest_from_dict(json.loads(data))
        entities = [Entity((p, i), k, e, n) for p, i, k, e, n in db.execute("SELECT * FROM entity")]
        chunks = [Chunk(cid, (p, i), kind, title, src, part, parts, body, header, speaker, quest)
                  for _o, cid, p, i, kind, title, src, part, parts, body, header, speaker, quest
                  in db.execute("SELECT * FROM chunk ORDER BY ord")]
        vectors = np.load(self.dir / "vectors.npy")
        lore = LoreIndex(chunks, embedder=embedder, keyword=KeywordIndex(db), vectors=vectors)
        return World(gd, load_order, forms, quests, entities, lore, 0.0, True)


def lazy_embedder() -> Embedder:
    """The query embedder loads a model (slow); create it once, only when a lore query arrives."""
    return Embedder(EMBED_MODEL)
