"""Indexes: BM25 (rank_bm25), dense (in-memory numpy or Postgres/pgvector), persisted next to the corpus."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .embed import Embedder
from .models import Issue

# Keep version numbers ("566.14"), API names ("d3d12"), bug ids and file names whole.
_TOK = re.compile(r"[a-z0-9]+(?:[._\-][a-z0-9]+)*")
STOP = frozenset("a an the and or of to in on for with is are was were be been it this that when after from "
                 "by at as if may can will not no but some".split())


def tokenize(text: str) -> list[str]:
    toks = []
    for t in _TOK.findall(text.lower()):
        if t in STOP:
            continue
        toks.append(t)
        if any(c in t for c in "._-"):  # also index the parts: "vkd3d-proton" -> vkd3d, proton
            toks += [p for p in re.split(r"[._\-]", t) if p and p not in STOP]
    return toks


class BM25Index:
    def __init__(self, issues: list[Issue], k1: float = 1.2, b: float = 0.75):
        self.ids = [i.id for i in issues]
        self.bm25 = BM25Okapi([tokenize(i.text()) for i in issues], k1=k1, b=b) if issues else None

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top if scores[i] > 0]


class DenseIndex:
    """Exact cosine search over normalised vectors. Fine up to ~1e6 docs; use pgvector beyond that."""

    def __init__(self, ids: list[str], vectors: np.ndarray, embedder: Embedder):
        self.ids, self.vectors, self.embedder = ids, vectors.astype(np.float32), embedder

    @classmethod
    def build(cls, issues: list[Issue], embedder: Embedder) -> "DenseIndex":
        return cls([i.id for i in issues], embedder.embed_docs([i.text() for i in issues]), embedder)

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        sims = self.vectors @ self.embedder.embed_query(query).astype(np.float32)
        top = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in top]

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        (folder / "vectors.json").write_text(json.dumps({"ids": self.ids, "embedder": self.embedder.name}))

    @classmethod
    def load(cls, folder: str | Path, embedder: Embedder) -> "DenseIndex | None":
        folder = Path(folder)
        meta_p = folder / "vectors.json"
        if not meta_p.exists():
            return None
        meta = json.loads(meta_p.read_text())
        if meta["embedder"] != embedder.name:
            return None  # stale: built with another model
        return cls(meta["ids"], np.load(folder / "vectors.npy"), embedder)


class PgVectorIndex:
    """Dense search in Postgres with the pgvector extension (HNSW, cosine).

    ISSUEMEMORY_PG=postgresql://user:pw@host/db  -  pip install "issue-memory[pgvector]"
    """

    def __init__(self, dsn: str, embedder: Embedder, table: str = "issue_vectors"):
        import psycopg
        from pgvector.psycopg import register_vector

        self.embedder, self.table = embedder, table
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (id text PRIMARY KEY, embedder text, "
                          f"embedding vector({embedder.dim}))")
        self.conn.execute(f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} "
                          f"USING hnsw (embedding vector_cosine_ops)")

    def upsert(self, issues: list[Issue], batch: int = 256) -> None:
        for s in range(0, len(issues), batch):
            chunk = issues[s:s + batch]
            vecs = self.embedder.embed_docs([i.text() for i in chunk])
            with self.conn.cursor() as cur:
                cur.executemany(
                    f"INSERT INTO {self.table} (id, embedder, embedding) VALUES (%s, %s, %s) "
                    f"ON CONFLICT (id) DO UPDATE SET embedder = EXCLUDED.embedder, embedding = EXCLUDED.embedding",
                    [(i.id, self.embedder.name, v) for i, v in zip(chunk, vecs)])

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        q = self.embedder.embed_query(query)
        rows = self.conn.execute(
            f"SELECT id, 1 - (embedding <=> %s) AS sim FROM {self.table} WHERE embedder = %s "
            f"ORDER BY embedding <=> %s LIMIT %s", (q, self.embedder.name, q, k)).fetchall()
        return [(r[0], float(r[1])) for r in rows]


def dense_index(issues: list[Issue], embedder: Embedder, cache_dir: str | Path | None):
    if dsn := os.getenv("ISSUEMEMORY_PG"):
        idx = PgVectorIndex(dsn, embedder)
        return idx
    if cache_dir:
        cached = DenseIndex.load(cache_dir, embedder)
        if cached is not None and cached.ids == [i.id for i in issues]:
            return cached
    idx = DenseIndex.build(issues, embedder)
    if cache_dir:
        idx.save(cache_dir)
    return idx
