"""Thumbs up/down feedback from the review UI, and the prior derived from it.

Stored in SQLite (stdlib). The prior for (query, issue) is the vote-weighted similarity between the new
query and past queries that voted on that issue, squashed to [-1, 1] - so a 👍 on "flicker with DLSS FG in
566.14" helps the paraphrase "frame generation flickering" but not an unrelated query.
"""

from __future__ import annotations

import math
import sqlite3
import time
from pathlib import Path

from .index import tokenize

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  query TEXT NOT NULL,
  issue_id TEXT NOT NULL,
  vote INTEGER NOT NULL CHECK (vote IN (-1, 1)),
  rank INTEGER,
  user TEXT
);
CREATE INDEX IF NOT EXISTS feedback_issue ON feedback(issue_id);
"""


class FeedbackStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)
        self._cache = None

    def _conn(self):
        return sqlite3.connect(self.path)

    def add(self, query: str, issue_id: str, vote: int, rank: int | None = None, user: str | None = None) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO feedback (ts, query, issue_id, vote, rank, user) VALUES (?,?,?,?,?,?)",
                      (time.time(), query.strip(), issue_id, 1 if vote > 0 else -1, rank, user))
        self._cache = None

    def all(self, since: float = 0.0) -> list[dict]:
        with self._conn() as c:
            c.row_factory = sqlite3.Row
            return [dict(r) for r in c.execute("SELECT * FROM feedback WHERE ts >= ? ORDER BY ts", (since,))]

    def _entries(self):
        if self._cache is None:
            self._cache = [(set(tokenize(r["query"])), r["issue_id"], r["vote"]) for r in self.all()]
        return self._cache

    def prior(self, query: str, issue_id: str, min_sim: float = 0.25) -> float:
        q = set(tokenize(query))
        if not q:
            return 0.0
        total = 0.0
        for toks, iid, vote in self._entries():
            if iid != issue_id or not toks:
                continue
            sim = len(q & toks) / len(q | toks)
            if sim >= min_sim:
                total += vote * sim
        return math.tanh(total)

    def positives(self) -> dict[str, set[str]]:
        """query -> issue ids with net-positive votes (used as extra tuning data)."""
        net: dict[tuple[str, str], int] = {}
        for r in self.all():
            net[(r["query"], r["issue_id"])] = net.get((r["query"], r["issue_id"]), 0) + r["vote"]
        out: dict[str, set[str]] = {}
        for (q, iid), v in net.items():
            if v > 0:
                out.setdefault(q, set()).add(iid)
        return out
