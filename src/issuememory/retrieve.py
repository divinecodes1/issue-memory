"""Hybrid retrieval: BM25 + dense, fused with weighted Reciprocal Rank Fusion, then an optional reranker.

RRF(d) = sum_s  w_s / (k + rank_s(d))     (Cormack et al., 2009)
Rank fusion is used instead of score fusion because BM25 and cosine scores live on different scales.
Feedback (thumbs up/down from the review UI) adds a small per (query-cluster, issue) prior.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from .embed import Embedder, get_embedder
from .index import BM25Index, dense_index
from .models import Issue, read_jsonl

Mode = Literal["bm25", "dense", "hybrid"]


@dataclass
class RetrievalConfig:
    mode: Mode = "hybrid"
    w_bm25: float = 1.0
    w_dense: float = 1.0
    rrf_k: int = 60
    candidates: int = 50          # per retriever, before fusion
    rerank: str = "none"          # none | cross-encoder | claude
    rerank_top: int = 20          # how many fused candidates the reranker sees
    w_feedback: float = 0.0       # weight of the feedback prior (tuned by `issuememory tune`)
    status_boost: dict[str, float] = field(default_factory=dict)  # e.g. {"open": 0.002}

    @classmethod
    def load(cls, path: str | Path | None) -> "RetrievalConfig":
        if path and Path(path).exists():
            return cls(**json.loads(Path(path).read_text()))
        return cls()

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))


@dataclass
class Hit:
    id: str
    score: float
    issue: Issue
    ranks: dict[str, int] = field(default_factory=dict)


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]: ...


class CrossEncoderReranker:
    def __init__(self, model: str = "BAAI/bge-reranker-base"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)

    def rerank(self, query, hits):
        scores = self.model.predict([(query, h.issue.text(1200)) for h in hits])
        for h, s in zip(hits, scores):
            h.score = float(s)
        return sorted(hits, key=lambda h: h.score, reverse=True)


class _Graded(BaseModel):
    id: str
    relevance: int = Field(description="0 = unrelated, 1 = same area, 2 = likely the same issue, 3 = definitely the same issue")


class _Ranking(BaseModel):
    ranking: list[_Graded]


class ClaudeReranker:
    """Listwise reranking with Claude. Ids it returns that weren't candidates are ignored."""

    def __init__(self, model: str | None = None):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or os.getenv("ISSUEMEMORY_MODEL", "claude-opus-5-5")

    def rerank(self, query, hits):
        docs = "\n\n".join(f"<issue id=\"{h.id}\">\n{h.issue.text(800)}\n</issue>" for h in hits)
        resp = self.client.beta.messages.parse(
            model=self.model, max_tokens=4000,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "low"},
            system="You grade how well known issues match a reported problem from a GPU driver / game test lab. "
                   "Grade every candidate. Judge by symptom, affected component/game/API and version, not by wording.",
            messages=[{"role": "user", "content": f"Reported problem:\n{query}\n\nCandidates:\n{docs}"}],
            output_format=_Ranking)
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            return hits
        grade = {g.id: g.relevance for g in resp.parsed_output.ranking}
        base = {h.id: i for i, h in enumerate(hits)}
        # sort by grade, tie-break with the fused order so ungraded items keep their place
        return sorted(hits, key=lambda h: (-grade.get(h.id, -1), base[h.id]))


def make_reranker(name: str) -> Reranker | None:
    if name == "none":
        return None
    if name == "cross-encoder":
        return CrossEncoderReranker()
    if name == "claude":
        return ClaudeReranker()
    raise ValueError(name)


def rrf(rankings: dict[str, list[str]], weights: dict[str, float], k: int) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, ids in rankings.items():
        w = weights.get(name, 1.0)
        for rank, doc in enumerate(ids, start=1):
            out[doc] = out.get(doc, 0.0) + w / (k + rank)
    return out


class Retriever:
    def __init__(self, issues: list[Issue], cfg: RetrievalConfig | None = None, *, embedder: Embedder | None = None,
                 cache_dir: str | Path | None = None, feedback_prior=None, reranker: Reranker | None = None):
        self.cfg = cfg or RetrievalConfig()
        self.issues = {i.id: i for i in issues}
        self.bm25 = BM25Index(issues)
        # always built, so search(cfg=...) can switch modes (the eval harness compares them)
        self.dense = dense_index(issues, embedder or get_embedder(), cache_dir)
        self.feedback_prior = feedback_prior  # callable(query, issue_id) -> float in [-1, 1]
        self.reranker = reranker if reranker is not None else make_reranker(self.cfg.rerank)

    @classmethod
    def from_dir(cls, data_dir: str | Path, cfg: RetrievalConfig | None = None, **kw) -> "Retriever":
        data_dir = Path(data_dir)
        issues = read_jsonl(data_dir / "issues.jsonl", Issue)
        cfg = cfg or RetrievalConfig.load(data_dir / "retrieval_config.json")
        return cls(issues, cfg, cache_dir=data_dir / "index", **kw)

    def search(self, query: str, k: int = 10, cfg: RetrievalConfig | None = None, rerank: bool = True) -> list[Hit]:
        cfg = cfg or self.cfg
        rankings: dict[str, list[str]] = {}
        if cfg.mode in ("bm25", "hybrid"):
            rankings["bm25"] = [d for d, _ in self.bm25.search(query, cfg.candidates)]
        if cfg.mode in ("dense", "hybrid"):
            rankings["dense"] = [d for d, _ in self.dense.search(query, cfg.candidates)]
        fused = rrf(rankings, {"bm25": cfg.w_bm25, "dense": cfg.w_dense}, cfg.rrf_k)
        if self.feedback_prior and cfg.w_feedback:
            for d in fused:
                fused[d] += cfg.w_feedback * self.feedback_prior(query, d) / cfg.rrf_k
        for d in fused:
            fused[d] += cfg.status_boost.get(self.issues[d].status, 0.0)
        order = sorted(fused, key=fused.get, reverse=True)
        hits = [Hit(d, fused[d], self.issues[d],
                    {n: ids.index(d) + 1 for n, ids in rankings.items() if d in ids}) for d in order]
        if rerank and self.reranker and cfg.rerank != "none":
            head = self.reranker.rerank(query, hits[: cfg.rerank_top])
            hits = head + hits[cfg.rerank_top:]
        return hits[:k]
