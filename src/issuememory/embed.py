"""Embedders.

  hashing   (default, zero dependencies) feature-hashed word uni/bi-grams + char 4-grams, L2-normalised.
            A lexical baseline, not a semantic model. Use it for tests/CI and as an ablation row.
  bge       BAAI/bge-small-en-v1.5 via sentence-transformers (pip install "issue-memory[embeddings]").
            Queries get the BGE instruction prefix, as the model card recommends.

Pick with ISSUEMEMORY_EMBEDDER=hashing|bge or an explicit model name for sentence-transformers.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+(?:[._][a-z0-9]+)*")


class Embedder(Protocol):
    name: str
    dim: int

    def embed_docs(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dim: int = 2048):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str):
        t = text.lower()
        words = TOKEN.findall(t)
        feats = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
        squashed = " ".join(words)
        feats += [squashed[i:i + 4] for i in range(max(0, len(squashed) - 3))]
        return feats

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for f in self._features(text):
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_docs(self, texts):
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text):
        return self._vec(text)


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", query_prefix: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)
        self.name = model
        self.dim = self.model.get_sentence_embedding_dimension()
        self.query_prefix = query_prefix if query_prefix is not None else (
            "Represent this sentence for searching relevant passages: " if "bge" in model.lower() else "")

    def embed_docs(self, texts):
        return self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=len(texts) > 500)

    def embed_query(self, text):
        return self.model.encode([self.query_prefix + text], normalize_embeddings=True)[0]


def get_embedder(name: str | None = None) -> Embedder:
    name = name or os.getenv("ISSUEMEMORY_EMBEDDER", "hashing")
    if name == "hashing":
        return HashingEmbedder()
    if name == "bge":
        return SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
    return SentenceTransformerEmbedder(name)
