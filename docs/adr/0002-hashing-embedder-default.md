# 2. Default to a dependency-free hashing embedder

Status: Accepted · recorded December 2026, when the decision was implemented.

## Context

bge-small needs PyTorch and several hundred MB of RAM. That makes CI slow and does not fit a free 512 MB host for the public demo.

## Decision

The default embedder is a hashing vectoriser with no dependencies. `ISSUEMEMORY_EMBEDDER=bge` switches to BAAI/bge-small-en-v1.5 (optionally stored in pgvector with HNSW). The README states that the hashing embedder is a lexical baseline, not a semantic model.

## Consequences

- Tests and the live demo stay fast and cheap.
- The demo's dense results are weaker than production would be; real numbers must be reported with `bge`.
