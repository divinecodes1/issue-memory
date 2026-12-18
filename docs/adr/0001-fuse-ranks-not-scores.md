# 1. Fuse rankings with weighted RRF, not raw scores

Status: Accepted · recorded December 2026, when the decision was implemented.

## Context

Hybrid retrieval combines BM25 and dense cosine similarity. Their scores are on unrelated scales, so adding or averaging them lets one retriever dominate depending on the query.

## Decision

Results are fused with weighted Reciprocal Rank Fusion (k = 60). The per-retriever weights are tuned on the training split like any other parameter.

## Consequences

- Fusion is robust to score scale and needs no normalisation step.
- Information about how much better the top hit is gets discarded; the reranker over the top 20 recovers fine-grained ordering.
