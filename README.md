# IssueMemory

[![CI](https://github.com/divinecodes1/issue-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/divinecodes1/issue-memory/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-issue--memory.onrender.com-1f4fff)](https://issue-memory.onrender.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**Live demo:** [issue-memory.onrender.com](https://issue-memory.onrender.com) (search UI) · [/docs](https://issue-memory.onrender.com/docs) (API). It runs on Render's free tier with the 600-issue demo corpus and the lightweight hashing embedder. It sleeps when idle, so the first request takes about a minute. Answer generation needs a Claude or NVIDIA NIM API key and is off.

Known-issue RAG for a GPU driver / game test lab. Given a failure report, it answers one question:
*have we seen this before, and was it fixed?* It answers from NVIDIA driver release notes and from
GitHub issues of projects like DXVK and vkd3d-proton. The core of the project is the
**evaluation harness and feedback loop** rather than the chat layer.

```
 release-note PDFs ─┐                          ┌─ BM25 (rank_bm25, version-aware tokenizer) ─┐
 GitHub issues ─────┼─► issues.jsonl ─► index ─┤                                             ├─ weighted RRF ─► reranker ─► top-k
                    │                          └─ dense (bge-small / pgvector HNSW) ──────────┘   (+ feedback prior)  (cross-encoder
                    │                                                                                                  or Claude)
 review UI 👍/👎 ───► feedback.sqlite ─► tune (grid search on train split) ─► retrieval_config.json
 golden set ────────► eval: recall@k, MRR, nDCG, paired bootstrap, schema validity, citation precision, faithfulness
 human labels ──────► judge calibration (Cohen's κ)            daily digest ─► Slack / email
```

## Data sources

```bash
issuememory ingest-github --max 1500          # doitsujin/dxvk + HansKristian-Work/vkd3d-proton (set GITHUB_TOKEN)
issuememory ingest-nvidia path/to/release-note-pdfs/
```

The NVIDIA parser reads the *Open Issues* and *Fixed Issues in Version X* sections. Each item is keyed
by its bracketed bug number, so the same bug can move from open to fixed across releases.
Game tags such as `[Game Name]` become labels.

A run of `ingest-github --max 300` while building this project pulled 600 real issues.
`data/` is git-ignored, so re-run it to rebuild the corpus.

## Retrieval

- **BM25.** The tokenizer keeps `566.14`, `vkd3d-proton` and `VK_ERROR_DEVICE_LOST` whole, and also indexes their parts.
- **Dense.** Set `ISSUEMEMORY_EMBEDDER=bge` (`pip install ".[embeddings]"`) for BAAI/bge-small-en-v1.5
  with the query instruction. Set `ISSUEMEMORY_PG=postgresql://…` to store vectors in pgvector (HNSW, cosine).
  The default `hashing` embedder is a **lexical baseline with no dependencies, not a semantic model**.
  It keeps tests and CI fast. Report real numbers with `bge`.
- **Fusion.** Weighted Reciprocal Rank Fusion (k = 60). It fuses ranks, not scores, because BM25
  and cosine scores aren't on comparable scales.
- **Reranking** of the top 20, by either `cross-encoder` (bge-reranker-base) or `claude`. The Claude
  option grades each candidate 0–3 with structured output; ids it invents are ignored.
- **Feedback prior.** A 👍/👎 on (query, issue) shifts that issue's score for *similar* queries
  (token Jaccard ≥ 0.25), squashed with tanh. Its weight `w_feedback` is tuned like any other parameter.

## Evaluation harness

```bash
issuememory draft-golden --n 150         # Claude drafts realistic failure reports -> eval/golden_draft.jsonl (reviewed=false)
# review every item by hand: fix wording, add other relevant ids, set reviewed=true -> eval/golden.jsonl
issuememory eval                          # bm25 / dense / hybrid / tuned ablation on all + held-out test split
issuememory eval --rerank claude --llm    # + reranking and the generation metrics (calls Claude; prints the call count first)
issuememory tune --write                  # grid search on the train split (+ feedback positives), report on test
issuememory calibrate-judge               # LLM judge vs eval/human_labels.jsonl -> accuracy, κ, precision/recall
```

| metric | how it's computed |
|---|---|
| recall@k, hit@k, MRR, nDCG@10 | per question, averaged; 95% bootstrap CI over questions |
| config A vs B | **paired** bootstrap over questions, reporting Δ, CI and P(no gain) |
| schema-validity rate | the answer parsed into `KnownIssueAnswer` **and** passed the validators (cited ids were retrieved, statuses match the source, `is_known_issue` agrees with the matches) |
| citation precision | cited ids that were in the retrieved context |
| answer correctness | `is_known_issue` agrees with the golden label, and a cited id is relevant |
| faithfulness | an LLM judge lists any statement not supported by the context |
| judge calibration | Cohen's κ between the LLM relevance judge and your labels. Trust judged metrics only if κ ≳ 0.6 |

The train/test split is deterministic by question id, and tuning never sees test questions.
Drafted golden items are excluded until a human marks them `reviewed: true`.

## Review UI, API and digest

```bash
ISSUEMEMORY_DATA=data uvicorn issuememory.app:app --port 8100   # http://localhost:8100
```

- `GET /` is the search page with 👍/👎 per result.
- `GET /api/search?q=` is what TriageAgent calls.
- `POST /api/answer` returns a grounded structured answer.
  It uses Claude by default. Set `ISSUEMEMORY_LLM=nim` to use an NVIDIA NIM endpoint instead: NVIDIA's hosted API with `NVIDIA_API_KEY`, or a self-hosted NIM with `NIM_BASE_URL=http://localhost:8000/v1`. `NIM_MODEL` defaults to `nvidia/llama-3.3-nemotron-super-49b-v1.5`. Both backends return the same `KnownIssueAnswer` schema and go through the same validators.
- `POST /api/feedback` and `GET /api/stats` record and summarise votes.

`issuememory digest` posts new and updated issues, newly fixed bugs, vote counts, **queries whose top-3
results were rejected** (candidates for the golden set) and the latest eval headline. It sends to
Slack (`SLACK_WEBHOOK_URL`) or SMTP, and falls back to stdout. Schedule it with cron or the
included GitHub Actions workflow.

## Results

Fill this in from your own runs. The fixture corpus in `tests/fixtures` is **fictional**; it's there for unit tests only.

| config | recall@5 | MRR | n |
|---|---|---|---|
| BM25 | _…_ | _…_ | _150_ |
| dense (bge-small) | | | |
| hybrid (RRF) | | | |
| hybrid + reranker | | | |
| tuned + feedback | | | |

| generation | value |
|---|---|
| schema-validity rate | |
| citation precision | |
| faithfulness | |
| judge κ vs human labels (n = …) | |

## Design decisions

The key design decisions, with their context and trade-offs, are recorded as [architecture decision records](docs/adr/).
