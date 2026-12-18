# 3. Tune on a train split, report on a held-out test split

Status: Accepted · recorded December 2026, when the decision was implemented.

## Context

Retrieval has many knobs (fusion weights, rerank depth, feedback weight). Tuning and reporting on the same questions overstates quality.

## Decision

The golden set is split deterministically by question id. `tune` grid-searches only on the train split; `eval` reports on test with paired bootstrap confidence intervals, and the LLM judge is calibrated against human labels (Cohen's κ).

## Consequences

- Reported gains are smaller but credible.
- The golden set needs a human review pass (`reviewed=true`) before it counts.
