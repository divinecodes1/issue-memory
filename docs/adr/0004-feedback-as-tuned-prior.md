# 4. Treat user feedback as a tuned prior, not a hard override

Status: Accepted · recorded December 2026, when the decision was implemented.

## Context

Reviewers mark results 👍/👎. Applying feedback only to the exact query helps nobody else; applying it globally lets one vote distort unrelated searches.

## Decision

A vote on (query, issue) shifts that issue's score for similar queries (token Jaccard ≥ 0.25), squashed with tanh. Its weight `w_feedback` is tuned on the train split.

## Consequences

- Feedback generalises to near-duplicate reports.
- The effect is bounded and measurable, and can be tuned to zero if it does not help.
