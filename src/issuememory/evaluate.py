"""Evaluation harness.

Retrieval (no LLM, free, deterministic):
  recall@k   |relevant ∩ top-k| / |relevant|, averaged over questions
  hit@k      share of questions with >= 1 relevant issue in top-k
  MRR        mean of 1 / rank of the first relevant issue (0 if none in top `depth`)
  nDCG@10    binary relevance
  95% CIs by bootstrapping over questions, and a paired bootstrap for "config B - config A".

Generation (calls Claude; opt-in with --llm, cost is printed first):
  schema-validity rate   parsed into KnownIssueAnswer AND all validators pass
  citation precision     cited ids that were in the retrieved context
  answer correctness     is_known_issue agrees with the golden label, and a cited id is relevant
  faithfulness           LLM judge: is every statement in the summary supported by the context?

Judge calibration:
  The relevance judge (LLM-as-judge, 0-3 scale binarised at >= 2) is compared with your own labels
  (eval/human_labels.jsonl) -> accuracy, Cohen's kappa, judge precision/recall. Only trust judged metrics
  when kappa is reasonable (>= 0.6 is a common bar).
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from .models import GoldenItem, read_jsonl
from .retrieve import RetrievalConfig, Retriever

KS = (1, 3, 5, 10)


# ------------------------------------------------------------------ retrieval metrics

def per_question(ranked: list[str], relevant: set[str], depth: int = 50) -> dict[str, float]:
    out = {}
    for k in KS:
        top = ranked[:k]
        out[f"recall@{k}"] = len(set(top) & relevant) / len(relevant)
        out[f"hit@{k}"] = float(bool(set(top) & relevant))
    rr = 0.0
    for i, d in enumerate(ranked[:depth], start=1):
        if d in relevant:
            rr = 1.0 / i
            break
    out["mrr"] = rr
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(ranked[:10], start=1) if d in relevant)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), 10) + 1))
    out["ndcg@10"] = dcg / idcg if idcg else 0.0
    return out


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


@dataclass
class RetrievalReport:
    name: str
    n: int
    metrics: dict[str, float]
    ci: dict[str, tuple[float, float]]
    per_q: list[dict]


def eval_retrieval(retriever: Retriever, golden: list[GoldenItem], cfg: RetrievalConfig, name: str,
                   rerank: bool = True) -> RetrievalReport:
    rows = []
    for g in golden:
        ranked = [h.id for h in retriever.search(g.question, k=50, cfg=cfg, rerank=rerank)]
        m = per_question(ranked, set(g.relevant_ids))
        rows.append({"qid": g.qid, **m, "top5": ranked[:5]})
    keys = [k for k in rows[0] if k not in ("qid", "top5")] if rows else []
    metrics = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    ci = {k: bootstrap_ci([r[k] for r in rows]) for k in ("recall@5", "mrr")} if rows else {}
    return RetrievalReport(name, len(rows), metrics, ci, rows)


def paired_delta(a: RetrievalReport, b: RetrievalReport, metric: str = "recall@5", n: int = 5000) -> dict:
    """Paired bootstrap over questions for b - a. p is the share of resamples where b <= a."""
    da = {r["qid"]: r[metric] for r in a.per_q}
    diffs = np.array([r[metric] - da[r["qid"]] for r in b.per_q if r["qid"] in da])
    if diffs.size == 0:
        return {}
    rng = np.random.default_rng(1)
    means = diffs[rng.integers(0, diffs.size, (n, diffs.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"metric": metric, "delta": float(diffs.mean()), "ci": (float(lo), float(hi)),
            "p_b_not_better": float((means <= 0).mean())}


def ablation(retriever: Retriever, golden: list[GoldenItem], base: RetrievalConfig) -> list[RetrievalReport]:
    configs = [("bm25", replace(base, mode="bm25", rerank="none")),
               ("dense", replace(base, mode="dense", rerank="none")),
               ("hybrid", replace(base, mode="hybrid", rerank="none"))]
    if base.rerank != "none":
        configs.append((f"hybrid+{base.rerank}", replace(base, mode="hybrid")))
    return [eval_retrieval(retriever, golden, c, n, rerank=c.rerank != "none") for n, c in configs]


def split(golden: list[GoldenItem], test_frac: float = 0.3, seed: int = 0) -> tuple[list[GoldenItem], list[GoldenItem]]:
    """Deterministic split by qid so tuning never sees the test questions."""
    items = sorted(golden, key=lambda g: g.qid)
    random.Random(seed).shuffle(items)
    n_test = max(1, int(len(items) * test_frac))
    return items[n_test:], items[:n_test]


# ------------------------------------------------------------------ tuning (feedback loop)

def tune(retriever: Retriever, train: list[GoldenItem], base: RetrievalConfig, metric: str = "mrr") -> tuple[RetrievalConfig, float]:
    best, best_score = base, -1.0
    for w_b in (0.5, 1.0, 1.5, 2.0):
        for w_d in (0.5, 1.0, 1.5, 2.0):
            for k in (10, 30, 60):
                for w_f in ((0.0, 1.0, 3.0, 6.0) if retriever.feedback_prior else (0.0,)):
                    cfg = replace(base, mode="hybrid", w_bm25=w_b, w_dense=w_d, rrf_k=k, w_feedback=w_f, rerank="none")
                    s = eval_retrieval(retriever, train, cfg, "tune", rerank=False).metrics[metric]
                    if s > best_score + 1e-9:
                        best, best_score = cfg, s
    return replace(best, rerank=base.rerank, rerank_top=base.rerank_top), best_score


# ------------------------------------------------------------------ LLM judge + calibration

class RelevanceGrade(BaseModel):
    relevance: int = Field(description="0 unrelated, 1 same area, 2 likely the same issue, 3 definitely the same issue")
    reason: str


class FaithfulnessVerdict(BaseModel):
    supported: bool = Field(description="True if every factual statement in the answer is supported by the context")
    unsupported_statements: list[str]


JUDGE_MODEL = os.getenv("ISSUEMEMORY_JUDGE_MODEL", "claude-opus-5-5")


def _client():
    import anthropic

    return anthropic.Anthropic()


def judge_relevance(question: str, issue_text: str, client=None) -> RelevanceGrade | None:
    client = client or _client()
    r = client.beta.messages.parse(
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        model=JUDGE_MODEL, max_tokens=2000, output_config={"effort": "low"},
        system="You are grading search results for a known-issue database in a GPU driver test lab. Is the issue "
               "the same problem as the report? Same symptom AND same component/game/API matter; similar wording "
               "alone does not.",
        messages=[{"role": "user", "content": f"Report:\n{question}\n\nIssue:\n{issue_text}"}],
        output_format=RelevanceGrade)
    return r.parsed_output


def judge_faithfulness(answer_text: str, context: str, client=None) -> FaithfulnessVerdict | None:
    client = client or _client()
    r = client.beta.messages.parse(
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        model=JUDGE_MODEL, max_tokens=4000, output_config={"effort": "medium"},
        system="Check whether an answer is fully supported by the given context. List each statement that is not "
               "directly supported (invented versions, fixes, ids, or causes count as unsupported).",
        messages=[{"role": "user", "content": f"<context>\n{context}\n</context>\n\n<answer>\n{answer_text}\n</answer>"}],
        output_format=FaithfulnessVerdict)
    return r.parsed_output


def cohens_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa1, pb1 = sum(a) / n, sum(b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def calibrate_judge(labels: list[dict], issues: dict, judge=judge_relevance) -> dict:
    """labels: [{"question": ..., "issue_id": ..., "label": 0|1}] written by a human."""
    human, model, rows = [], [], []
    for lb in labels:
        g = judge(lb["question"], issues[lb["issue_id"]].text(1500))
        if g is None:
            continue
        j = int(g.relevance >= 2)
        human.append(int(lb["label"]))
        model.append(j)
        rows.append({**lb, "judge": g.relevance, "reason": g.reason})
    tp = sum(h and m for h, m in zip(human, model))
    fp = sum((not h) and m for h, m in zip(human, model))
    fn = sum(h and (not m) for h, m in zip(human, model))
    return {
        "n": len(human),
        "accuracy": sum(h == m for h, m in zip(human, model)) / len(human) if human else float("nan"),
        "kappa": cohens_kappa(human, model),
        "judge_precision": tp / (tp + fp) if tp + fp else float("nan"),
        "judge_recall": tp / (tp + fn) if tp + fn else float("nan"),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": len(human) - tp - fp - fn},
        "rows": rows,
    }


# ------------------------------------------------------------------ generation eval

def eval_generation(retriever: Retriever, golden: list[GoldenItem], k: int = 5, with_judge: bool = True,
                    answer_fn=None, faith_fn=None) -> dict:
    from .answer import answer as default_answer
    from .answer import context_block

    answer_fn = answer_fn or default_answer
    faith_fn = faith_fn or judge_faithfulness
    n = valid = correct = faithful = judged = 0
    cited = cited_ok = 0
    rows = []
    for g in golden:
        hits = retriever.search(g.question, k=k)
        n += 1
        ans, problems = answer_fn(g.question, hits)
        ok = ans is not None and not problems
        valid += ok
        row = {"qid": g.qid, "schema_valid": ok, "problems": problems}
        if ans is not None:
            ids = [m.issue_id for m in ans.matches]
            cited += len(ids)
            cited_ok += sum(i in {h.id for h in hits} for i in ids)
            rel = set(g.relevant_ids)
            should_match = bool(rel & {h.id for h in hits})
            is_correct = (ans.is_known_issue and bool(rel & set(ids))) or (not ans.is_known_issue and not should_match)
            correct += is_correct
            row.update(is_known_issue=ans.is_known_issue, cited=ids, correct=is_correct)
            if with_judge:
                v = faith_fn(ans.summary + "\n" + "\n".join(m.why for m in ans.matches), context_block(hits))
                if v is not None:
                    judged += 1
                    faithful += v.supported
                    row["faithful"] = v.supported
                    row["unsupported"] = v.unsupported_statements
        rows.append(row)
    return {
        "n": n,
        "schema_validity_rate": valid / n if n else float("nan"),
        "citation_precision": cited_ok / cited if cited else float("nan"),
        "answer_correctness": correct / n if n else float("nan"),
        "faithfulness_rate": faithful / judged if judged else None,
        "rows": rows,
    }


def load_golden(path: str | Path, include_unreviewed: bool = False) -> list[GoldenItem]:
    items = read_jsonl(path, GoldenItem)
    return [g for g in items if g.reviewed or include_unreviewed]


def report_markdown(reports: list[RetrievalReport], deltas: list[dict] | None = None) -> str:
    cols = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr", "ndcg@10"]
    lines = ["| config | n | " + " | ".join(cols) + " | recall@5 95% CI |", "|" + "---|" * (len(cols) + 3)]
    for r in reports:
        ci = r.ci.get("recall@5", (0, 0))
        lines.append(f"| {r.name} | {r.n} | " + " | ".join(f"{r.metrics[c]:.3f}" for c in cols)
                     + f" | [{ci[0]:.2f}, {ci[1]:.2f}] |")
    for d in deltas or []:
        if d:
            lines.append(f"\n{d['label']}: Δ{d['metric']} = {d['delta']:+.3f} "
                         f"(95% CI [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}], P(no gain) = {d['p_b_not_better']:.3f})")
    return "\n".join(lines)


def save_report(path: str | Path, payload: dict) -> None:
    def enc(o):
        if isinstance(o, RetrievalReport):
            return asdict(o)
        return str(o)

    Path(path).write_text(json.dumps(payload, indent=2, default=enc))
