"""issuememory CLI. All commands take --data (default ./data).

  ingest-github [--repo owner/name ...] [--max 1500]
  ingest-nvidia PDF_DIR
  index                                   build/refresh the dense index cache
  search "query" [-k 10]
  draft-golden --n 150                    Claude drafts questions -> eval/golden_draft.jsonl (reviewed=false)
  eval [--golden eval/golden.jsonl] [--rerank claude|cross-encoder] [--llm]
  tune [--golden ...]                     grid-search fusion weights (+ feedback prior) on the train split
  calibrate-judge [--labels eval/human_labels.jsonl]
  digest [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import replace
from pathlib import Path

from . import digest as digest_mod
from . import evaluate as E
from .feedback import FeedbackStore
from .models import GoldenItem, Issue, merge_issues, read_jsonl, write_jsonl
from .retrieve import RetrievalConfig, Retriever


def _issues_path(a) -> Path:
    return Path(a.data) / "issues.jsonl"


def cmd_ingest_github(a):
    from .ingest.github import DEFAULT_REPOS, fetch_repo

    new = []
    for repo in a.repo or DEFAULT_REPOS:
        got = fetch_repo(repo, max_issues=a.max)
        print(f"{repo}: {len(got)} issues")
        new += got
    n = write_jsonl(_issues_path(a), merge_issues(read_jsonl(_issues_path(a), Issue), new))
    print(f"corpus now {n} issues")


def cmd_ingest_nvidia(a):
    from .ingest.nvidia import ingest_dir

    new = ingest_dir(a.pdf_dir)
    print(f"parsed {len(new)} issues ({sum(i.status == 'open' for i in new)} open, "
          f"{sum(i.status == 'fixed' for i in new)} fixed)")
    n = write_jsonl(_issues_path(a), merge_issues(read_jsonl(_issues_path(a), Issue), new))
    print(f"corpus now {n} issues")


def _retriever(a, **kw) -> Retriever:
    fb = FeedbackStore(Path(a.data) / "feedback.sqlite")
    return Retriever.from_dir(a.data, feedback_prior=fb.prior, **kw)


def cmd_index(a):
    r = _retriever(a)
    print(f"indexed {len(r.issues)} issues (embedder: {getattr(r.dense, 'embedder', None) and r.dense.embedder.name})")


def cmd_search(a):
    for rank, h in enumerate(_retriever(a).search(a.query, k=a.k), start=1):
        print(f"{rank:>2}. [{h.issue.status:<6}] {h.id:<38} {h.issue.title[:90]}  {h.ranks}")


def cmd_eval(a):
    golden = E.load_golden(a.golden, a.include_unreviewed)
    if not golden:
        raise SystemExit(f"no reviewed golden items in {a.golden}")
    cfg = RetrievalConfig.load(Path(a.data) / "retrieval_config.json")
    if a.rerank:
        cfg = replace(cfg, rerank=a.rerank)
    r = _retriever(a, cfg=cfg)
    _, test = E.split(golden)
    sets = {"all": golden, "test": test}
    payload: dict = {"golden": a.golden, "n_all": len(golden), "n_test": len(test), "config": cfg.__dict__}
    for name, items in sets.items():
        reports = E.ablation(r, items, cfg)
        tuned = E.eval_retrieval(r, items, cfg, "tuned-config", rerank=cfg.rerank != "none")
        reports.append(tuned)
        bm25 = reports[0]
        deltas = [{**E.paired_delta(bm25, rep), "label": f"{rep.name} vs bm25"} for rep in reports[1:]]
        print(f"\n## {name} questions\n" + E.report_markdown(reports, deltas))
        payload[name] = {"reports": reports, "deltas": deltas}
    best = payload["all"]["reports"][-1]
    payload["headline"] = (f"recall@5 {best.metrics['recall@5']:.2f}, MRR {best.metrics['mrr']:.2f} "
                           f"on {len(golden)} questions ({cfg.mode}, rerank={cfg.rerank})")
    if a.llm:
        n = len(test)
        print(f"\nGeneration eval on {n} test questions: ~{n * 2} Claude calls (answer + faithfulness judge).")
        gen = E.eval_generation(r, test)
        print(json.dumps({k: v for k, v in gen.items() if k != "rows"}, indent=2))
        payload["generation"] = gen
    E.save_report(Path(a.data) / "eval_latest.json", payload)
    print(f"\nsaved {Path(a.data) / 'eval_latest.json'}")


def cmd_tune(a):
    golden = E.load_golden(a.golden, a.include_unreviewed)
    train, test = E.split(golden)
    fb = FeedbackStore(Path(a.data) / "feedback.sqlite")
    # feedback-derived positives become extra training questions (never test questions)
    extra = [GoldenItem(qid=f"fb-{i}", question=q, relevant_ids=sorted(ids))
             for i, (q, ids) in enumerate(fb.positives().items())]
    base = RetrievalConfig.load(Path(a.data) / "retrieval_config.json")
    r = _retriever(a, cfg=base)
    before = E.eval_retrieval(r, test, replace(base, rerank="none"), "before", rerank=False)
    best, score = E.tune(r, train + extra, base)
    after = E.eval_retrieval(r, test, replace(best, rerank="none"), "after", rerank=False)
    print(f"train MRR {score:.3f} with {best}")
    print(E.report_markdown([before, after], [{**E.paired_delta(before, after, "mrr"), "label": "after vs before"}]))
    if a.write:
        best.save(Path(a.data) / "retrieval_config.json")
        print("wrote retrieval_config.json")


def cmd_calibrate(a):
    labels = [json.loads(line) for line in Path(a.labels).read_text(encoding="utf-8").splitlines() if line.strip()]
    issues = {i.id: i for i in read_jsonl(_issues_path(a), Issue)}
    print(f"calibrating judge on {len(labels)} human labels (~{len(labels)} Claude calls)")
    res = E.calibrate_judge(labels, issues)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    (Path(a.data) / "judge_calibration.json").write_text(json.dumps(res, indent=2))


def cmd_draft_golden(a):
    """Claude writes a realistic failure report for sampled issues. A human must review each one."""
    import anthropic
    from pydantic import BaseModel

    class Draft(BaseModel):
        question: str

    issues = read_jsonl(_issues_path(a), Issue)
    random.Random(a.seed).shuffle(issues)
    client = anthropic.Anthropic()
    out = []
    for n, iss in enumerate(issues[: a.n], start=1):
        r = client.beta.messages.parse(
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            model=os.getenv("ISSUEMEMORY_MODEL", "claude-opus-5-5"), max_tokens=2000,
            output_config={"effort": "low"},
            system="Write the 1-3 sentence report a QA engineer would file after hitting this problem in a test run, "
                   "BEFORE knowing it is a known issue. Describe the symptom and context in their own words; do not "
                   "copy the issue title, do not mention issue/bug ids.",
            messages=[{"role": "user", "content": iss.text(1500)}], output_format=Draft)
        if r.parsed_output:
            out.append(GoldenItem(qid=f"q{n:04d}", question=r.parsed_output.question, relevant_ids=[iss.id],
                                  reviewed=False, notes=f"drafted from {iss.id}; add other relevant ids if any"))
    path = Path(a.out)
    write_jsonl(path, out)
    print(f"wrote {len(out)} DRAFT items to {path}. Review each (fix wording, add other relevant ids), set "
          f"reviewed=true, then save as eval/golden.jsonl.")


def main(argv=None):
    p = argparse.ArgumentParser(prog="issuememory")
    p.add_argument("--data", default=os.getenv("ISSUEMEMORY_DATA", "data"))
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ingest-github"); s.add_argument("--repo", action="append"); s.add_argument("--max", type=int, default=1500)
    s.set_defaults(fn=cmd_ingest_github)
    s = sub.add_parser("ingest-nvidia"); s.add_argument("pdf_dir"); s.set_defaults(fn=cmd_ingest_nvidia)
    s = sub.add_parser("index"); s.set_defaults(fn=cmd_index)
    s = sub.add_parser("search"); s.add_argument("query"); s.add_argument("-k", type=int, default=10)
    s.set_defaults(fn=cmd_search)
    for name, fn in (("eval", cmd_eval), ("tune", cmd_tune)):
        s = sub.add_parser(name); s.add_argument("--golden", default="eval/golden.jsonl")
        s.add_argument("--include-unreviewed", action="store_true"); s.set_defaults(fn=fn)
        if name == "eval":
            s.add_argument("--rerank", choices=["none", "cross-encoder", "claude"])
            s.add_argument("--llm", action="store_true", help="also run generation eval (calls Claude)")
        else:
            s.add_argument("--write", action="store_true", help="save the tuned config")
    s = sub.add_parser("calibrate-judge"); s.add_argument("--labels", default="eval/human_labels.jsonl")
    s.set_defaults(fn=cmd_calibrate)
    s = sub.add_parser("draft-golden"); s.add_argument("--n", type=int, default=150)
    s.add_argument("--seed", type=int, default=0); s.add_argument("--out", default="eval/golden_draft.jsonl")
    s.set_defaults(fn=cmd_draft_golden)
    s = sub.add_parser("digest"); s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=lambda a: digest_mod.run(a.data, a.dry_run))
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
