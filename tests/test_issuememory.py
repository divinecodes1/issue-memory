import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from issuememory import evaluate as E
from issuememory.answer import KnownIssueAnswer, Match, validate
from issuememory.embed import HashingEmbedder
from issuememory.feedback import FeedbackStore
from issuememory.index import tokenize
from issuememory.ingest.nvidia import parse_text
from issuememory.models import GoldenItem, Issue, read_jsonl
from issuememory.retrieve import RetrievalConfig, Retriever, rrf

FX = Path(__file__).parent / "fixtures"


@pytest.fixture()
def data(tmp_path):
    shutil.copy(FX / "issues.jsonl", tmp_path / "issues.jsonl")
    return tmp_path


@pytest.fixture()
def golden():
    return read_jsonl(FX / "golden.jsonl", GoldenItem)


def test_tokenizer_keeps_versions_and_splits_compounds():
    toks = tokenize("Crash on 566.14 with vkd3d-proton and VK_ERROR_DEVICE_LOST")
    assert "566.14" in toks and "vkd3d-proton" in toks and "proton" in toks and "vk_error_device_lost" in toks
    assert "with" not in toks


def test_rrf_weights():
    s = rrf({"a": ["x", "y"], "b": ["y", "x"]}, {"a": 2.0, "b": 1.0}, k=60)
    assert s["x"] > s["y"]


def test_metrics_math():
    m = E.per_question(["a", "b", "c", "d"], {"c", "z"})
    assert m["recall@1"] == 0 and m["recall@3"] == 0.5 and m["hit@3"] == 1.0
    assert m["mrr"] == pytest.approx(1 / 3)
    assert 0 < m["ndcg@10"] < 1


def test_cohens_kappa():
    assert E.cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert E.cohens_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0


def test_hybrid_beats_or_matches_bm25_on_fixture(data, golden):
    r = Retriever.from_dir(data, embedder=HashingEmbedder())
    reports = {rep.name: rep for rep in E.ablation(r, golden, RetrievalConfig())}
    assert reports["bm25"].metrics["recall@5"] >= 0.6
    assert reports["hybrid"].metrics["recall@5"] >= reports["bm25"].metrics["recall@5"] - 1e-9
    assert (data / "index" / "vectors.npy").exists()  # dense cache persisted


def test_feedback_prior_moves_rejected_result_down(data):
    fb = FeedbackStore(data / "fb.sqlite")
    r = Retriever.from_dir(data, embedder=HashingEmbedder(), feedback_prior=fb.prior)
    q = "flicker on display"
    before = [h.id for h in r.search(q, k=5)]
    top = before[0]
    for _ in range(3):
        fb.add(q, top, -1, rank=1)
    cfg = replace(r.cfg, w_feedback=6.0)
    after = [h.id for h in r.search("display flicker", k=5, cfg=cfg)]  # paraphrase still benefits
    assert after[0] != top
    assert fb.prior("audio crackling cutscene", top) == 0.0  # unrelated query untouched


def test_tune_never_worse_on_train(data, golden):
    r = Retriever.from_dir(data, embedder=HashingEmbedder())
    base = RetrievalConfig()
    train, _ = E.split(golden)
    before = E.eval_retrieval(r, train, base, "b", rerank=False).metrics["mrr"]
    best, score = E.tune(r, train, base)
    assert score >= before - 1e-9


def test_paired_delta_shape(data, golden):
    r = Retriever.from_dir(data, embedder=HashingEmbedder())
    reps = E.ablation(r, golden, RetrievalConfig())
    d = E.paired_delta(reps[0], reps[2])
    assert set(d) == {"metric", "delta", "ci", "p_b_not_better"}


def test_answer_validator(data):
    r = Retriever.from_dir(data, embedder=HashingEmbedder())
    hits = r.search("foliage flicker frame generation", k=3)
    good = KnownIssueAnswer(is_known_issue=True, summary="s", confidence="high", next_steps=[],
                            matches=[Match(issue_id=hits[0].id, why="w", status=hits[0].issue.status)])
    assert validate(good, hits) == []
    bad = KnownIssueAnswer(is_known_issue=True, summary="s", confidence="high", next_steps=[],
                           matches=[Match(issue_id="fx:9999", why="w", status="open")])
    assert any("not retrieved" in p for p in validate(bad, hits))


def test_generation_eval_with_stub_llm(data, golden):
    r = Retriever.from_dir(data, embedder=HashingEmbedder())

    def stub_answer(q, hits):
        a = KnownIssueAnswer(is_known_issue=True, summary="x", confidence="medium", next_steps=[],
                             matches=[Match(issue_id=hits[0].id, why="w", status=hits[0].issue.status)])
        return a, validate(a, hits)

    class V:
        supported = True
        unsupported_statements: list = []

    res = E.eval_generation(r, golden, answer_fn=stub_answer, faith_fn=lambda a, c: V())
    assert res["schema_validity_rate"] == 1.0 and res["citation_precision"] == 1.0
    assert 0 <= res["answer_correctness"] <= 1 and res["faithfulness_rate"] == 1.0


def test_judge_calibration_with_stub(data):
    issues = {i.id: i for i in read_jsonl(data / "issues.jsonl", Issue)}

    class G:
        def __init__(self, r):
            self.relevance, self.reason = r, ""

    labels = [{"question": "q", "issue_id": "fx:1001", "label": 1}, {"question": "q", "issue_id": "fx:1002", "label": 0},
              {"question": "q", "issue_id": "fx:1003", "label": 1}, {"question": "q", "issue_id": "fx:1004", "label": 0}]
    judge = lambda q, t: G(3 if "Flickering" in t or "Stutter" in t else 0)  # noqa: E731
    res = E.calibrate_judge(labels, issues, judge=judge)
    assert res["accuracy"] == 1.0 and res["kappa"] == 1.0


NV_SAMPLE = """GeForce Game Ready Driver Release Notes Version 999.01
Open Issues in Version 999.01
• [Example Game] Flickering may occur when frame generation is enabled. [1234567]
• Black screen may appear when switching display modes on some
multi-monitor configurations. [2345678]
Fixed Issues in Version 999.01
• [Other Game] Application may crash on launch with HDR enabled. [3456789]
Known Product Limitations
• This is not an issue item. [9999999]
"""


def test_nvidia_parser():
    issues = {i.id: i for i in parse_text(NV_SAMPLE)}
    assert set(issues) == {"nvidia:1234567", "nvidia:2345678", "nvidia:3456789"}
    assert issues["nvidia:1234567"].status == "open" and issues["nvidia:1234567"].labels == ["game:Example Game"]
    assert issues["nvidia:2345678"].body.startswith("Black screen") and "multi-monitor" in issues["nvidia:2345678"].body
    assert issues["nvidia:3456789"].status == "fixed" and issues["nvidia:3456789"].versions == ["999.01"]


def test_api_search_and_feedback(data, monkeypatch):
    monkeypatch.setenv("ISSUEMEMORY_DATA", str(data))
    from fastapi.testclient import TestClient

    from issuememory import app as app_mod

    monkeypatch.setattr(app_mod, "DATA", data)
    app_mod._state.clear()
    c = TestClient(app_mod.app)
    res = c.get("/api/search", params={"q": "vram leak resize"}).json()["results"]
    assert res[0]["id"] == "fx:2004"
    assert c.post("/api/feedback", json={"query": "vram leak resize", "issue_id": "fx:2004", "vote": 1}).json()["ok"]
    assert c.post("/api/feedback", json={"query": "x", "issue_id": "nope", "vote": 1}).status_code == 404
    assert c.get("/api/stats").json()["up"] == 1
    assert "IssueMemory" in c.get("/").text


def test_digest_dry_run(data, capsys):
    from issuememory import digest

    digest.run(data, dry_run=True)
    assert "IssueMemory digest" in capsys.readouterr().out
