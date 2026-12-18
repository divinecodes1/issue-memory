"""NIM answer backend against a mocked OpenAI-compatible endpoint (no network, no API key)."""

import json

import httpx

from issuememory import answer as A
from issuememory.models import Issue
from issuememory.retrieve import Hit

HITS = [Hit(id="nvidia:1", score=1.0, issue=Issue(id="nvidia:1", source="fixture", project="nvidia-driver",
                                                  title="Device lost in Game X", status="fixed"))]


def _client(payload: dict) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["nvext"]["guided_json"]["title"] == "KnownIssueAnswer"
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_nim_answer_is_validated_against_retrieved_issues(monkeypatch):
    monkeypatch.setenv("ISSUEMEMORY_LLM", "nim")
    monkeypatch.setenv("NVIDIA_API_KEY", "test")
    payload = {"is_known_issue": True, "summary": "Matches [nvidia:1].", "confidence": "high", "next_steps": [],
               "matches": [{"issue_id": "nvidia:1", "why": "same error", "status": "fixed"},
                           {"issue_id": "nvidia:999", "why": "invented", "status": "open"}]}
    ans, problems = A.answer("device lost on launch", HITS, client=_client(payload))
    assert ans is not None and ans.is_known_issue
    assert problems == ["cites nvidia:999 which was not retrieved"]


def test_nim_failure_is_reported_not_raised(monkeypatch):
    monkeypatch.setenv("ISSUEMEMORY_LLM", "nim")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("NIM_BASE_URL", raising=False)
    ans, problems = A.answer("device lost on launch", HITS)
    assert ans is None and "NVIDIA_API_KEY" in problems[0]
