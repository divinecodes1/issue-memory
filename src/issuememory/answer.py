"""Grounded answer over retrieved known issues, as structured JSON (Claude or NVIDIA NIM).

The answer may only cite issues that were in the retrieved context; `validate` enforces it and the
eval harness reports the schema-validity rate (parsed + all validators pass).
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field

from .retrieve import Hit

MODEL = os.getenv("ISSUEMEMORY_MODEL", "claude-opus-5-5")


class Match(BaseModel):
    issue_id: str
    why: str = Field(description="One sentence: which symptom/version/component matches")
    status: Literal["open", "fixed", "closed", "unknown"]


class KnownIssueAnswer(BaseModel):
    is_known_issue: bool = Field(description="True only if at least one candidate is likely the same issue")
    summary: str = Field(description="2-3 sentences for an engineer, citing issue ids in [brackets]")
    matches: list[Match]
    confidence: Literal["high", "medium", "low"]
    next_steps: list[str]


SYSTEM = """You help engineers in a GPU driver / game performance lab decide whether a new failure is a
known issue. Use ONLY the candidate issues provided. If none matches, say so (is_known_issue=false, no
matches). Never invent issue ids, versions, or fixes. If an issue is fixed, name the fixing version only if
it appears in the issue text."""


def context_block(hits: list[Hit]) -> str:
    return "\n\n".join(f"<issue id=\"{h.id}\" status=\"{h.issue.status}\">\n{h.issue.text(1500)}\n</issue>"
                       for h in hits)


def validate(ans: KnownIssueAnswer, hits: list[Hit]) -> list[str]:
    ids = {h.id for h in hits}
    status = {h.id: h.issue.status for h in hits}
    problems = []
    for m in ans.matches:
        if m.issue_id not in ids:
            problems.append(f"cites {m.issue_id} which was not retrieved")
        elif m.status != status[m.issue_id]:
            problems.append(f"{m.issue_id}: status {m.status} contradicts source ({status[m.issue_id]})")
    if ans.is_known_issue and not ans.matches:
        problems.append("is_known_issue=true but no matches")
    if not ans.is_known_issue and ans.matches:
        problems.append("is_known_issue=false but matches listed")
    return problems


def _user_prompt(question: str, hits: list[Hit]) -> str:
    return f"New failure report:\n{question}\n\nCandidate known issues:\n{context_block(hits)}"


def answer(question: str, hits: list[Hit], client=None) -> tuple[KnownIssueAnswer | None, list[str]]:
    """Answer with Claude (default) or an NVIDIA NIM endpoint (ISSUEMEMORY_LLM=nim); both are validated."""
    if os.getenv("ISSUEMEMORY_LLM", "claude").lower() == "nim":
        from . import nim

        try:
            ans = nim.chat_structured(SYSTEM, _user_prompt(question, hits), KnownIssueAnswer, client=client)
        except Exception as exc:  # noqa: BLE001
            return None, [f"NIM call failed: {exc}"]
        return ans, validate(ans, hits)

    import anthropic

    client = client or anthropic.Anthropic()
    resp = client.beta.messages.parse(
        model=MODEL, max_tokens=8000,
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": "medium"},
        system=SYSTEM,
        messages=[{"role": "user", "content": _user_prompt(question, hits)}],
        output_format=KnownIssueAnswer)
    if resp.stop_reason == "refusal":
        return None, ["model declined"]
    if resp.parsed_output is None:
        return None, [f"no parsed output (stop_reason={resp.stop_reason})"]
    return resp.parsed_output, validate(resp.parsed_output, hits)
