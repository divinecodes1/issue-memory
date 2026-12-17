"""Fetch issues from public GitHub repos (e.g. doitsujin/dxvk, HansKristian-Work/vkd3d-proton).

Uses the REST API with optional GITHUB_TOKEN (unauthenticated: 60 requests/hour).
"""

from __future__ import annotations

import os
import re
import time

import httpx

from ..models import Issue

DEFAULT_REPOS = ["doitsujin/dxvk", "HansKristian-Work/vkd3d-proton"]
NV_DRIVER = re.compile(r"\b(\d{3}\.\d{2,3}(?:\.\d+)?)\b")


def _client() -> httpx.Client:
    headers = {"accept": "application/vnd.github+json", "user-agent": "issue-memory"}
    if tok := os.getenv("GITHUB_TOKEN"):
        headers["authorization"] = f"Bearer {tok}"
    return httpx.Client(headers=headers, timeout=30)


def fetch_repo(repo: str, *, max_issues: int = 1000, state: str = "all", since: str | None = None) -> list[Issue]:
    out: list[Issue] = []
    url = f"https://api.github.com/repos/{repo}/issues"
    params = {"state": state, "per_page": 100, "sort": "updated", "direction": "desc"}
    if since:
        params["since"] = since
    with _client() as c:
        while url and len(out) < max_issues:
            r = c.get(url, params=params)
            if r.status_code == 403 and r.headers.get("x-ratelimit-remaining") == "0":
                wait = int(r.headers.get("x-ratelimit-reset", time.time() + 60)) - int(time.time())
                raise RuntimeError(f"GitHub rate limit hit; resets in {wait}s (set GITHUB_TOKEN)")
            r.raise_for_status()
            for it in r.json():
                if "pull_request" in it:
                    continue
                body = it.get("body") or ""
                labels = [lb["name"] for lb in it.get("labels", [])]
                state_reason = it.get("state_reason")
                status = "open" if it["state"] == "open" else ("fixed" if state_reason == "completed" else "closed")
                out.append(Issue(
                    id=f"gh:{repo}#{it['number']}", source="github", project=repo, title=it["title"],
                    body=body[:6000], status=status, labels=labels,
                    versions=sorted(set(NV_DRIVER.findall(body)))[:10],
                    url=it["html_url"], created_at=it["created_at"], updated_at=it["updated_at"]))
            url = r.links.get("next", {}).get("url")
            params = None  # the next link already carries them
    return out[:max_issues]
