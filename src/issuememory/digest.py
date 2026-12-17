"""Daily digest -> Slack (incoming webhook) or email (SMTP), or stdout if neither is configured.

  SLACK_WEBHOOK_URL=https://hooks.slack.com/services/...
  SMTP_HOST, SMTP_PORT (587), SMTP_USER, SMTP_PASSWORD, DIGEST_FROM, DIGEST_TO
Run from cron / a GitHub Actions schedule:  issuememory digest
"""

from __future__ import annotations

import json
import os
import smtplib
import time
from collections import Counter
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

import httpx

from .feedback import FeedbackStore
from .models import Issue, read_jsonl


def build(data_dir: str | Path, since: float | None = None) -> dict:
    data_dir = Path(data_dir)
    state_p = data_dir / "digest_state.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
    since = since if since is not None else state.get("last_run", time.time() - 86400)
    since_iso = datetime.fromtimestamp(since, timezone.utc).isoformat()
    issues = read_jsonl(data_dir / "issues.jsonl", Issue)
    known = set(state.get("known_ids", []))
    new = [i for i in issues if i.id not in known] if known else [i for i in issues if i.updated_at >= since_iso]
    status_now = {i.id: i.status for i in issues}
    newly_fixed = [iid for iid, st in state.get("status", {}).items() if st == "open" and status_now.get(iid) == "fixed"]
    fb = FeedbackStore(data_dir / "feedback.sqlite").all(since)
    misses = Counter(r["query"] for r in fb if r["vote"] < 0 and (r["rank"] or 99) <= 3)
    eval_p = data_dir / "eval_latest.json"
    ev = json.loads(eval_p.read_text()) if eval_p.exists() else None
    return {
        "since": since_iso,
        "new_issues": [{"id": i.id, "title": i.title, "status": i.status, "url": i.url} for i in new[:15]],
        "new_issue_count": len(new),
        "by_project": dict(Counter(i.project for i in new)),
        "newly_fixed": newly_fixed[:15],
        "feedback": {"up": sum(r["vote"] > 0 for r in fb), "down": sum(r["vote"] < 0 for r in fb)},
        "retrieval_misses": [q for q, _ in misses.most_common(5)],
        "eval": ev.get("headline") if ev else None,
        "_state": {"last_run": time.time(), "known_ids": [i.id for i in issues], "status": status_now},
    }


def render(d: dict) -> str:
    lines = [f"*IssueMemory digest* (since {d['since'][:16]}Z)",
             f"• {d['new_issue_count']} new/updated issues "
             + (", ".join(f"{p}: {n}" for p, n in d["by_project"].items()) if d["by_project"] else "")]
    for i in d["new_issues"][:8]:
        lines.append(f"    – [{i['status']}] <{i['url']}|{i['title']}>" if i["url"] else f"    – [{i['status']}] {i['title']}")
    if d["newly_fixed"]:
        lines.append(f"• Newly fixed: {', '.join(d['newly_fixed'])}")
    lines.append(f"• Reviewer feedback: {d['feedback']['up']} 👍 / {d['feedback']['down']} 👎")
    if d["retrieval_misses"]:
        lines.append("• Queries whose top results were rejected (consider adding to the golden set):")
        lines += [f"    – {q}" for q in d["retrieval_misses"]]
    if d["eval"]:
        lines.append(f"• Latest eval: {d['eval']}")
    return "\n".join(lines)


def send(text: str) -> str:
    if url := os.getenv("SLACK_WEBHOOK_URL"):
        httpx.post(url, json={"text": text}, timeout=15).raise_for_status()
        return "slack"
    if host := os.getenv("SMTP_HOST"):
        msg = EmailMessage()
        msg["Subject"] = "IssueMemory daily digest"
        msg["From"] = os.environ["DIGEST_FROM"]
        msg["To"] = os.environ["DIGEST_TO"]
        msg.set_content(text.replace("*", ""))
        with smtplib.SMTP(host, int(os.getenv("SMTP_PORT", "587"))) as s:
            s.starttls()
            if os.getenv("SMTP_USER"):
                s.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
            s.send_message(msg)
        return "email"
    print(text)
    return "stdout"


def run(data_dir: str | Path, dry_run: bool = False) -> str:
    d = build(data_dir)
    text = render(d)
    channel = "stdout" if dry_run else send(text)
    if dry_run:
        print(text)
    else:
        (Path(data_dir) / "digest_state.json").write_text(json.dumps(d["_state"]))
    return channel
