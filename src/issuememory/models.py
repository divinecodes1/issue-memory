from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Literal

from pydantic import BaseModel, Field

Status = Literal["open", "fixed", "closed", "unknown"]


class Issue(BaseModel):
    id: str                                  # e.g. "nvidia:4123456", "gh:doitsujin/dxvk#4321"
    source: Literal["nvidia", "github", "internal", "fixture"]
    project: str                             # "nvidia-driver", "doitsujin/dxvk", ...
    title: str
    body: str = ""
    status: Status = "unknown"
    labels: list[str] = Field(default_factory=list)
    versions: list[str] = Field(default_factory=list)   # driver / release versions mentioned
    url: str = ""
    created_at: str = ""
    updated_at: str = ""

    def text(self, max_body: int = 2000) -> str:
        """The text that gets indexed."""
        parts = [self.title, f"[{self.project}] status: {self.status}"]
        if self.labels:
            parts.append("labels: " + ", ".join(self.labels))
        if self.versions:
            parts.append("versions: " + ", ".join(self.versions))
        parts.append(self.body[:max_body])
        return "\n".join(parts)


class GoldenItem(BaseModel):
    qid: str
    question: str
    relevant_ids: list[str]
    reviewed: bool = True       # drafted items stay False until a human checks them
    notes: str = ""


def read_jsonl(path: str | Path, model):
    path = Path(path)
    if not path.exists():
        return []
    return [model.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: str | Path, items: Iterable[BaseModel]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(it.model_dump_json() + "\n")
            n += 1
    return n


def merge_issues(existing: list[Issue], new: list[Issue]) -> list[Issue]:
    by_id = {i.id: i for i in existing}
    for i in new:
        by_id[i.id] = i
    return sorted(by_id.values(), key=lambda i: i.id)


def dumps(o) -> str:
    return json.dumps(o, indent=2, default=str)
