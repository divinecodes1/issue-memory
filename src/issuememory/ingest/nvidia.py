"""Parse NVIDIA GeForce driver release-notes PDFs into Issue records.

The release notes have sections like "Open Issues in Version 566.14" and "Fixed Issues in Version
566.14" / "Changes and Fixed Issues in Version ...". Each item is a short paragraph ending with an
internal bug number in square brackets, e.g.
    [Cyberpunk 2077] Flickering may occur when DLSS Frame Generation is enabled. [4932112]

Download the PDFs yourself (they are linked from each driver's download page) into a folder and run
    issuememory ingest-nvidia path/to/pdfs/
"""

from __future__ import annotations

import re
from pathlib import Path

from ..models import Issue

SECTION = re.compile(r"^\s*(?:Changes and )?(Open|Fixed)\s+Issues(?:\s+in\s+(?:Version|Release)\s+([\d.]+))?",
                     re.I)
BUG_ID = re.compile(r"\[(\d{6,8})\]\s*$")
GAME_TAG = re.compile(r"^\[([^\]]{2,80})\]\s*")
VERSION_IN_TEXT = re.compile(r"(?:Version|Release)\s+(\d{3}\.\d{2})", re.I)
BULLETS = "•‣▪◦-–*"
STOP = re.compile(r"^\s*(Known Product Limitations|Open Issues in Previous|Software Module Versions|"
                  r"Notice|Trademarks|Copyright)", re.I)


def pdf_text(path: str | Path) -> str:
    from pypdf import PdfReader

    return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)


def parse_text(text: str, default_version: str = "", source_url: str = "") -> list[Issue]:
    version = default_version
    m = VERSION_IN_TEXT.search(text)
    if m and not version:
        version = m.group(1)
    status: str | None = None
    buf: list[str] = []
    issues: dict[str, Issue] = {}

    def flush():
        nonlocal buf
        if not buf or status is None:
            buf = []
            return
        item = " ".join(s.strip() for s in buf).strip(" " + BULLETS)
        buf = []
        bug = BUG_ID.search(item)
        if not bug:
            return
        desc = BUG_ID.sub("", item).strip()
        game = GAME_TAG.match(desc)
        labels = [f"game:{game.group(1)}"] if game else []
        title = desc if len(desc) <= 140 else desc[:137] + "…"
        iid = f"nvidia:{bug.group(1)}"
        prev = issues.get(iid)
        versions = sorted(set((prev.versions if prev else []) + ([version] if version else [])))
        issues[iid] = Issue(id=iid, source="nvidia", project="nvidia-driver", title=title, body=desc,
                            status="fixed" if status == "fixed" else "open", labels=labels, versions=versions,
                            url=source_url)

    for raw in text.splitlines():
        line = raw.rstrip()
        sec = SECTION.match(line)
        if sec:
            flush()
            status = sec.group(1).lower()
            if sec.group(2):
                version = sec.group(2)
            continue
        if STOP.match(line):
            flush()
            status = None
            continue
        if status is None or not line.strip():
            continue
        if line.lstrip()[:1] in BULLETS and buf:
            flush()
        buf.append(line)
        if BUG_ID.search(line):
            flush()
    flush()
    return list(issues.values())


def ingest_dir(folder: str | Path) -> list[Issue]:
    out: dict[str, Issue] = {}
    for pdf in sorted(Path(folder).glob("*.pdf")):
        ver = re.search(r"(\d{3}\.\d{2})", pdf.name)
        for i in parse_text(pdf_text(pdf), ver.group(1) if ver else "", source_url=pdf.name):
            if i.id in out:  # same bug listed in several releases: open in one, fixed later
                prev = out[i.id]
                i.versions = sorted(set(prev.versions) | set(i.versions))
                if prev.status == "fixed":
                    i.status = "fixed"
            out[i.id] = i
    return list(out.values())
