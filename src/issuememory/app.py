"""Review UI + JSON API.

  ISSUEMEMORY_DATA=data uvicorn issuememory.app:app --port 8100
  GET  /                 search page with 👍/👎 per result
  GET  /api/search?q=    JSON results (used by TriageAgent)
  POST /api/answer       grounded structured answer (Claude)
  POST /api/feedback     {"query", "issue_id", "vote": 1|-1, "rank"}
"""

from __future__ import annotations

import html
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .feedback import FeedbackStore
from .retrieve import Retriever

DATA = Path(os.getenv("ISSUEMEMORY_DATA", "data"))
app = FastAPI(title="IssueMemory")
_state: dict = {}


def store() -> FeedbackStore:
    if "fb" not in _state:
        _state["fb"] = FeedbackStore(DATA / "feedback.sqlite")
    return _state["fb"]


def retriever() -> Retriever:
    if "r" not in _state:
        _state["r"] = Retriever.from_dir(DATA, feedback_prior=store().prior)
    return _state["r"]


class FeedbackIn(BaseModel):
    query: str
    issue_id: str
    vote: int
    rank: int | None = None
    user: str | None = None


class AnswerIn(BaseModel):
    query: str
    k: int = 5


def _hit_json(h, rank):
    i = h.issue
    return {"rank": rank, "id": i.id, "title": i.title, "status": i.status, "project": i.project, "url": i.url,
            "versions": i.versions, "labels": i.labels, "snippet": i.body[:400], "score": round(h.score, 5),
            "ranks": h.ranks}


@app.get("/healthz")
def healthz():
    """Liveness check for the hosting platform. Loads the index so a cold start warms it up."""
    return {"status": "ok", "issues": len(retriever().issues)}


@app.get("/api/search")
def search(q: str = Query(..., min_length=2), k: int = Query(10, ge=1, le=50)):
    return {"query": q, "results": [_hit_json(h, r) for r, h in enumerate(retriever().search(q, k=k), start=1)]}


@app.post("/api/answer")
def answer(body: AnswerIn):
    from .answer import answer as gen

    hits = retriever().search(body.query, k=body.k)
    ans, problems = gen(body.query, hits)
    if ans is None:
        raise HTTPException(502, "; ".join(problems))
    return {"answer": ans.model_dump(), "validation_problems": problems,
            "context": [_hit_json(h, r) for r, h in enumerate(hits, start=1)]}


@app.post("/api/feedback")
def feedback(fb: FeedbackIn):
    if fb.vote not in (1, -1):
        raise HTTPException(400, "vote must be 1 or -1")
    if fb.issue_id not in retriever().issues:
        raise HTTPException(404, "unknown issue id")
    store().add(fb.query, fb.issue_id, fb.vote, fb.rank, fb.user)
    return {"ok": True}


@app.get("/api/stats")
def stats():
    fb = store().all()
    return {"issues": len(retriever().issues), "feedback": len(fb), "up": sum(r["vote"] > 0 for r in fb),
            "down": sum(r["vote"] < 0 for r in fb), "config": retriever().cfg.__dict__}


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>IssueMemory</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f4f3f0;--card:#fcfcfb;--line:#e2e0da;--ink:#0b0b0b;--ink2:#52514e;--acc:#2a78d6;--good:#0ca30c;--bad:#d03b3b}
@media(prefers-color-scheme:dark){:root{--bg:#121211;--card:#1a1a19;--line:#33322f;--ink:#f0efec;--ink2:#c3c2b7;--acc:#3987e5}}
body{margin:0;font:14px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
main{max-width:900px;margin:0 auto;padding:24px}
form{display:flex;gap:8px;margin-bottom:16px}
input{flex:1;padding:9px 12px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);font:inherit}
button{padding:8px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer;font:inherit}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff}
.hit{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:10px}
.meta{color:var(--ink2);font-size:12px}.snip{color:var(--ink2);font-size:13px;margin-top:4px}
.vote{float:right;display:flex;gap:6px}.vote button.on-up{border-color:var(--good)}.vote button.on-down{border-color:var(--bad)}
.chip{display:inline-block;font-size:11px;padding:0 7px;border:1px solid var(--line);border-radius:999px;margin-right:4px}
</style></head><body><main>
<h1 style="font-size:20px;margin:0 0 4px">IssueMemory</h1>
<p class="meta" style="margin:0 0 16px">Describe a failure; rate each result so retrieval can be tuned. Ratings are stored and used by <code>issuememory tune</code>.</p>
<form id="f"><input id="q" placeholder="e.g. flickering with frame generation after driver update" value="__Q__" autofocus>
<button class="primary">Search</button></form><div id="out"></div></main>
<script>
const out=document.getElementById('out'), qi=document.getElementById('q');
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function run(q){ if(!q) return; history.replaceState(null,'','?q='+encodeURIComponent(q));
  out.innerHTML='<p class=meta>Searching…</p>';
  const r=await (await fetch('/api/search?k=10&q='+encodeURIComponent(q))).json();
  out.innerHTML=r.results.map(h=>`<div class=hit data-id="${esc(h.id)}" data-rank="${h.rank}">
   <div class=vote><button aria-label="relevant" data-v=1>👍</button><button aria-label="not relevant" data-v=-1>👎</button></div>
   <div><strong>${h.rank}. ${h.url?`<a href="${esc(h.url)}" target=_blank>${esc(h.title)}</a>`:esc(h.title)}</strong></div>
   <div class=meta><span class=chip>${esc(h.status)}</span><span class=chip>${esc(h.project)}</span>${esc(h.id)}
   ${h.versions.length?' · versions '+esc(h.versions.join(', ')):''} · bm25 #${h.ranks.bm25??'–'} · dense #${h.ranks.dense??'–'}</div>
   <div class=snip>${esc(h.snippet)}</div></div>`).join('')||'<p class=meta>No results.</p>';
}
out.addEventListener('click',async e=>{const b=e.target.closest('button[data-v]'); if(!b) return;
  const hit=b.closest('.hit'); const v=+b.dataset.v;
  await fetch('/api/feedback',{method:'POST',headers:{'content-type':'application/json'},
    body:JSON.stringify({query:qi.value,issue_id:hit.dataset.id,vote:v,rank:+hit.dataset.rank})});
  hit.querySelectorAll('button').forEach(x=>x.className=''); b.className=v>0?'on-up':'on-down';});
document.getElementById('f').addEventListener('submit',e=>{e.preventDefault();run(qi.value)});
if(qi.value) run(qi.value);
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def page(q: str = ""):
    return PAGE.replace("__Q__", html.escape(q, quote=True))
