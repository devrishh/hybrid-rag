"""HTTP API.   uvicorn rag.api:app --reload      then open http://127.0.0.1:8000/docs"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .generate import LLM, answer
from .pipeline import MODES, HybridRetriever
from .rerank import LTRReranker

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["retriever"] = HybridRetriever.from_jsonl().with_reranker(LTRReranker())
    yield
    state.clear()


app = FastAPI(title="hybrid-rag", version="1.0", lifespan=lifespan)


class Hit(BaseModel):
    id: str
    title: str
    snippet: str
    bm25_rank: int | None
    dense_rank: int | None
    score: float


class AskRequest(BaseModel):
    question: str
    k: int = 5


@app.get("/health")
def health():
    r = state.get("retriever")
    return {"ok": r is not None, "chunks": len(r.chunks) if r else 0}


@app.get("/search", response_model=list[Hit])
def search(q: str = Query(..., min_length=2), k: int = Query(5, ge=1, le=50), mode: str = "hybrid+rerank"):
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    r: HybridRetriever = state["retriever"]
    out = []
    for c in r.search(q, k=k, mode=mode):
        ch = r.chunks[c.idx]
        score = c.rerank if c.rerank is not None else (c.rrf or c.bm25 or c.dense)
        out.append(Hit(id=ch.id, title=ch.title, snippet=ch.text[:300], score=round(score, 4),
                       bm25_rank=c.bm25_rank or None, dense_rank=c.dense_rank or None))
    return out


@app.post("/ask")
def ask(req: AskRequest):
    if not (os.environ.get("LLM_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")):
        raise HTTPException(503, "no LLM configured: set LLM_API_KEY (or ANTHROPIC_API_KEY); /search still works")
    a = answer(req.question, state["retriever"], LLM(), k=req.k)
    return {"answer": a.text, "citations": a.citations, "retrieved": a.context_ids, "refused": a.refused}
