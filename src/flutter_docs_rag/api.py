"""HTTP API: POST /ask, GET /search, GET /health."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from flutter_docs_rag import db
from flutter_docs_rag.answer import answer
from flutter_docs_rag.search import search


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.conn = db.connect()
    yield
    app.state.conn.close()


app = FastAPI(title="Flutter Docs Assistant", version="0.1.0", lifespan=lifespan)


def get_conn(request: Request):
    return request.app.state.conn


def get_answerer():
    return answer


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=5, ge=1, le=10)


class Source(BaseModel):
    index: int
    url: str
    title: str
    cited: bool


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    sources: list[Source]


class SearchHit(BaseModel):
    url: str
    title: str
    score: float
    content: str


@app.get("/health")
def health(conn=Depends(get_conn)) -> dict:
    return {"status": "ok", "chunks": db.count(conn)}


@app.get("/search")
def search_endpoint(
    q: str,
    k: int = 5,
    mode: Literal["vector", "text", "hybrid", "hybrid_rerank"] = "hybrid_rerank",
    conn=Depends(get_conn),
) -> list[SearchHit]:
    hits = search(conn, q, min(max(k, 1), 20), mode)
    return [
        SearchHit(url=h.url, title=" > ".join(h.heading_path), score=h.score, content=h.content)
        for h in hits
    ]


@app.post("/ask")
async def ask(req: AskRequest, conn=Depends(get_conn), answerer=Depends(get_answerer)) -> AskResponse:
    hits = await run_in_threadpool(search, conn, req.question, req.k)
    try:
        result = await run_in_threadpool(answerer, req.question, hits)
    except Exception as exc:  # upstream LLM failure: report it, don't leak details
        raise HTTPException(status_code=502, detail="answer model unavailable") from exc
    return AskResponse(
        answer=result.text,
        abstained=result.abstained,
        sources=[
            Source(index=i, url=h.url, title=" > ".join(h.heading_path), cited=i in result.cited)
            for i, h in enumerate(result.sources, start=1)
        ],
    )
