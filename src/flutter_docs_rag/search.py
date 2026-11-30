"""Hybrid retrieval: vector + full-text, fused with Reciprocal Rank Fusion, then reranked."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import psycopg

from flutter_docs_rag import db, models
from flutter_docs_rag.config import settings
from flutter_docs_rag.db import Hit

Mode = Literal["vector", "text", "hybrid", "hybrid_rerank"]
RRF_K = 60  # standard constant from the RRF paper (Cormack et al., 2009)


def rrf_fuse(rankings: Sequence[Sequence[Hit]], k: int = RRF_K) -> list[Hit]:
    """Score each doc by sum(1 / (k + rank)) over the rankings it appears in.

    RRF only uses ranks, so it needs no score normalisation between
    cosine similarity and ts_rank, which live on different scales.
    """
    scores: dict[str, float] = {}
    by_id: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(hit.chunk_id, hit)
    fused = sorted(by_id.values(), key=lambda h: scores[h.chunk_id], reverse=True)
    for h in fused:
        h.score = scores[h.chunk_id]
    return fused


def rerank(query: str, hits: Sequence[Hit]) -> list[Hit]:
    if not hits:
        return []
    texts = [(" > ".join(h.heading_path) + "\n" + h.content)[:1500] for h in hits]
    scores = models.rerank_scores(query, texts)
    for h, s in zip(hits, scores, strict=True):
        h.score = float(s)
    return sorted(hits, key=lambda h: h.score, reverse=True)


def search(
    conn: psycopg.Connection, query: str, k: int = 5, mode: Mode = "hybrid_rerank"
) -> list[Hit]:
    n = settings.candidates
    if mode == "text":
        return db.text_search(conn, query, k)
    vec_hits = db.vector_search(conn, models.embed_query(query), n)
    if mode == "vector":
        return vec_hits[:k]
    fused = rrf_fuse([vec_hits, db.text_search(conn, query, n)])
    if mode == "hybrid":
        return fused[:k]
    return rerank(query, fused[: settings.rerank_pool])[:k]
