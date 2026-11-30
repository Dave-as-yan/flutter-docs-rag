"""Postgres + pgvector storage and the two raw retrievers (vector and full-text)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib import resources

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from flutter_docs_rag.config import settings
from flutter_docs_rag.ingest.chunk import Chunk


@dataclass
class Hit:
    chunk_id: str
    url: str
    title: str
    heading_path: list[str]
    content: str
    score: float = 0.0


def connect(url: str | None = None) -> psycopg.Connection:
    conn = psycopg.connect(url or settings.database_url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection) -> None:
    sql = resources.files("flutter_docs_rag").joinpath("schema.sql").read_text()
    conn.execute(sql)


def reset(conn: psycopg.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS chunks")
    init_schema(conn)


def upsert_chunks(
    conn: psycopg.Connection, chunks: Sequence[Chunk], embeddings: Iterable[np.ndarray]
) -> int:
    rows = [
        (
            c.chunk_id, c.source, c.url, c.title, c.heading_path,
            " ".join(c.heading_path), c.content, np.asarray(e),
        )
        for c, e in zip(chunks, embeddings, strict=True)
    ]
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks (chunk_id, source, url, title, heading_path, headings, content, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (chunk_id) DO UPDATE SET
                source = EXCLUDED.source, url = EXCLUDED.url, title = EXCLUDED.title,
                heading_path = EXCLUDED.heading_path, headings = EXCLUDED.headings,
                content = EXCLUDED.content, embedding = EXCLUDED.embedding
            """,
            rows,
        )
    return len(rows)


_COLS = "chunk_id, url, title, heading_path, content"


def vector_search(conn: psycopg.Connection, query_vec: np.ndarray, k: int) -> list[Hit]:
    rows = conn.execute(
        f"SELECT {_COLS}, 1 - (embedding <=> %s) AS score FROM chunks "
        "ORDER BY embedding <=> %s LIMIT %s",
        (query_vec, query_vec, k),
    ).fetchall()
    return [Hit(*r) for r in rows]


def text_search(conn: psycopg.Connection, query: str, k: int) -> list[Hit]:
    # plainto_tsquery ANDs every term, which misses most natural-language
    # questions. Turn it into an OR query and let ts_rank_cd sort by overlap.
    rows = conn.execute(
        f"""
        WITH q AS (
            SELECT to_tsquery('english',
                   replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')) AS q
        )
        SELECT {_COLS}, ts_rank_cd(tsv, q.q, 32) AS score
        FROM chunks, q
        WHERE q.q IS NOT NULL AND tsv @@ q.q
        ORDER BY score DESC
        LIMIT %s
        """,
        (query, k),
    ).fetchall()
    return [Hit(*r) for r in rows]


def count(conn: psycopg.Connection) -> int:
    return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
