"""Ingest pipeline: fetch docs repos, chunk pages, embed locally, load into Postgres."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from flutter_docs_rag import db, models
from flutter_docs_rag.config import settings
from flutter_docs_rag.ingest.chunk import Chunk, chunk_page
from flutter_docs_rag.ingest.sources import SOURCES, iter_pages


def fetch(raw_dir: Path | None = None) -> None:
    """Shallow, sparse clone of each docs repo (only the content folders)."""
    raw_dir = raw_dir or settings.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    for src in SOURCES:
        dest = raw_dir / src.name
        if not dest.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", src.repo, str(dest)],
                check=True,
            )
        else:
            subprocess.run(["git", "-C", str(dest), "pull", "--ff-only"], check=True)
        subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", *src.sparse_paths], check=True)


def build_chunks(raw_dir: Path | None = None) -> list[Chunk]:
    chunks: list[Chunk] = []
    for src, url, raw in iter_pages(raw_dir):
        chunks.extend(chunk_page(raw, source=src.name, url=url))
    return chunks


def ingest(raw_dir: Path | None = None, batch: int = 256) -> int:
    t0 = time.time()
    chunks = build_chunks(raw_dir)
    print(f"chunked {len(chunks)} sections in {time.time() - t0:.1f}s")
    conn = db.connect()
    db.reset(conn)
    total = 0
    for i in range(0, len(chunks), batch):
        part = chunks[i : i + batch]
        total += db.upsert_chunks(conn, part, models.embed_passages([c.embed_text for c in part]))
        print(f"  embedded {total}/{len(chunks)}", flush=True)
    print(f"done: {total} chunks in {time.time() - t0:.1f}s")
    return total
