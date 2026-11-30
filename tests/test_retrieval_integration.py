"""End-to-end retrieval on a small fixture corpus: real embeddings, real Postgres + pgvector.

Needs TEST_DATABASE_URL pointing at a throwaway database (the test drops and
recreates the `chunks` table there). Skipped when it is not set. No API key needed.
"""

import os
from pathlib import Path

import pytest

from evals.run_eval import load_questions, score_retrieval

FIXTURES = Path(__file__).parent / "fixtures" / "raw"
SUBSET = ["q01", "q06", "q07", "q20", "q32", "q38"]  # questions whose pages are in the fixtures
TEST_DB = os.getenv("TEST_DATABASE_URL")

pytestmark = [
    pytest.mark.db,
    pytest.mark.skipif(not TEST_DB, reason="TEST_DATABASE_URL not set"),
]


@pytest.fixture(scope="module")
def conn():
    from flutter_docs_rag import db, models
    from flutter_docs_rag.ingest.load import build_chunks

    c = db.connect(TEST_DB)
    db.reset(c)
    chunks = build_chunks(FIXTURES)
    db.upsert_chunks(c, chunks, models.embed_passages([ch.embed_text for ch in chunks]))
    yield c
    c.close()


@pytest.fixture(scope="module")
def subset():
    qs = {q["id"]: q for q in load_questions()}
    return [qs[i] for i in SUBSET]


def test_fixture_corpus_loaded(conn):
    from flutter_docs_rag import db

    assert db.count(conn) >= 10


@pytest.mark.parametrize("mode", ["vector", "hybrid", "hybrid_rerank"])
def test_retrieval_recall_on_subset(conn, subset, mode):
    from flutter_docs_rag.search import search

    ranked = [[h.url for h in search(conn, q["question"], 5, mode)] for q in subset]
    score = score_retrieval(ranked, [q["expected_urls"] for q in subset])
    assert score.recall == 1.0, (mode, ranked)


def test_full_text_finds_exact_api_name(conn):
    from flutter_docs_rag import db

    hits = db.text_search(conn, "shared_preferences setInt", 3)
    assert hits and hits[0].url.startswith("https://docs.flutter.dev/cookbook/persistence/key-value")


def test_rerank_puts_best_section_first(conn):
    from flutter_docs_rag.search import search

    top = search(conn, "How do I close a WebSocket connection?", 1)[0]
    assert top.url.startswith("https://docs.flutter.dev/cookbook/networking/web-sockets")
