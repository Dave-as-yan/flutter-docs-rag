"""Real Claude call on the fixture corpus. Skipped without ANTHROPIC_API_KEY and TEST_DATABASE_URL."""

import os

import pytest

pytestmark = [
    pytest.mark.llm,
    pytest.mark.skipif(
        not (os.getenv("ANTHROPIC_API_KEY") and os.getenv("TEST_DATABASE_URL")),
        reason="needs ANTHROPIC_API_KEY and TEST_DATABASE_URL",
    ),
]


@pytest.fixture(scope="module")
def conn():
    from flutter_docs_rag import db

    c = db.connect(os.environ["TEST_DATABASE_URL"])
    if db.count(c) == 0:
        pytest.skip("fixture corpus not loaded; run the integration test first")
    yield c
    c.close()


def test_grounded_answer_cites_the_right_page(conn):
    from flutter_docs_rag.answer import answer
    from flutter_docs_rag.search import search

    q = "How do I return data from a new screen back to the previous screen?"
    a = answer(q, search(conn, q, 5))
    assert not a.abstained
    assert a.cited, a.text
    assert any("returning-data" in h.url for h in a.cited_sources)


def test_abstains_when_docs_do_not_cover_it(conn):
    from flutter_docs_rag.answer import answer
    from flutter_docs_rag.search import search

    q = "How do I configure rate limiting in an Nginx reverse proxy?"
    assert answer(q, search(conn, q, 5)).abstained
