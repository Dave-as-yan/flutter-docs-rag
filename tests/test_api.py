from fastapi.testclient import TestClient

from flutter_docs_rag import api
from flutter_docs_rag.answer import Answer
from flutter_docs_rag.db import Hit

HITS = [
    Hit(chunk_id="1", url="https://docs.flutter.dev/a#x", title="A", heading_path=["A", "X"], content="a"),
    Hit(chunk_id="2", url="https://docs.flutter.dev/b", title="B", heading_path=["B"], content="b"),
]


def make_client(monkeypatch, answerer):
    monkeypatch.setattr(api, "search", lambda conn, q, k=5, mode="hybrid_rerank": HITS[:k])
    api.app.dependency_overrides[api.get_conn] = lambda: None
    api.app.dependency_overrides[api.get_answerer] = lambda: answerer
    # No `with`: the lifespan (real DB connection) does not run.
    return TestClient(api.app)


def test_ask_returns_answer_and_marks_cited_sources(monkeypatch):
    def answerer(q, hits):
        return Answer(q, "Do X [2].", False, [2], hits)

    r = make_client(monkeypatch, answerer).post("/ask", json={"question": "How do I X?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Do X [2]." and body["abstained"] is False
    assert [s["cited"] for s in body["sources"]] == [False, True]
    assert body["sources"][0]["title"] == "A > X"


def test_ask_validates_input(monkeypatch):
    client = make_client(monkeypatch, lambda q, h: None)
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "k": 50}).status_code == 422


def test_ask_maps_llm_failure_to_502(monkeypatch):
    def boom(q, hits):
        raise RuntimeError("secret upstream detail")

    r = make_client(monkeypatch, boom).post("/ask", json={"question": "How do I X?"})
    assert r.status_code == 502
    assert "secret" not in r.text


def teardown_function():
    api.app.dependency_overrides.clear()
