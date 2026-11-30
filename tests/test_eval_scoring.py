import json
from pathlib import Path

from evals.run_eval import page, score_retrieval

ROOT = Path(__file__).resolve().parents[1]


def test_recall_and_mrr():
    ranked = [
        ["https://x/a#s1", "https://x/b"],  # gold at rank 1
        ["https://x/c", "https://x/d", "https://x/b#z"],  # gold at rank 3
        ["https://x/e"],  # miss
    ]
    gold = [["https://x/a"], ["https://x/b"], ["https://x/f"]]
    s = score_retrieval(ranked, gold)
    assert s.n == 3
    assert abs(s.recall - 2 / 3) < 1e-9
    assert abs(s.mrr - (1 + 1 / 3) / 3) < 1e-9


def test_page_strips_anchor():
    assert page("https://x/a#b") == "https://x/a"


def test_question_set_shape():
    qs = [json.loads(line) for line in (ROOT / "evals" / "questions.jsonl").read_text().splitlines()]
    assert len(qs) == 50
    assert len({q["id"] for q in qs}) == 50
    assert sum(not q["answerable"] for q in qs) == 10
    for q in qs:
        assert q["answerable"] == bool(q["expected_urls"])
        assert all(u.startswith(("https://docs.flutter.dev", "https://dart.dev")) for u in q["expected_urls"])
