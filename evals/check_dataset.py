"""Sanity-check the eval set against the local docs checkout.

- answerable: every expected URL is a real page, and at least one of them
  contains the evidence string (so the gold label is grounded, not guessed).
- unanswerable: the evidence term appears nowhere in the corpus (case-insensitive),
  a cheap guard against questions the docs actually do answer.

Run: uv run python evals/check_dataset.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from flutter_docs_rag.ingest.sources import iter_pages

QUESTIONS = Path(__file__).with_name("questions.jsonl")


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    pages = {url: raw for _, url, raw in iter_pages()}
    corpus_lower = "\n".join(pages.values()).lower()
    problems = 0
    for q in load_questions():
        if q["answerable"]:
            missing = [u for u in q["expected_urls"] if u not in pages]
            has_evidence = any(q["evidence"] in pages.get(u, "") for u in q["expected_urls"])
            if missing or not has_evidence:
                problems += 1
                print(f"FAIL {q['id']}: missing={missing} evidence_found={has_evidence}")
        else:
            hits = corpus_lower.count(q["evidence"].lower())
            if hits and q.get("reviewed"):
                print(f"REVIEWED {q['id']}: '{q['evidence']}' appears {hits}x; {q['reviewed']}")
            elif hits:
                problems += 1
                where = [u for u, raw in pages.items() if q["evidence"].lower() in raw.lower()][:3]
                print(f"CHECK {q['id']}: '{q['evidence']}' appears {hits}x, e.g. {where}")
    total = len(load_questions())
    print(f"{total} questions, {problems} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
