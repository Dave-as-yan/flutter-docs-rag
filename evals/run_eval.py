"""Evaluate retrieval and answers on the hand-checked question set.

Retrieval (no API key): recall@5 and MRR@5 per retrieval mode, on answerable
questions. A hit counts when its page URL (anchor stripped) is one of the
expected pages.

Answers (--answers, needs ANTHROPIC_API_KEY), with the full pipeline
(hybrid + rerank, k=5):
- abstain rate on unanswerable questions (higher is better),
- false-abstain rate on answerable questions (lower is better),
- citation correctness: share of answered questions whose citations point to
  at least one expected page, plus citations to non-existent excerpts,
- faithfulness: an LLM judge checks that every claim is supported by the
  excerpts the answer cites.

Run:
  uv run python evals/run_eval.py                 # retrieval only
  uv run python evals/run_eval.py --answers       # + answers and judge
  uv run python evals/run_eval.py --limit 10      # first N questions
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from flutter_docs_rag import db
from flutter_docs_rag.answer import Answer, answer, build_user_message
from flutter_docs_rag.config import settings
from flutter_docs_rag.search import search

HERE = Path(__file__).parent
MODES = ("vector", "text", "hybrid", "hybrid_rerank")
K = 5


def page(url: str) -> str:
    return url.split("#", 1)[0]


def load_questions(limit: int | None = None) -> list[dict]:
    qs = [json.loads(line) for line in (HERE / "questions.jsonl").read_text().splitlines() if line.strip()]
    return qs[:limit] if limit else qs


@dataclass
class RetrievalScore:
    recall: float
    mrr: float
    n: int


def score_retrieval(ranked_urls: list[list[str]], expected: list[list[str]]) -> RetrievalScore:
    """ranked_urls[i]: result URLs for question i; expected[i]: gold page URLs."""
    hits, rr = 0, 0.0
    for urls, gold in zip(ranked_urls, expected, strict=True):
        gold_set = set(gold)
        rank = next((r for r, u in enumerate(urls[:K], start=1) if page(u) in gold_set), None)
        if rank:
            hits += 1
            rr += 1.0 / rank
    n = len(expected)
    return RetrievalScore(hits / n if n else 0.0, rr / n if n else 0.0, n)


def eval_retrieval(conn, questions: list[dict]) -> dict:
    answerable = [q for q in questions if q["answerable"]]
    out = {}
    for mode in MODES:
        t0 = time.time()
        ranked = [[h.url for h in search(conn, q["question"], K, mode)] for q in answerable]
        s = score_retrieval(ranked, [q["expected_urls"] for q in answerable])
        out[mode] = {
            "recall@5": round(s.recall, 3),
            "mrr@5": round(s.mrr, 3),
            "n": s.n,
            "ms_per_query": round(1000 * (time.time() - t0) / max(s.n, 1)),
        }
        misses = [q["id"] for q, urls in zip(answerable, ranked, strict=True)
                  if not any(page(u) in q["expected_urls"] for u in urls)]
        out[mode]["misses"] = misses
        print(f"{mode:14s} recall@5={s.recall:.3f} mrr@5={s.mrr:.3f} misses={misses}")
    return out


class Verdict(BaseModel):
    faithful: bool
    unsupported_claims: list[str]


JUDGE_PROMPT = """You check whether an answer is faithful to the documentation excerpts it cites.

An answer is faithful when every factual claim in it is supported by the excerpts it cites \
(the [n] markers). Claims without a citation, or with a citation to an excerpt that does not \
support them, are unsupported. Code shown in an answer counts as supported when it follows \
the excerpts. Do not judge whether the answer is complete or helpful, only whether it is supported.

{documents}

<answer>
{answer}
</answer>

List each unsupported claim (empty list if none) and set faithful accordingly."""


def judge(client, ans: Answer) -> Verdict:
    response = client.messages.parse(
        model=settings.judge_model,
        max_tokens=4096,
        messages=[{
            "role": "user",
            "content": JUDGE_PROMPT.format(
                documents=build_user_message(ans.question, ans.sources), answer=ans.text
            ),
        }],
        output_format=Verdict,
    )
    return response.parsed_output


def eval_answers(conn, questions: list[dict]) -> dict:
    import anthropic

    client = anthropic.Anthropic()
    rows = []
    for q in questions:
        hits = search(conn, q["question"], K)
        ans = answer(q["question"], hits, client=client)
        row = {
            "id": q["id"],
            "answerable": q["answerable"],
            "abstained": ans.abstained,
            "cited_pages": sorted({page(h.url) for h in ans.cited_sources}),
            "invalid_citations": ans.invalid_citations,
            "usage": ans.usage,
            "answer": ans.text,
        }
        if q["answerable"] and not ans.abstained:
            row["citation_correct"] = any(p in q["expected_urls"] for p in row["cited_pages"])
            v = judge(client, ans)
            row["faithful"] = v.faithful
            row["unsupported_claims"] = v.unsupported_claims
        rows.append(row)
        flag = "ABSTAIN" if ans.abstained else ("ok" if row.get("faithful", True) else "UNFAITHFUL")
        print(f"{q['id']} {flag} cites={row['cited_pages'][:2]}")

    ans_q = [r for r in rows if r["answerable"]]
    un_q = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans_q if not r["abstained"]]

    def share(xs, key):
        return round(sum(1 for x in xs if x.get(key)) / len(xs), 3) if xs else None

    summary = {
        "n_answerable": len(ans_q),
        "n_unanswerable": len(un_q),
        "abstain_rate_unanswerable": share(un_q, "abstained"),
        "false_abstain_rate_answerable": share(ans_q, "abstained"),
        "citation_correctness": share(answered, "citation_correct"),
        "faithfulness": share(answered, "faithful"),
        "answers_with_invalid_citations": sum(1 for r in rows if r["invalid_citations"]),
        "input_tokens": sum(r["usage"].get("input_tokens", 0) for r in rows),
        "output_tokens": sum(r["usage"].get("output_tokens", 0) for r in rows),
        "answer_model": settings.answer_model,
        "judge_model": settings.judge_model,
    }
    print(json.dumps(summary, indent=2))
    return {"summary": summary, "rows": rows}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--answers", action="store_true", help="also evaluate answers (needs ANTHROPIC_API_KEY)")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", default=str(HERE / "results" / "latest.json"))
    args = p.parse_args()

    conn = db.connect()
    questions = load_questions(args.limit)
    result = {
        "date": time.strftime("%Y-%m-%d"),
        "chunks": db.count(conn),
        "embed_model": settings.embed_model,
        "rerank_model": settings.rerank_model,
        "retrieval": eval_retrieval(conn, questions),
    }
    if args.answers:
        result["answers"] = eval_answers(conn, questions)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
