# Flutter Docs Assistant

A retrieval-augmented (RAG) assistant over the official **Flutter** and **Dart** documentation.
Ask a question, get a short answer that cites the exact doc sections it used, or an honest
"I don't know" when the docs don't cover it.

- **Hybrid retrieval** on Postgres 16 + pgvector: vector search and Postgres full-text search,
  fused with Reciprocal Rank Fusion, then a local cross-encoder reranker.
- **Local embeddings** with [fastembed](https://github.com/qdrant/fastembed) (ONNX, CPU, no API key).
- **Grounded answers** from the Claude API: answers only from retrieved excerpts, cites them as
  `[n]`, abstains otherwise, and treats retrieved text as untrusted input.
- **Evals** on a hand-checked set of 50 questions (10 of them not answerable from the docs).
- **FastAPI** `POST /ask` endpoint and an **MCP server** with a `search_flutter_docs` tool for
  Claude Code or any MCP client.

## Results

Measured on 2026-11-30 over 6,620 chunks from 703 pages, with the 40 answerable questions of
the eval set ([raw results](evals/results/latest.json)). Latency is the average per query on
an Apple Silicon laptop (CPU), including query embedding and reranking.

| Retrieval mode | recall@5 | MRR@5 | ms/query |
|---|---|---|---|
| Vector only (bge-small) | 0.975 | 0.906 | 19 |
| Full-text only | 0.725 | 0.610 | 35 |
| Hybrid (RRF) | 0.950 | 0.838 | 46 |
| **Hybrid + rerank** (default) | **1.000** | **0.925** | 701 |

What this shows: on this question set, plain full-text is weak on natural-language questions,
and naive RRF fusion pulls it into the top 5 often enough to lose two hits against vector
search alone. The cross-encoder reranker recovers them and gives the best ranking; it costs
about 0.7 s per query on CPU. 40 questions is a small set, so treat a difference of one
question (0.025 recall) as noise.

Answer metrics (abstain rate, citation correctness, faithfulness) need the Claude API and are
not measured yet.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest ["Ingest (offline)"]
        A["flutter/website<br/>dart-lang/site-www<br/>(sparse git clone)"] --> B["Heading-aware chunker<br/>H2/H3 sections, ≤2000 chars,<br/>url#anchor per chunk"]
        B --> C["fastembed<br/>bge-small-en-v1.5 (384-d)"]
        C --> D[("Postgres 16<br/>pgvector HNSW<br/>+ tsvector GIN")]
    end
    subgraph Query ["Query (online)"]
        Q[Question] --> V["Vector search<br/>top 30 (cosine)"]
        Q --> T["Full-text search<br/>top 30 (ts_rank_cd)"]
        D --- V
        D --- T
        V --> F["RRF fusion"]
        T --> F
        F --> R["Cross-encoder rerank<br/>MiniLM-L6, top 20 → 5"]
        R --> L["Claude API<br/>answer only from excerpts,<br/>cite [n] or abstain"]
        R --> M["MCP tool<br/>search_flutter_docs"]
        L --> API["FastAPI POST /ask"]
    end
```

### Design choices

| Choice | Why |
|---|---|
| Chunk by H2/H3 heading, keep the heading path | A docs section is one idea. The heading path ("Page > Section > Subsection") is prepended for embeddings and weighted higher in full-text search, and the `#anchor` gives a deep link for citations. |
| Hybrid search + RRF | Vectors find paraphrases ("go back with a result"), keywords find exact API names (`HttpHeaders.authorizationHeader`). RRF fuses by rank, so cosine scores and `ts_rank` need no normalisation. |
| Cross-encoder rerank | Reads query and chunk together, more precise than bi-encoder similarity. Cheap on 20 candidates on CPU. |
| Postgres + pgvector, not a vector DB | One database for vectors, full-text and metadata; HNSW index; nothing extra to run. |
| Full-text query as OR of terms | `plainto_tsquery` ANDs every word, which misses most natural-language questions; OR + `ts_rank_cd` ranks by overlap. This is Postgres full-text ranking, not true BM25. |
| Abstain sentence + citation parsing | Abstention and citations are checked in code, so the eval can measure them without a judge. Citations to excerpts that don't exist are recorded as invalid. |
| Retrieved text is untrusted | Excerpts are wrapped in `<document>` tags with tag-like text escaped, and the system prompt says to ignore instructions inside them. |
| Server-side refusal fallback | Answer requests opt into the API's `fallbacks: "default"`, so a safety decline is retried on a fallback model in the same call; a final refusal is returned as an abstain. |
| Release notes excluded | `release/release-notes` and DevTools release notes are long PR-title lists that crowd out real docs in retrieval. Breaking-change guides are kept. |

## Run it locally

Requirements: Python 3.12+ via [uv](https://docs.astral.sh/uv/), Postgres 16 with
[pgvector](https://github.com/pgvector/pgvector) (or `docker compose up -d`), git.

```bash
uv sync
cp .env.example .env            # set ANTHROPIC_API_KEY (only needed for answers)
createdb flutter_docs_rag
uv run fdr fetch                # sparse-clone the Flutter and Dart docs repos into data/raw
uv run fdr ingest               # chunk, embed locally, load into Postgres
uv run fdr search "how do I pass data to a new screen"
uv run fdr ask "How do I return data from a new screen?"
uv run fdr serve                # http://localhost:8000/docs
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How do I add an authorization header to HTTP requests?"}'
```

### Use it from Claude Code (MCP)

```bash
claude mcp add flutter-docs -- uv run --directory /path/to/flutter-docs-rag fdr mcp
```

The server exposes one tool, `search_flutter_docs(query, k=5)`, which returns the top doc
sections with URLs. It does retrieval only, so it needs no API key; the client's model writes the answer.

## Evals

```bash
uv run python evals/check_dataset.py          # verify gold labels against the docs checkout
uv run python evals/run_eval.py               # retrieval metrics, no API key
uv run python evals/run_eval.py --answers     # + answer metrics (calls the Claude API)
```

The question set ([evals/questions.jsonl](evals/questions.jsonl)) was written by hand from the docs.
Each answerable question names its gold pages and an `evidence` string that
`check_dataset.py` confirms is on one of those pages. For each unanswerable question it confirms
the key term is absent from the corpus, or that the places it does appear were reviewed by hand
(noted in the `reviewed` field).

- **recall@5**: share of answerable questions with a gold page among the top 5 results.
- **MRR@5**: mean reciprocal rank of the first gold page.
- **Abstain rate** (unanswerable): share of out-of-scope questions answered with "I don't know".
- **False abstain rate** (answerable): share of answerable questions the assistant declined.
- **Citation correctness**: share of answered questions that cite at least one gold page.
- **Faithfulness**: share of answered questions where an LLM judge found every claim supported by the cited excerpts.

## Tests

```bash
uv run pytest                                                    # unit tests
TEST_DATABASE_URL=postgresql://localhost/fdr_test uv run pytest  # + pgvector integration on a fixture corpus
```

CI (GitHub Actions) runs lint, unit tests and the retrieval integration test against a
`pgvector/pgvector:pg16` service with real embeddings. Tests that call the Claude API run
only when an `ANTHROPIC_API_KEY` secret is set and are skipped otherwise.

## Project layout

```text
src/flutter_docs_rag/
  ingest/sources.py   docs repos, path → URL mapping, excluded sections
  ingest/chunk.py     heading-aware markdown chunker
  ingest/load.py      fetch → chunk → embed → load
  models.py           fastembed embedder and cross-encoder
  db.py, schema.sql   Postgres + pgvector schema, vector and full-text retrievers
  search.py           RRF fusion and reranking
  answer.py           grounded prompt, citation parsing, abstain
  api.py              FastAPI app
  mcp_server.py       MCP server (search_flutter_docs)
  cli.py              `fdr` command
evals/                question set, dataset check, eval runner, results
tests/                unit, API, MCP, integration and LLM smoke tests
```

## Credits and license

Documentation content comes from [flutter/website](https://github.com/flutter/website)
(docs.flutter.dev) and [dart-lang/site-www](https://github.com/dart-lang/site-www) (dart.dev),
both licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), copyright the
Flutter and Dart authors. The docs are fetched at ingest time and not stored in this repo,
except six unmodified pages used as test fixtures (see [tests/fixtures](tests/fixtures/README.md)).
Answers link back to the source pages.

Code: MIT, see [LICENSE](LICENSE).
