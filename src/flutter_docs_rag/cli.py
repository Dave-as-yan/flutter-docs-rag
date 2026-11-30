"""Command line: `fdr fetch | ingest | search | ask | serve | mcp`."""

from __future__ import annotations

import argparse
import json


def main() -> None:
    p = argparse.ArgumentParser(prog="fdr", description="Flutter Docs Assistant (RAG)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="sparse-clone the Flutter and Dart docs repos")
    sub.add_parser("ingest", help="chunk, embed and load the docs into Postgres")
    s = sub.add_parser("search", help="retrieve chunks for a query")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--mode", default="hybrid_rerank", choices=["vector", "text", "hybrid", "hybrid_rerank"])
    a = sub.add_parser("ask", help="answer a question with citations (needs ANTHROPIC_API_KEY)")
    a.add_argument("question")
    a.add_argument("-k", type=int, default=5)
    srv = sub.add_parser("serve", help="run the FastAPI server")
    srv.add_argument("--port", type=int, default=8000)
    sub.add_parser("mcp", help="run the MCP server over stdio")
    args = p.parse_args()

    if args.cmd == "fetch":
        from flutter_docs_rag.ingest.load import fetch

        fetch()
    elif args.cmd == "ingest":
        from flutter_docs_rag.ingest.load import ingest

        ingest()
    elif args.cmd == "search":
        from flutter_docs_rag import db
        from flutter_docs_rag.search import search

        for i, h in enumerate(search(db.connect(), args.query, args.k, args.mode), start=1):
            print(f"[{i}] {h.score:.3f}  {' > '.join(h.heading_path)}\n    {h.url}")
    elif args.cmd == "ask":
        from flutter_docs_rag import db
        from flutter_docs_rag.answer import answer
        from flutter_docs_rag.search import search

        result = answer(args.question, search(db.connect(), args.question, args.k))
        print(result.text)
        print("\nSources:")
        for i in result.cited:
            print(f"  [{i}] {result.sources[i - 1].url}")
        print(json.dumps({"abstained": result.abstained, "usage": result.usage}))
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("flutter_docs_rag.api:app", port=args.port)
    elif args.cmd == "mcp":
        from flutter_docs_rag.mcp_server import server

        server.run()


if __name__ == "__main__":
    main()
