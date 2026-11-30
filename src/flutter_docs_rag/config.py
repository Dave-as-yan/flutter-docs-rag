"""Runtime settings, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "postgresql://localhost/flutter_docs_rag")
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    embed_dim: int = int(os.getenv("EMBED_DIM", "384"))
    rerank_model: str = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    answer_model: str = os.getenv("ANSWER_MODEL", "claude-opus-5-5")
    judge_model: str = os.getenv("JUDGE_MODEL", "claude-haiku-5-5")
    raw_dir: Path = Path(os.getenv("RAW_DIR", str(PROJECT_ROOT / "data" / "raw")))
    # How many candidates each retriever returns before fusion, and how many
    # fused results go to the reranker.
    candidates: int = int(os.getenv("CANDIDATES", "30"))
    rerank_pool: int = int(os.getenv("RERANK_POOL", "20"))


settings = Settings()
