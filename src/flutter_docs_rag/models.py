"""Local ONNX models (fastembed): no API key, run on CPU. Loaded once per process."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import lru_cache

import numpy as np

from flutter_docs_rag.config import settings


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=settings.embed_model)


@lru_cache(maxsize=1)
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=settings.rerank_model)


def embed_passages(texts: Sequence[str], batch_size: int = 64) -> Iterable[np.ndarray]:
    return _embedder().passage_embed(texts, batch_size=batch_size)


def embed_query(text: str) -> np.ndarray:
    return next(iter(_embedder().query_embed(text)))


def rerank_scores(query: str, docs: Sequence[str]) -> list[float]:
    return list(_reranker().rerank(query, docs))
