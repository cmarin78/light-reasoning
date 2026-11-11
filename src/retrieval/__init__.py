"""Synap retrieval layer: CPU cross-encoder reranking."""

from .reranker import (
    DEFAULT_MODEL_CANDIDATES,
    CognitiveReranker,
    RerankCandidate,
    lexical_score,
)

__all__ = [
    "CognitiveReranker",
    "DEFAULT_MODEL_CANDIDATES",
    "RerankCandidate",
    "lexical_score",
]
