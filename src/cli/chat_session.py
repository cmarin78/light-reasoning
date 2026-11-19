"""Backwards-compatibility shim for :mod:`core.session`.

``ChatSession`` and its embedding backends live in :mod:`core.session` so
that both the CLI and the HTTP Gateway depend downward on ``core`` without
creating a circular dependency between ``cli`` and ``gateway``.
"""

from __future__ import annotations

from core.session import (
    DEFAULT_MAX_TOKENS,
    EMBEDDING_DIMENSIONS,
    NEURAL_RETRIEVAL_MIN_SIMILARITY,
    RETRIEVAL_MIN_SIMILARITY,
    RETRIEVAL_TOP_K,
    SYSTEM_MANIFEST,
    BaseEmbedder,
    ChatSession,
    FastEmbedder,
    LocalHashEmbedder,
    OnnxEmbedder,
    PreparedTurn,
    build_embedder,
)

__all__ = [
    "BaseEmbedder",
    "ChatSession",
    "DEFAULT_MAX_TOKENS",
    "EMBEDDING_DIMENSIONS",
    "FastEmbedder",
    "LocalHashEmbedder",
    "NEURAL_RETRIEVAL_MIN_SIMILARITY",
    "OnnxEmbedder",
    "PreparedTurn",
    "RETRIEVAL_MIN_SIMILARITY",
    "RETRIEVAL_TOP_K",
    "SYSTEM_MANIFEST",
    "build_embedder",
]
