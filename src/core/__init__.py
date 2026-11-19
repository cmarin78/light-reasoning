"""Core Synap cognitive session orchestration layer.

Provides :class:`ChatSession` and the embedding backends independently of
delivery adapters (CLI, HTTP Gateway), keeping the package dependency graph
strictly acyclic.
"""

from __future__ import annotations

from .session import (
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
