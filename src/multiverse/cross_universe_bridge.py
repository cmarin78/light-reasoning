"""Canonical entity bridging across universes (Synap, Phase 4).

Abstract concepts and verified patterns are global, while the episodes that
produced them are not. The bridge resolves a concept extracted in one
universe onto the shared canonical ontology:

1. **Lexical normalisation** — case folding, symbol stripping and an alias
   table collapse the many spellings of a concept onto one key
   (``KV-Cache``/``kv_cache``/``key-value cache`` ->
   ``concept:kv_cache_management``).
2. **Vector space linking** — when the lexical key is unknown, the embedding
   is matched against the global USearch index; a cosine similarity of at
   least 0.92 aliases the concept to the existing canonical node instead of
   duplicating it.
3. **Cross-universe edge** — the universe is linked to the canonical concept
   with ``ACTIVATES`` and scoped with ``CONTAINS``.
"""

from __future__ import annotations

import re
from typing import Any, Final, Mapping

import numpy as np

from storage.kuzu_graph import KuzuGraphEngine
from storage.vector_index import VectorIndex

__all__ = ["CrossUniverseBridge", "CANONICAL_ALIASES", "canonical_key"]

#: Prefix of every canonical concept identifier.
CANONICAL_PREFIX: Final[str] = "concept:"

#: Alias table of the multiverse ontology: every spelling maps onto the
#: canonical concept key.
CANONICAL_ALIASES: Final[dict[str, str]] = {
    "kv_cache": "kv_cache_management",
    "kv cache": "kv_cache_management",
    "kv-cache": "kv_cache_management",
    "key value cache": "kv_cache_management",
    "key-value cache": "kv_cache_management",
    "key_value_cache": "kv_cache_management",
    "flash_attention": "flash_attention_2",
    "flash attention": "flash_attention_2",
    "flash-attention": "flash_attention_2",
    "flashattention": "flash_attention_2",
    "flashattention2": "flash_attention_2",
    "flashattention_2": "flash_attention_2",
    "usearch": "hnsw_vector_index",
    "hnsw": "hnsw_vector_index",
    "vector_index": "hnsw_vector_index",
    "duckdb": "duckdb_wal",
    "duckdb wal": "duckdb_wal",
    "duck_db": "duckdb_wal",
    "kuzu": "kuzu_graph_engine",
    "kuzu_db": "kuzu_graph_engine",
    "kuzudb": "kuzu_graph_engine",
    "q4_0": "q4_0_kv_cache",
    "q4 0": "q4_0_kv_cache",
    "q4_0 kv cache": "q4_0_kv_cache",
    "fp8": "fp8_kv_cache",
    "fp8 kv cache": "fp8_kv_cache",
}

_SYMBOL_PATTERN: Final[re.Pattern[str]] = re.compile(r"[^0-9a-z]+")
_WHITESPACE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\s+")


def canonical_key(name: str) -> str:
    """Return the canonical ontology key of a concept name.

    The name is lowercased, stripped of symbols and normalised through the
    alias table; ``KV-Cache Quantization`` becomes ``kv_cache_quantization``.
    """
    cleaned = _WHITESPACE_PATTERN.sub(" ", name.strip().lower())
    symbolised = _SYMBOL_PATTERN.sub("_", cleaned).strip("_")
    if not symbolised:
        return ""
    alias = CANONICAL_ALIASES.get(symbolised)
    if alias is not None:
        return alias
    alias = CANONICAL_ALIASES.get(symbolised.replace("_", " "))
    if alias is not None:
        return alias
    return symbolised


class CrossUniverseBridge:
    """Resolves local concepts onto the global canonical ontology."""

    def __init__(
        self,
        kuzu_engine: KuzuGraphEngine,
        vector_index: VectorIndex,
        similarity_threshold: float = 0.92,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be within [0.0, 1.0]")
        self.kuzu_engine = kuzu_engine
        self.vector_index = vector_index
        self.similarity_threshold = similarity_threshold

    # ------------------------------------------------------------------
    # Canonical resolution
    # ------------------------------------------------------------------
    def resolve_or_create_canonical_concept(
        self,
        universe_id: str,
        name: str,
        domain: str,
        embedding: np.ndarray,
        state: str = "ACTIVE",
        penalty_weight: float = 0.0,
    ) -> str:
        """Resolve a concept to its canonical identifier.

        Returns the canonical concept id (``concept:<key>``). The concept is
        created in the graph when it is unknown, and the universe is linked to
        it in every case.
        """
        if not universe_id:
            raise ValueError("universe_id must be a non-empty string")
        if not name.strip():
            raise ValueError("name must be a non-empty string")

        key = canonical_key(name)
        if not key:
            raise ValueError(f"concept name {name!r} cannot be normalised")
        canonical_id = f"{CANONICAL_PREFIX}{key}"

        resolved = self._resolve_by_vector(embedding, key)
        if resolved is not None:
            canonical_id = resolved

        existing = self.kuzu_engine.get_concept(canonical_id)
        if existing is None:
            self.kuzu_engine.upsert_concept(
                canonical_id,
                name.strip(),
                domain,
                state,
                penalty_weight,
            )
        elif state == "FAILED_DEAD_END":
            self.kuzu_engine.set_concept_state(
                canonical_id,
                state,
                max(float(existing["penalty_weight"]), float(penalty_weight)),
            )

        self.vector_index.add(canonical_id, embedding)
        self.kuzu_engine.link_universe_contains_bulk(
            universe_id, "Concept", [canonical_id]
        )
        self.kuzu_engine.link_universe_activates(universe_id, canonical_id)
        return canonical_id

    def _resolve_by_vector(self, embedding: np.ndarray, key: str) -> str | None:
        """Return the canonical id of a vector-similar concept, if any."""
        if len(self.vector_index) == 0:
            return None
        hits = self.vector_index.search(embedding, top_k=1)
        if not hits:
            return None
        candidate_id, similarity = hits[0]
        if similarity < self.similarity_threshold:
            return None
        if not candidate_id.startswith(CANONICAL_PREFIX):
            return None
        return candidate_id

    # ------------------------------------------------------------------
    # Success transfer
    # ------------------------------------------------------------------
    def link_cross_universe_success(
        self,
        source_universe_id: str,
        decision_id: str,
        concept_id: str,
        impact_score: float = 1.0,
    ) -> None:
        """Transfer a verified success of one universe to the ontology.

        The decision is bound to the canonical concept and the concept is
        promoted to ``VALIDATED``: the pattern is now globally known to work,
        so other universes can reuse it without re-deriving it.
        """
        if not source_universe_id:
            raise ValueError("source_universe_id must be a non-empty string")
        if not decision_id:
            raise ValueError("decision_id must be a non-empty string")
        if not concept_id:
            raise ValueError("concept_id must be a non-empty string")

        self.kuzu_engine.link_activates(
            "Decision", decision_id, concept_id, weight=impact_score
        )
        self.kuzu_engine.link_universe_contains_bulk(
            source_universe_id, "Concept", [concept_id]
        )
        self.kuzu_engine.link_universe_activates(
            source_universe_id, concept_id, weight=impact_score
        )
        concept = self.kuzu_engine.get_concept(concept_id)
        if concept is not None and concept["state"] != "FAILED_DEAD_END":
            self.kuzu_engine.set_concept_state(concept_id, "VALIDATED")

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def canonical_concepts(self) -> list[str]:
        """Return every canonical concept id of the ontology."""
        return sorted(
            concept_id
            for concept_id in self.kuzu_engine.fetch_ids("Concept")
            if concept_id.startswith(CANONICAL_PREFIX)
        )

    def resolve_by_alias(self, name: str) -> str:
        """Return the canonical id a name would resolve to (no graph access)."""
        key = canonical_key(name)
        return f"{CANONICAL_PREFIX}{key}" if key else ""

    def describe_resolution(
        self,
        name: str,
        embedding: np.ndarray,
    ) -> Mapping[str, Any]:
        """Describe how a concept would be resolved (diagnostics)."""
        key = canonical_key(name)
        vector_match = self._resolve_by_vector(embedding, key)
        return {
            "name": name,
            "canonical_key": key,
            "lexical_id": f"{CANONICAL_PREFIX}{key}" if key else "",
            "vector_match": vector_match,
            "resolution": "vector" if vector_match else "lexical",
        }
