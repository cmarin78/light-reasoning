"""The retrieval collaborator of a chat session.

It owns the embedder, the HNSW vector index, the cross-encoder reranker and
the four-zone context assembler, together with the index persistence and the
retrieval-time ranking they need. ``ChatSession`` keeps the orchestration and
the cognitive pipeline; this stack keeps the retrieval machinery.
"""

from __future__ import annotations

import os
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any, Final, Protocol

import numpy as np

from inference.context_assembler import ContextAssembler
from retrieval.reranker import CognitiveReranker, lexical_score
from retrieval.text import STOPWORDS, TOKEN_PATTERN
from storage.ports import GraphStore
from storage.vector_index import VectorIndex

__all__ = ["RetrievalStack"]

#: Minimum ONNX Cross-Encoder logit required to retain a candidate concept.
#: Unrelated pairs cluster around -11.0 to -11.4; true EN/ES concept matches
#: score >= -8.5.
CROSS_ENCODER_MIN_LOGIT: Final[float] = -9.5

#: Documents scored per cross-encoder call. A batch pads every document to the
#: longest one, so scoring a length-sorted pool in small chunks keeps the
#: attention work proportional to the real lengths instead of the worst
#: document of the whole pool.
RERANK_BATCH_SIZE: Final[int] = 4

#: Per-thread memo of query embeddings. Several stages of one turn embed the
#: same question (semantic retrieval and procedural recall); the embedder is
#: deterministic, so recomputing the identical vector only burns CPU. It is
#: thread-local so the background extraction workers never evict the turn's
#: entry, and bounded so a long-lived process cannot grow it without limit.
EMBEDDING_MEMO_SIZE: Final[int] = 32


class Embedder(Protocol):
    """The embedding surface the stack needs."""

    def embed(self, text: str) -> np.ndarray:
        """Return the embedding of ``text`` as a 1-D float32 array."""
        ...


class _MemoizedEmbedder:
    """Bounded, thread-local memo in front of an embedder.

    Embeddings are a pure function of the text, so returning the cached vector
    is indistinguishable from recomputing it. The memo only removes repeated
    forward passes of the same text within a thread (one turn embeds its
    question in retrieval and again in procedural recall).
    """

    def __init__(self, embedder: Embedder, maxsize: int = EMBEDDING_MEMO_SIZE) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")
        self._embedder = embedder
        self._maxsize = maxsize
        self._local = threading.local()

    def embed(self, text: str) -> np.ndarray:
        cache: OrderedDict[str, np.ndarray] | None = getattr(self._local, "cache", None)
        if cache is None:
            cache = OrderedDict()
            self._local.cache = cache
        hit = cache.get(text)
        if hit is not None:
            cache.move_to_end(text)
            return hit
        vector = self._embedder.embed(text)
        cache[text] = vector
        if len(cache) > self._maxsize:
            cache.popitem(last=False)
        return vector



class RetrievalStack:
    """Owns the retrieval state and the ranking of one session."""

    def __init__(
        self,
        db_path: str,
        *,
        graph: GraphStore,
        embedder: Embedder,
        dimensions: int,
        min_similarity: float,
        embedder_tag: str,
        lexical_guard: bool,
    ) -> None:
        self.graph = graph
        self.embedder: Embedder = _MemoizedEmbedder(embedder)
        self.min_similarity = min_similarity
        self.embedder_tag = embedder_tag
        #: Verify lexical overlap before trusting a hash-embedder similarity.
        self.lexical_guard = lexical_guard
        self.reranker = CognitiveReranker()
        self.assembler = ContextAssembler()
        self.vector_index = VectorIndex(dimensions=dimensions, capacity=100_000)
        self.index_path = f"{os.path.abspath(db_path)}.usearch"
        self.embedder_tag_path = f"{self.index_path}.embedder"
        self._indexed_concepts = 0
        self._load()

    def __len__(self) -> int:
        """Return how many concepts are indexed."""
        return len(self.vector_index)

    # ------------------------------------------------------------------
    # Persistence and synchronization
    # ------------------------------------------------------------------
    def _load(self) -> None:
        """Load the persisted HNSW index when it matches this embedder space."""
        if not (
            os.path.isfile(self.index_path) and os.path.isfile(self.embedder_tag_path)
        ):
            return
        try:
            with open(self.embedder_tag_path, "r", encoding="utf-8") as handle:
                saved_tag = handle.read().strip()
            if saved_tag == self.embedder_tag:
                self.vector_index.load(self.index_path)
        except Exception:
            pass

    def save(self) -> None:
        """Persist the HNSW index and its embedder space tag to disk."""
        if len(self.vector_index) == 0:
            return
        try:
            self.vector_index.save(self.index_path)
            with open(self.embedder_tag_path, "w", encoding="utf-8") as handle:
                handle.write(self.embedder_tag)
        except Exception:
            pass

    def reindex_concepts(self) -> int:
        """Embed the concepts of the graph into the vector index."""
        rows = self.graph.fetch_query(
            "MATCH (c:Concept) RETURN c.id, c.name, c.domain"
        )
        indexed = 0
        for row in rows:
            concept_id = str(row[0])
            if concept_id in self.vector_index:
                continue
            text = f"{row[1]} {row[2]}"
            self.vector_index.add(concept_id, self.embedder.embed(text))
            indexed += 1
        self._indexed_concepts = len(self.vector_index)
        if indexed > 0:
            self.save()
        return indexed

    def sync_index(self) -> None:
        """Index the concepts created since the last synchronisation."""
        total = self.graph.count_rows("Concept")
        if total == self._indexed_concepts:
            return
        self.reindex_concepts()

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        *,
        top_k: int,
        subqueries: Sequence[str] = (),
    ) -> list[tuple[str, float]]:
        """Embed the query and its sub-queries, merge the hits and filter them."""
        embedding = self.embedder.embed(query)
        merged_hits: dict[str, float] = {}
        for key, score in self.vector_index.search(embedding, top_k=top_k):
            if score > merged_hits.get(key, -1.0):
                merged_hits[key] = float(score)

        # Multi-entity retrieval: when a question mentions several distinct
        # entities, search each sub-query so one averaged embedding cannot
        # drown out the secondary entities.
        for subquery in subqueries:
            sub_embedding = self.embedder.embed(subquery)
            for key, score in self.vector_index.search(sub_embedding, top_k=5):
                if score > merged_hits.get(key, -1.0):
                    merged_hits[key] = float(score)

        return sorted(
            (
                (key, score)
                for key, score in merged_hits.items()
                if score >= self.min_similarity
            ),
            key=lambda item: -item[1],
        )

    def score_documents(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return the cross-encoder score of every document, batched by length.

        Cross-encoder logits are independent per ``(query, document)`` pair,
        but a batch pads every document to the longest one: one long concept
        name makes the whole pool pay its attention cost. Sorting by length and
        scoring ``RERANK_BATCH_SIZE`` documents at a time keeps each padded
        batch short while every individual score stays exactly the same, and
        the results are scattered back to the caller's order.

        The lexical backend is scored in one call on purpose: its BM25
        statistics (idf, average document length) depend on the whole pool, so
        splitting it would change the scores.
        """
        docs = list(documents)
        if not docs:
            return []
        if not self.reranker.is_cross_encoder or len(docs) <= RERANK_BATCH_SIZE:
            return [float(score) for score in self.reranker.score(query, docs)]
        order = sorted(range(len(docs)), key=lambda index: (len(docs[index]), index))
        scores = [0.0] * len(docs)
        for start in range(0, len(order), RERANK_BATCH_SIZE):
            batch = order[start : start + RERANK_BATCH_SIZE]
            batch_scores = self.reranker.score(query, [docs[index] for index in batch])
            for index, score in zip(batch, batch_scores):
                scores[index] = float(score)
        return scores

    def rerank_concepts(
        self,
        query: str,
        candidates: list[tuple[str, float]],
        subqueries: Sequence[str] = (),
    ) -> list[tuple[str, float]]:
        """Re-score the retrieved concepts against the question and prune hash collisions."""
        if not candidates:
            return []
        ids = [key for key, _ in candidates]
        texts: dict[str, str] = {}
        names_only: dict[str, str] = {}
        try:
            rows = self.graph.fetch_query(
                "MATCH (c:Concept) WHERE c.id IN $ids RETURN c.id, c.name, c.domain",
                {"ids": ids},
            )
            texts = {
                str(row[0]): f"{row[1]} {row[2]} {row[0]}".strip() for row in rows
            }
            names_only = {
                str(row[0]): f"{row[1]} {row[0]}".strip() for row in rows
            }
        except Exception:  # pragma: no cover - the graph is optional here
            texts = {}
            names_only = {}

        # With a hash embedder, verify lexical/stem overlap to eliminate
        # accidental birthday-paradox collisions (e.g. "tailscale" vs "serializacion").
        if self.lexical_guard:
            norm_q = "".join(
                c
                for c in unicodedata.normalize("NFKD", query)
                if not unicodedata.combining(c)
            ).lower()
            q_tokens = {
                t for t in TOKEN_PATTERN.findall(norm_q) if len(t) > 1 and t not in STOPWORDS
            }
            q_stems = {t[:5] for t in q_tokens if len(t) >= 5}
            verified: list[tuple[str, float]] = []
            for key, score in candidates:
                raw_label = names_only.get(key, key)
                norm_c = "".join(
                    c
                    for c in unicodedata.normalize("NFKD", raw_label)
                    if not unicodedata.combining(c)
                ).lower()
                c_tokens = {
                    t
                    for part in TOKEN_PATTERN.findall(norm_c)
                    for t in part.split("_")
                    if len(t) > 1 and t not in STOPWORDS
                }
                c_stems = {t[:5] for t in c_tokens if len(t) >= 5}
                if (q_tokens & c_tokens) or (q_stems & c_stems):
                    verified.append((key, score))
            candidates = verified
            if not candidates:
                return []

        documents = [texts.get(key, key) for key, _ in candidates]
        if self.reranker.is_cross_encoder:
            best_scores = self.score_documents(query, documents)
            for subquery in subqueries:
                sub_scores = self.score_documents(subquery, documents)
                for idx, score in enumerate(sub_scores):
                    best_scores[idx] = max(best_scores[idx], score)
            kept = [
                (candidates[idx], best_scores[idx])
                for idx in range(len(candidates))
                if best_scores[idx] >= CROSS_ENCODER_MIN_LOGIT
            ]
            kept.sort(key=lambda item: -item[1])
            return [candidate for candidate, _ in kept]

        if len(candidates) <= 1:
            return candidates
        order = self.reranker.rerank_indices(query, documents, top_k=len(documents))
        return [candidates[index] for index in order]

    def rerank_turns(
        self,
        query: str,
        turns: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Keep the rolling-buffer turns within the <50ms fast-path SLA.

        When the buffer holds <= 50 turns, preserves complete chronological
        history. Above 50 turns, retains the 30 most recent turns for
        conversational continuity and selects the 20 most relevant earlier
        buffer turns via the sub-millisecond lexical scorer (avoiding running
        the neural Cross-Encoder over hundreds of rolling turns per query).
        """
        if len(turns) <= 1:
            return turns
        ordered = sorted(turns, key=lambda turn: int(turn.get("timestamp", 0)))
        if len(ordered) <= 50:
            return ordered
        recent = ordered[-30:]
        older = ordered[:-30]
        older_docs = [str(turn.get("content", "")) for turn in older]
        scores = lexical_score(query, older_docs)
        top_older_idx = sorted(
            range(len(older)),
            key=lambda idx: (-scores[idx], idx),
        )[:20]
        selected = [older[idx] for idx in top_older_idx] + recent
        selected.sort(key=lambda turn: int(turn.get("timestamp", 0)))
        return selected
