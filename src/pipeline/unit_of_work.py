"""One unit of work over the three memory stores of an extraction batch.

Kùzu, DuckDB and USearch share no transaction manager, so this unit orders
the participants and states exactly what it guarantees:

- the WAL is written first: it is the durable, append-only intent log, and
  every later step is idempotent on retry;
- the graph writes run in ONE Kùzu transaction and commit as a whole
  (nested writes join it instead of opening a second one);
- the vector index is staged and applied only after the graph commit,
  because it is a derived index that can always be rebuilt from the graph.

A failure before the graph commit rolls the graph back and discards the
staged vectors. A vector failure after the commit surfaces the error; the
idempotent batch retry re-applies both stores, so no write is lost.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from types import TracebackType
from typing import Literal

import numpy as np

from storage.episodic_log import EpisodicWAL
from storage.ports import GraphStore
from storage.vector_index import VectorIndex

__all__ = ["MemoryUnitOfWork"]


class MemoryUnitOfWork:
    """Coordinates the graph, the WAL and the vector index of one batch."""

    def __init__(
        self,
        graph: GraphStore,
        wal: EpisodicWAL,
        vector_index: VectorIndex | None = None,
    ) -> None:
        self._graph = graph
        self._wal = wal
        self._vector_index = vector_index
        self._transaction: AbstractContextManager[None] | None = None
        self._staged_vectors: list[tuple[str, np.ndarray]] = []

    def __enter__(self) -> "MemoryUnitOfWork":
        self._transaction = self._graph.transaction()
        self._transaction.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        self._staged_vectors.clear()
        if self._transaction is not None:
            transaction, self._transaction = self._transaction, None
            transaction.__exit__(exc_type, exc, traceback)
        return False

    # ------------------------------------------------------------------
    # Participants
    # ------------------------------------------------------------------
    def append_event(
        self,
        event_id: str,
        universe_id: str,
        turn_index: int,
        role: str,
        content: str,
    ) -> str:
        """Write the raw turn to the durable WAL and return its content hash."""
        return self._wal.append_event(event_id, universe_id, turn_index, role, content)

    def stage_vector(self, concept_id: str, vector: np.ndarray) -> None:
        """Stage a vector entry to apply after the graph commit."""
        if self._vector_index is None:
            return
        self._staged_vectors.append((concept_id, vector))

    def commit(self) -> None:
        """Commit the graph transaction and then apply the staged vectors."""
        if self._transaction is None:
            raise RuntimeError("the unit of work is not active")
        transaction, self._transaction = self._transaction, None
        transaction.__exit__(None, None, None)
        if self._vector_index is not None and self._staged_vectors:
            self._vector_index.add_batch(self._staged_vectors)
        self._staged_vectors.clear()
