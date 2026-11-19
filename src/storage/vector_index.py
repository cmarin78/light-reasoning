"""In-process HNSW vector index (Synap, Phase 1).

Backed by USearch's AVX-512 accelerated ``usearch.index.Index``. The index is
fully embedded in the host process: no sockets, no daemon, no client/server
round-trip. Concept embeddings are 384-dimensional ``float32`` vectors scored
with cosine similarity.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Final, Sequence

import numpy as np
from usearch.index import Index

__all__ = ["VectorIndex", "DEFAULT_DIMENSIONS", "DEFAULT_METRIC"]

DEFAULT_DIMENSIONS: Final[int] = 384
DEFAULT_METRIC: Final[str] = "cos"
DEFAULT_DTYPE: Final[str] = "f32"
DEFAULT_CONNECTIVITY: Final[int] = 32
DEFAULT_EXPANSION_ADD: Final[int] = 128
DEFAULT_EXPANSION_SEARCH: Final[int] = 64

#: USearch's ``cos`` metric is a *cosine distance* (``1 - cosine_similarity``);
#: the public API of this module always reports similarities.
_METRIC_REPORTS_DISTANCE: Final[bool] = True

_KEY_MAPPING_SUFFIX: Final[str] = ".keys.json"


class VectorIndex:
    """HNSW-backed cosine similarity index over concept embeddings.

    String keys are mapped to dense ``uint64`` identifiers (USearch's native
    key space); the reverse mapping is persisted alongside the index file so
    that ``save``/``load`` round-trips are lossless.
    """

    def __init__(
        self,
        dimensions: int = DEFAULT_DIMENSIONS,
        metric: str = DEFAULT_METRIC,
        capacity: int = 100_000,
        connectivity: int = DEFAULT_CONNECTIVITY,
        expansion_add: int = DEFAULT_EXPANSION_ADD,
        expansion_search: int = DEFAULT_EXPANSION_SEARCH,
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        if capacity <= 0:
            raise ValueError("capacity must be positive")

        self.dimensions = dimensions
        self.metric = metric
        self._index = Index(
            ndim=dimensions,
            metric=metric,
            dtype=DEFAULT_DTYPE,
            connectivity=connectivity,
            expansion_add=expansion_add,
            expansion_search=expansion_search,
        )
        self._key_to_id: dict[str, int] = {}
        self._id_to_key: list[str] = []
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        with self._lock:
            return len(self._key_to_id)

    def __contains__(self, key: object) -> bool:
        """Return whether a key is indexed."""
        with self._lock:
            return isinstance(key, str) and key in self._key_to_id

    @property
    def size(self) -> int:
        """Number of indexed vectors."""
        with self._lock:
            return len(self._key_to_id)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------
    def add(self, key: str, vector: np.ndarray) -> None:
        """Insert or replace the embedding associated with ``key``."""
        payload = self._as_float32(vector)
        with self._lock:
            existing = self._key_to_id.get(key)
            if existing is not None:
                self._index.remove(existing)
                self._id_to_key[existing - 1] = key
                self._index.add(existing, payload)
                return

            new_id = len(self._id_to_key) + 1
            self._key_to_id[key] = new_id
            self._id_to_key.append(key)
            self._index.add(new_id, payload)

    def add_batch(self, items: Sequence[tuple[str, np.ndarray]]) -> int:
        """Insert many ``(key, vector)`` pairs; returns the number inserted."""
        if not items:
            return 0
        with self._lock:
            for key, vector in items:
                self.add(key, vector)
        return len(items)

    def remove(self, key: str) -> bool:
        """Remove ``key`` from the index; returns ``True`` when present."""
        with self._lock:
            existing = self._key_to_id.pop(key, None)
            if existing is None:
                return False
            self._index.remove(existing)
            self._id_to_key[existing - 1] = ""
            return True

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------
    def search(self, query_vector: np.ndarray, top_k: int = 50) -> list[tuple[str, float]]:
        """Return the ``top_k`` nearest keys with their cosine similarity.

        Results are sorted by descending similarity. An empty index yields an
        empty list.
        """
        if top_k <= 0:
            return []
        payload = self._as_float32(query_vector)
        with self._lock:
            if not self._key_to_id:
                return []
            matches = self._index.search(payload, top_k)
            keys = np.asarray(matches.keys).reshape(-1)
            distances = np.asarray(matches.distances).reshape(-1)

            results: list[tuple[str, float]] = []
            for raw_key, raw_value in zip(keys, distances):
                key = self._resolve_key(raw_key)
                if key is None:
                    continue
                results.append((key, self._to_similarity(float(raw_value))))
        results.sort(key=lambda item: (-item[1], item[0]))
        return results[:top_k]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Persist the HNSW graph and the key mapping to ``path``."""
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with self._lock:
            self._index.save(path)
            with open(path + _KEY_MAPPING_SUFFIX, "w", encoding="utf-8") as handle:
                json.dump(self._id_to_key, handle)

    def load(self, path: str) -> None:
        """Load a previously saved index (and its key mapping) from ``path``."""
        with self._lock:
            self._index.load(path)
            mapping_path = path + _KEY_MAPPING_SUFFIX
            self._id_to_key = []
            self._key_to_id = {}
            if os.path.exists(mapping_path):
                with open(mapping_path, "r", encoding="utf-8") as handle:
                    raw = json.load(handle)
                if isinstance(raw, list):
                    self._id_to_key = [str(item) for item in raw]
                    self._key_to_id = {
                        key: position + 1
                        for position, key in enumerate(self._id_to_key)
                        if key
                    }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _as_float32(self, vector: np.ndarray) -> np.ndarray:
        array = np.asarray(vector, dtype=np.float32)
        if array.ndim != 1:
            array = array.reshape(-1)
        if array.shape[0] != self.dimensions:
            raise ValueError(
                f"expected {self.dimensions}-dimensional vector, got {array.shape[0]}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("vector contains non-finite values")
        return array

    def _resolve_key(self, raw_key: Any) -> str | None:
        if isinstance(raw_key, (bytes, bytearray)):
            try:
                decoded = raw_key.decode("utf-8")
            except UnicodeDecodeError:
                return None
            return decoded
        if isinstance(raw_key, str):
            return raw_key
        try:
            numeric = int(raw_key)
        except (TypeError, ValueError):
            return None
        if 1 <= numeric <= len(self._id_to_key):
            return self._id_to_key[numeric - 1] or None
        return None

    @staticmethod
    def _to_similarity(value: float) -> float:
        if _METRIC_REPORTS_DISTANCE:
            return float(max(-1.0, min(1.0, 1.0 - value)))
        return float(max(-1.0, min(1.0, value)))
