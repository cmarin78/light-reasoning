"""Tests for the RetrievalStack extracted from ChatSession.

Run with ``python -m pytest tests/test_retrieval_stack.py``.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from retrieval.stack import RetrievalStack
from storage.ports import GraphStore

DIMENSIONS = 4


class FakeEmbedder:
    """Deterministic embedder: known texts map to known unit vectors."""

    def __init__(self, mapping: Mapping[str, np.ndarray]) -> None:
        self.mapping = mapping

    def embed(self, text: str) -> np.ndarray:
        return self.mapping.get(text, np.zeros(DIMENSIONS, dtype=np.float32))


class FakeGraph:
    """Only the graph surface the stack uses, with recorded calls."""

    def __init__(self, concepts: Sequence[tuple[str, str, str]]) -> None:
        self.concepts = list(concepts)
        self.queries: list[str] = []

    def fetch_query(
        self, query: str, params: Mapping[str, Any] | None = None
    ) -> list[tuple[Any, ...]]:
        self.queries.append(query)
        if "RETURN c.id, c.name, c.domain" in query and "WHERE c.id IN $ids" in query:
            wanted = set((params or {}).get("ids", []))
            return [row for row in self.concepts if row[0] in wanted]
        if "MATCH (c:Concept) RETURN c.id, c.name, c.domain" in query:
            return list(self.concepts)
        raise AssertionError(f"unexpected query: {query}")

    def count_rows(self, table: str) -> int:
        assert table == "Concept"
        return len(self.concepts)


def _stack(
    tmp_path: Path,
    concepts: Sequence[tuple[str, str, str]] = (),
    *,
    embedder: FakeEmbedder | None = None,
    tag: str = "local:fake",
    min_similarity: float = 0.5,
) -> RetrievalStack:
    return RetrievalStack(
        str(tmp_path / "graph"),
        graph=cast(GraphStore, FakeGraph(concepts)),
        embedder=embedder or FakeEmbedder({}),
        dimensions=DIMENSIONS,
        min_similarity=min_similarity,
        embedder_tag=tag,
        lexical_guard=False,
    )


def test_reindex_indexes_only_new_concepts(tmp_path: Path) -> None:
    stack = _stack(tmp_path, [("a", "alpha", "infra"), ("b", "beta", "infra")])
    assert stack.reindex_concepts() == 2
    assert len(stack) == 2
    assert stack.reindex_concepts() == 0


def test_sync_index_follows_the_graph_growth(tmp_path: Path) -> None:
    graph = FakeGraph([("a", "alpha", "infra")])
    stack = RetrievalStack(
        str(tmp_path / "graph"),
        graph=cast(GraphStore, graph),
        embedder=FakeEmbedder({}),
        dimensions=DIMENSIONS,
        min_similarity=0.5,
        embedder_tag="local:fake",
        lexical_guard=False,
    )
    stack.sync_index()
    assert len(stack) == 1
    graph.concepts.append(("b", "beta", "infra"))
    stack.sync_index()
    assert len(stack) == 2


def test_save_and_load_are_scoped_to_the_embedder_space(tmp_path: Path) -> None:
    concepts = [("a", "alpha", "infra")]
    stack = _stack(tmp_path, concepts)
    stack.reindex_concepts()
    stack.save()
    assert Path(stack.index_path).is_file()
    assert Path(stack.embedder_tag_path).read_text(encoding="utf-8").strip() == "local:fake"

    assert len(_stack(tmp_path, concepts)) == 1
    assert len(_stack(tmp_path, concepts, tag="onnx:other")) == 0


def test_retrieve_merges_subqueries_and_filters_by_similarity(tmp_path: Path) -> None:
    embedder = FakeEmbedder(
        {
            "query": np.array([1, 0, 0, 0], dtype=np.float32),
            "entity": np.array([0, 1, 0, 0], dtype=np.float32),
        }
    )
    stack = _stack(tmp_path, embedder=embedder, min_similarity=0.5)
    stack.vector_index.add("primary", np.array([1, 0, 0, 0], dtype=np.float32))
    stack.vector_index.add("secondary", np.array([0, 1, 0, 0], dtype=np.float32))
    stack.vector_index.add("unrelated", np.array([0, 0, 1, 0], dtype=np.float32))

    hits = stack.retrieve("query", top_k=1, subqueries=["entity"])
    assert [key for key, _ in hits] == ["primary", "secondary"]


def test_rerank_turns_keeps_short_history_and_caps_long_history(tmp_path: Path) -> None:
    stack = _stack(tmp_path)
    short = [{"content": f"turn {i}", "timestamp": i} for i in range(10)]
    assert stack.rerank_turns("query", short) == short

    long = [{"content": f"turn {i} about topic", "timestamp": i} for i in range(100)]
    selected = stack.rerank_turns("topic", long)
    assert len(selected) == 50
    assert {turn["timestamp"] for turn in selected} >= set(range(70, 100))
    assert [turn["timestamp"] for turn in selected] == sorted(
        turn["timestamp"] for turn in selected
    )
