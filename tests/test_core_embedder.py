"""Tests for core.session neural ONNX embeddings and vector index persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.session import (
    EMBEDDING_DIMENSIONS,
    ChatSession,
    LocalHashEmbedder,
    OnnxEmbedder,
    build_embedder,
)


def test_build_embedder_auto_resolves_onnx() -> None:
    """When ONNX weights are cached locally, build_embedder('auto') picks OnnxEmbedder."""
    embedder = build_embedder("auto")
    assert isinstance(embedder, OnnxEmbedder)


def test_onnx_embedder_semantic_similarity() -> None:
    """Neural BGE embeddings must rank semantic synonyms well above unrelated text."""
    embedder = build_embedder("onnx", local_files_only=True)
    v_query = embedder.embed("database connection pool timeout")
    v_related = embedder.embed("SQL pool exhausted error")
    v_unrelated = embedder.embed("banana smoothie recipe")

    assert v_query.shape == (EMBEDDING_DIMENSIONS,)
    assert v_query.dtype == np.float32
    sim_related = float(np.dot(v_query, v_related))
    sim_unrelated = float(np.dot(v_query, v_unrelated))
    assert sim_related > 0.70, f"expected high semantic similarity, got {sim_related}"
    assert sim_related - sim_unrelated > 0.25, (
        f"expected clear separation ({sim_related:.3f} vs {sim_unrelated:.3f})"
    )


def test_vector_index_persistence_and_embedder_space_guard(tmp_path: Path) -> None:
    """Persisted .usearch index reloads cleanly and rebuilds when embedder changes."""
    db_path = str(tmp_path / "kuzu_db")
    wal_path = str(tmp_path / "wal.duckdb")

    # 1. Populate with LocalHashEmbedder and close (persists .usearch + .embedder tag)
    with ChatSession(
        universe_id="u1",
        db_path=db_path,
        wal_path=wal_path,
        offline_simulation=True,
        embedder=LocalHashEmbedder(),
    ) as s1:
        s1.graph.upsert_concept("c-db", "postgres pool", "infra", "ACTIVE")
        added = s1.reindex_concepts()
        assert added == 1

    usearch_path = Path(f"{db_path}.usearch")
    tag_path = Path(f"{db_path}.usearch.embedder")
    assert usearch_path.is_file()
    assert tag_path.read_text(encoding="utf-8").strip() == "local:LocalHashEmbedder"

    # 2. Reopen with same embedder -> loads from disk with 0 new concepts indexed
    with ChatSession(
        universe_id="u1",
        db_path=db_path,
        wal_path=wal_path,
        offline_simulation=True,
        embedder=LocalHashEmbedder(),
    ) as s2:
        assert "c-db" in s2.vector_index
        assert s2.reindex_concepts() == 0

    # 3. Reopen with OnnxEmbedder -> detects vector-space mismatch, reindexes cleanly
    with ChatSession(
        universe_id="u1",
        db_path=db_path,
        wal_path=wal_path,
        offline_simulation=True,
        embedder=build_embedder("onnx", local_files_only=True),
    ) as s3:
        assert "c-db" in s3.vector_index
        assert tag_path.read_text(encoding="utf-8").strip() == "onnx:BAAI/bge-small-en-v1.5"


def test_onnx_cross_encoder_reranker_active() -> None:
    """CognitiveReranker must auto-discover cached ONNX cross-encoder and rank accurately."""
    from retrieval.reranker import CognitiveReranker

    reranker = CognitiveReranker()
    assert reranker.is_cross_encoder, f"expected onnx backend, got {reranker.backend}"
    docs = [
        "How to bake chocolate chip cookies in a convection oven.",
        "Fixing PostgreSQL connection pool exhaustion and timeout errors under high load.",
        "Weather forecast for Buenos Aires tomorrow afternoon.",
    ]
    ranked = reranker.rerank_indices("SQL connection pool timeout error", docs, top_k=3)
    assert ranked[0] == 1, f"expected doc 1 ranked first, got order {ranked}"


def test_pipeline_runs_automatic_symbolic_audit(tmp_path: Path) -> None:
    """AsyncExtractionPipeline must automatically execute symbolic audit after ingestion."""
    from pipeline.async_worker import AsyncExtractionPipeline
    from storage.episodic_log import EpisodicWAL
    from storage.kuzu_graph import KuzuGraphEngine

    graph = KuzuGraphEngine(str(tmp_path / "kuzu_audit"), buffer_pool_gb=1, num_threads=2)
    wal = EpisodicWAL(str(tmp_path / "wal.duckdb"))
    pipeline = AsyncExtractionPipeline(graph, wal, max_workers=1, audit_interval_batches=1)
    try:
        graph.upsert_universe("u-audit", "Audit Univ", "main", {})
        pipeline.start()
        pipeline.enqueue_evicted_turns(
            "u-audit",
            [{"id": "t1", "role": "USER", "content": "We decided to adopt Postgres WAL for durability."}],
        )
        pipeline.shutdown(wait=True)
        stats = pipeline.stats()
        assert stats["batches_processed"] == 1
        assert stats["audits_executed"] >= 1
    finally:
        pipeline.shutdown(wait=True)
        wal.close()
        graph.close()
