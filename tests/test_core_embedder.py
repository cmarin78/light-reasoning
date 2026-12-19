"""Tests for core.session neural ONNX embeddings and vector index persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.session import (
    EMBEDDING_DIMENSIONS,
    ChatSession,
    LocalHashEmbedder,
    OnnxEmbedder,
    build_embedder,
)


def _onnx_embedder() -> OnnxEmbedder:
    """Return the cached ONNX embedder, skipping when its optional stack is absent."""
    pytest.importorskip("onnxruntime", reason="OnnxEmbedder requires onnxruntime")
    pytest.importorskip("tokenizers", reason="OnnxEmbedder requires tokenizers")
    try:
        embedder = build_embedder("onnx", local_files_only=True)
        embedder.embed("availability probe")
    except (OSError, RuntimeError, ValueError) as error:
        pytest.skip(f"ONNX embedding model is not available locally: {error}")
    assert isinstance(embedder, OnnxEmbedder)
    return embedder


def test_build_embedder_auto_resolves_onnx() -> None:
    """When ONNX weights are cached locally, build_embedder('auto') picks OnnxEmbedder."""
    _onnx_embedder()
    embedder = build_embedder("auto")
    assert isinstance(embedder, OnnxEmbedder)


def test_onnx_embedder_semantic_similarity() -> None:
    """Neural BGE embeddings must rank semantic synonyms well above unrelated text."""
    embedder = _onnx_embedder()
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
    onnx_embedder = _onnx_embedder()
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
        added = s1.retrieval.reindex_concepts()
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
        assert "c-db" in s2.retrieval.vector_index
        assert s2.retrieval.reindex_concepts() == 0

    # 3. Reopen with OnnxEmbedder -> detects vector-space mismatch, reindexes cleanly
    with ChatSession(
        universe_id="u1",
        db_path=db_path,
        wal_path=wal_path,
        offline_simulation=True,
        embedder=onnx_embedder,
    ) as s3:
        assert "c-db" in s3.retrieval.vector_index
        assert tag_path.read_text(encoding="utf-8").strip() == "onnx:BAAI/bge-small-en-v1.5"


def test_onnx_cross_encoder_reranker_active() -> None:
    """CognitiveReranker must auto-discover cached ONNX cross-encoder and rank accurately."""
    from retrieval.reranker import CognitiveReranker

    pytest.importorskip("onnxruntime", reason="the ONNX cross-encoder requires onnxruntime")
    pytest.importorskip("tokenizers", reason="the ONNX cross-encoder requires tokenizers")
    reranker = CognitiveReranker()
    if not reranker.is_cross_encoder:
        pytest.skip(
            "ONNX cross-encoder model is not available locally; "
            f"using the {reranker.backend} reranker"
        )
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


def test_no_false_positive_dead_ends_on_unrelated_spanish_query(tmp_path: Path) -> None:
    """Unrelated Spanish prompt must NOT trigger dead-end warnings for pickle/global_database_lock."""
    db_path = str(tmp_path / "kuzu_fp")
    wal_path = str(tmp_path / "wal_fp.duckdb")

    with ChatSession(
        universe_id="u-main",
        db_path=db_path,
        wal_path=wal_path,
        offline_simulation=True,
        embedder=_onnx_embedder(),
    ) as session:
        session.multiverse.start_session("u-alpha", "Alpha")
        session.graph.upsert_concept("global_database_lock", "global_database_lock", "database", "ACTIVE")
        session.graph.upsert_concept("pickle", "pickle", "security", "ACTIVE")
        session.multiverse.record_failure(
            origin_universe_id="u-alpha",
            concept_id="global_database_lock",
            failed_decision_summary="Use global database lock",
            rationale="Causes catastrophic thread contention.",
            penalty_weight=2.0,
        )
        session.multiverse.record_failure(
            origin_universe_id="u-alpha",
            concept_id="pickle",
            failed_decision_summary="Use pickle for serialization",
            rationale="RCE vulnerability via arbitrary deserialization.",
            penalty_weight=2.0,
        )
        session.retrieval.reindex_concepts()

        # 1. Completely unrelated Spanish prompt -> ZERO false-positive warnings
        unrelated = session.prepare_turn(
            "haceme un juego de tetris que pueda ejecutar desde la terminal"
        )
        assert unrelated.warnings == [], f"false-positive dead-ends: {unrelated.warnings}"

        # 2. Genuinely related Spanish prompt -> MUST trigger pickle dead-end warning
        related = session.prepare_turn(
            "quiero usar pickle para serializar objetos en python"
        )
        warned_ids = {w["concept_id"] for w in related.warnings}
        assert "pickle" in warned_ids, f"expected 'pickle' warning, got {related.warnings}"
