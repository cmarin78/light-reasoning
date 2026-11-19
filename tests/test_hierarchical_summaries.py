"""Tests for hierarchical Level-1/Level-2 epoch summaries and global overview recall."""

from __future__ import annotations

from pathlib import Path

from core.session import ChatSession, LocalHashEmbedder


def test_hierarchical_epoch_summaries_and_global_query_hydration(tmp_path: Path) -> None:
    """Evicted turns must roll up into Level-1 and Level-2 epoch summaries in DuckDB
    and automatically hydrate into Zone 2 on global/chronological overview queries.
    """
    db_path = str(tmp_path / "kuzu_epochs")
    wal_path = str(tmp_path / "wal_epochs.duckdb")

    with ChatSession(
        universe_id="u-arc",
        db_path=db_path,
        wal_path=wal_path,
        offline_simulation=True,
        embedder=LocalHashEmbedder(),
    ) as session:
        # Shrink Zone 3 + epoch interval to trigger multiple Level-1 epochs and a Level-2 chapter
        session.eviction.token_limit = 160
        session.pipeline.epoch_interval_turns = 4

        phases = [
            "Fase 1 Arquitectura: empezamos prototipando con SQLite local para pruebas iniciales.",
            "Fase 2 Migración: reemplazamos SQLite por DuckDB WAL para lograr escrituras concurrentes.",
            "Fase 3 Grafo Cognitivo: integramos KuzuDB in-process y embeddings ONNX BGE-small-en-v1.5.",
        ]
        for idx, phase_desc in enumerate(phases):
            for step in range(5):
                session._record_turn("USER", f"{phase_desc} (iteración {idx}.{step})", "u-arc")
                session._record_turn("ASSISTANT", f"Confirmado avance {idx}.{step}.", "u-arc")

        # Drain pipeline so all evicted turns roll up into epoch_summaries
        session.pipeline.shutdown(wait=True)

        l1_epochs = session.wal.fetch_epoch_summaries("u-arc", level=1, limit=20)
        l2_chapters = session.wal.fetch_epoch_summaries("u-arc", level=2, limit=10)
        assert len(l1_epochs) >= 4, f"expected >= 4 Level-1 epochs, got {len(l1_epochs)}"
        assert len(l2_chapters) >= 1, f"expected >= 1 Level-2 macro chapter, got {len(l2_chapters)}"

        # Global overview query -> must hydrate EPOCH_SUMMARY nodes into Zone 2
        prep = session.prepare_turn(
            "Resumí cronológicamente cómo evolucionó toda la arquitectura desde el principio."
        )
        epoch_nodes = [n for n in prep.activated if n.get("state") == "EPOCH_SUMMARY"]
        assert len(epoch_nodes) >= 1
        assert "SQLite" in prep.prompt
        assert "DuckDB" in prep.prompt

        # Narrow non-global query -> must NOT inject EPOCH_SUMMARY noise
        narrow = session.prepare_turn("¿Qué hora es en Tokio?")
        narrow_epochs = [n for n in narrow.activated if n.get("state") == "EPOCH_SUMMARY"]
        assert narrow_epochs == []
