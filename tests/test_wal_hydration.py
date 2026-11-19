"""Tests for automatic DuckDB WAL verbatim hydration of evicted turns."""

from __future__ import annotations

from pathlib import Path

from core.session import ChatSession, LocalHashEmbedder


def test_wal_verbatim_hydration_recovers_unextracted_evicted_fact(tmp_path: Path) -> None:
    """An evicted turn containing an exact code constant must be hydrated from DuckDB WAL
    into Zone 2 even when NO KùzuDB concept was explicitly created for it.
    """
    db_path = str(tmp_path / "kuzu_wal_hyd")
    wal_path = str(tmp_path / "wal_hyd.duckdb")

    with ChatSession(
        universe_id="u-hyd",
        db_path=db_path,
        wal_path=wal_path,
        offline_simulation=True,
        embedder=LocalHashEmbedder(),
    ) as session:
        # Shrink Zone 3 token limit to force rapid eviction into DuckDB WAL
        session.eviction.token_limit = 250

        # Turn 1: verbatim code constant (never manually added to KùzuDB!)
        secret_line = (
            "In module thermal_solver.py we set SECRET_CALIBRATION_COEFF = 0.0048192 "
            "to stabilize the Runge-Kutta step."
        )
        session._record_turn("USER", secret_line, "u-hyd")
        session._record_turn("ASSISTANT", "Noted SECRET_CALIBRATION_COEFF.", "u-hyd")

        # Push enough filler turns to 100% evict Turn 1 out of Zone 3
        for i in range(15):
            filler = f"Filler turn {i}: discussing unrelated networking packet framing " * 4
            session._record_turn("USER", filler, "u-hyd")
            session._record_turn("ASSISTANT", f"Ack filler {i}.", "u-hyd")

        # Wait for background pipeline to flush evicted turns to DuckDB WAL
        session.pipeline.shutdown(wait=True)

        # Confirm Turn 1 is NOT in the active Zone 3 buffer anymore
        active_blob = "\n".join(str(t["content"]) for t in session.eviction.get_active_buffer())
        assert "0.0048192" not in active_blob

        # Query for the exact constant -> must hydrate verbatim snippet from DuckDB WAL into Zone 2!
        prepared = session.prepare_turn(
            "What exact value did we assign to SECRET_CALIBRATION_COEFF in thermal_solver.py?"
        )
        assert "0.0048192" in prepared.prompt, (
            f"Expected evicted WAL constant 0.0048192 to be hydrated into Zone 2:\n{prepared.prompt}"
        )
        wal_nodes = [n for n in prepared.activated if n.get("state") == "VERBATIM_WAL"]
        assert len(wal_nodes) >= 1

        # Unrelated query must NOT hydrate unrelated WAL noise
        unrelated = session.prepare_turn("Tell me a short joke about penguins in Antarctica.")
        assert "0.0048192" not in unrelated.prompt
