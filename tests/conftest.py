"""Pytest fixtures for the Synap test suite."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Generator

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from storage.kuzu_graph import KuzuGraphEngine
from storage.episodic_log import EpisodicWAL
from storage.vector_index import VectorIndex
from multiverse.engine import MultiverseEngine

@pytest.fixture
def workdir(tmp_path: Path) -> str:
    """Provide a string path to a temporary directory."""
    return str(tmp_path)

@pytest.fixture
def graph(tmp_path: Path) -> Generator[KuzuGraphEngine, None, None]:
    """Provide an isolated, embedded KùzuDB graph engine instance."""
    db_path = str(tmp_path / "kuzu_test")
    engine = KuzuGraphEngine(db_path=db_path, buffer_pool_gb=1, num_threads=4)
    yield engine
    engine.close()

@pytest.fixture
def wal(tmp_path: Path) -> Generator[EpisodicWAL, None, None]:
    """Provide an isolated, embedded DuckDB Episodic WAL instance."""
    db_path = str(tmp_path / "episodic_test.duckdb")
    wal_instance = EpisodicWAL(db_path=db_path)
    yield wal_instance
    wal_instance.close()

@pytest.fixture
def vector_index() -> VectorIndex:
    """Provide an in-memory vector index instance for tests."""
    return VectorIndex(dimensions=16, capacity=1_000)

@pytest.fixture
def engine(graph: KuzuGraphEngine, vector_index: VectorIndex) -> MultiverseEngine:
    """Provide a MultiverseEngine instance bound to the test graph and vector index."""
    return MultiverseEngine(graph, vector_index)
