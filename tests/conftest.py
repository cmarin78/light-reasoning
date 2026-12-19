"""Pytest fixtures for the Synap test suite."""

from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Generator

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from storage.kuzu_graph import KuzuGraphEngine
from storage.episodic_log import EpisodicWAL
from storage.vector_index import VectorIndex
from multiverse.engine import MultiverseEngine


LLAMA_SERVER_URL = "http://127.0.0.1:8081"


def _gateway_is_reachable(url: str = "http://127.0.0.1:8000/health") -> bool:
    # Generous timeout: a loaded machine must not turn a live gateway into a
    # skipped run.  This probe decides whether @pytest.mark.live tests run, and
    # a 0.3 s budget was observed to flip the whole default run between
    # "646 passed" and "631 passed, 15 skipped" with the gateway up.
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            return int(resp.status) == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _llama_server_is_reachable(url: str = LLAMA_SERVER_URL) -> bool:
    """Return True when the local llama-server answers its health endpoint."""
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2.0) as resp:
            return int(resp.status) == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip @pytest.mark.live tests automatically when the local gateway is offline."""
    live_items = [item for item in items if "live" in item.keywords]
    if not live_items:
        return
    if not _gateway_is_reachable():
        skip_live = pytest.mark.skip(reason="Synap Gateway is not reachable on http://127.0.0.1:8000")
        for item in live_items:
            item.add_marker(skip_live)

@pytest.fixture
def workdir(tmp_path: Path) -> str:
    """Provide a string path to a temporary directory."""
    return str(tmp_path)


@pytest.fixture
def llama_server_url() -> str:
    """Return the live llama-server URL, or skip when it is not answering."""
    if not _llama_server_is_reachable():
        pytest.skip(f"llama-server is not reachable on {LLAMA_SERVER_URL}")
    return LLAMA_SERVER_URL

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
