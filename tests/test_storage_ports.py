"""The GraphStore port and its Kùzu adapter must not drift apart.

Run with ``python -m pytest tests/test_storage_ports.py``.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from storage.kuzu_graph import KuzuGraphEngine  # noqa: E402
from storage.ports import GraphStore  # noqa: E402


def test_kuzu_engine_provides_every_graph_store_member() -> None:
    members = {
        name
        for name, value in vars(GraphStore).items()
        if not name.startswith("_") and callable(value)
    }
    assert "fetch_query" in members
    assert "traverse_spreading_activation" in members

    missing = sorted(name for name in members if not hasattr(KuzuGraphEngine, name))
    assert missing == [], f"KuzuGraphEngine no longer satisfies GraphStore: {missing}"
