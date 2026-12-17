"""Shared CLI runtime helpers: gateway fallback and graph access."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Final, Mapping

from storage.kuzu_graph import KuzuGraphEngine

DEFAULT_DB_PATH: Final[str] = "./data/kuzu_reasoning_graph"
DEFAULT_GATEWAY_URL: Final[str] = "http://127.0.0.1:8000"
DEFAULT_WAL_PATH: Final[str] = "./data/episodic_wal.duckdb"

def _open_graph(db_path: str) -> KuzuGraphEngine:
    return KuzuGraphEngine(db_path)

def _use_gateway(db_path: str, url: str = DEFAULT_GATEWAY_URL) -> bool:
    """Return whether the gateway may answer for ``db_path``.

    The gateway only serves the default database, so a command aimed at
    another path must open it directly.
    """
    if os.path.abspath(db_path) != os.path.abspath(DEFAULT_DB_PATH):
        return False
    return _gateway_online(url)

def _gateway_online(url: str = DEFAULT_GATEWAY_URL, timeout: float = 0.4) -> bool:
    """Return whether the Synap gateway answers its health endpoint."""
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=timeout) as response:
            return int(response.status) == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False

def _gateway_json(
    path: str,
    url: str = DEFAULT_GATEWAY_URL,
    timeout: float = 2.0,
    method: str = "GET",
    data: Mapping[str, Any] | None = None,
) -> Any:
    """Call the gateway and return its JSON document, or ``None`` when unreachable."""
    body_bytes = json.dumps(data).encode("utf-8") if data is not None else None
    request = urllib.request.Request(
        f"{url.rstrip('/')}{path}",
        data=body_bytes,
        headers={"Content-Type": "application/json"} if body_bytes else {},
        method=method.upper(),
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if int(response.status) != 200:
                return None
            raw = response.read().decode("utf-8")
    except (urllib.error.URLError, OSError, ValueError):
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


