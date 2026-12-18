"""Shared CLI runtime helpers: gateway fallback and graph access."""

from __future__ import annotations

import json
import os
from pathlib import Path
import urllib.error
import urllib.request
from typing import Any, Final, Mapping

from inference.config import STATE_DIR
from storage.kuzu_graph import KuzuGraphEngine

def _server_state_path() -> Path:
    return Path(SERVER_STATE_PATH)

def _read_server_state() -> dict[str, Any]:
    path = _server_state_path()
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}

def _write_server_state(state: dict[str, Any]) -> None:
    path = _server_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")

def _clear_server_state() -> None:
    path = _server_state_path()
    if path.exists():
        try:
            path.unlink()
        except OSError:
            pass

def _gateway_state_path() -> Path:
    return Path(GATEWAY_STATE_PATH)

def _read_gateway_state() -> dict[str, Any]:
    path = _gateway_state_path()
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}

def _write_gateway_state(state: dict[str, Any]) -> None:
    path = _gateway_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")

def _clear_gateway_state() -> None:
    path = _gateway_state_path()
    if path.exists():
        try:
            path.unlink()
        except OSError:
            pass

def _worker_state_path() -> Path:
    return Path(WORKER_STATE_PATH)

def _read_worker_state() -> dict[str, Any]:
    path = _worker_state_path()
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}

def _write_worker_state(state: dict[str, Any]) -> None:
    path = _worker_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")

def _clear_worker_state() -> None:
    path = _worker_state_path()
    if path.exists():
        try:
            path.unlink()
        except OSError:
            pass

def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True

DEFAULT_DB_PATH: Final[str] = "./data/kuzu_reasoning_graph"
DEFAULT_GATEWAY_URL: Final[str] = "http://127.0.0.1:8000"
DEFAULT_SERVER_URL: Final[str] = "http://127.0.0.1:8081"
DEFAULT_CPU_SERVER_URL: Final[str] = "http://127.0.0.1:8082"
DEFAULT_SEARXNG_URL: Final[str] = "http://127.0.0.1:8088"
#: Process state (pids/ports) is CLI bookkeeping, not reasoning data, so it
#: lives in the configurable state directory instead of the checkout.
SERVER_STATE_PATH: Final[str] = str(STATE_DIR / "synap_server.json")
WORKER_STATE_PATH: Final[str] = str(STATE_DIR / "synap_worker.json")
GATEWAY_STATE_PATH: Final[str] = str(STATE_DIR / "synap_gateway.json")
#: The graph and its WAL stay in ``./data``: the gateway, the session manager
#: and the storage defaults all open this exact path, so moving them would
#: split the CLI from the running service.
DEFAULT_WAL_PATH: Final[str] = "./data/episodic_wal.duckdb"
DEFAULT_MODEL: Final[str] = (
    "models/Qwen2.5-14B-Instruct-Q4_K_M.gguf"
    if os.path.exists("models/Qwen2.5-14B-Instruct-Q4_K_M.gguf")
    else "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
)
DEFAULT_WORKER_MODEL: Final[str] = "models/qwen2.5-3b-instruct-q8_0.gguf"
DEFAULT_DRAFT_MODEL: Final[str] = "models/Qwen2.5-0.5B-Instruct-Q8_0.gguf"
DEFAULT_CTX_SIZE: Final[int] = 32768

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




def _probe_llama_server(url: str, timeout: float = 0.5) -> dict[str, Any] | None:
    """Probe a llama-server endpoint (/props and /health) and return its metadata."""
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/props")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if int(resp.status) == 200:
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
    except Exception:
        pass
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/health")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if int(resp.status) == 200:
                return {"status": "ok"}
    except Exception:
        pass
    return None


def _check_gateway_alive(gateway_url: str) -> bool:
    """Return True if the Synap Gateway is responding to health checks."""
    try:
        req = urllib.request.Request(f"{gateway_url.rstrip('/')}/health")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            return bool(resp.status == 200)
    except Exception:
        return False
