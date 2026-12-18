"""Runtime configuration: model endpoints and identifiers.

Every value can be overridden from the environment, so one process can point
at a different llama-server or model without touching the code. This module is
a leaf: it imports nothing from the rest of the project, which keeps it safe to
use from any layer (inference, gateway, reasoning, mcp, pipeline, core).
"""

from __future__ import annotations

import os
from typing import Final


def _env(name: str, default: str) -> str:
    """Return the environment value for ``name``, or ``default`` when unset/blank."""
    value = os.environ.get(name, "").strip()
    return value or default


#: Base URLs of the local model servers.
GPU_MASTER_URL: Final[str] = _env("SYNAP_GPU_MASTER_URL", "http://127.0.0.1:8081")
CPU_WORKER_URL: Final[str] = _env("SYNAP_CPU_WORKER_URL", "http://127.0.0.1:8082")
DEEP_REASONING_URL: Final[str] = _env("SYNAP_DEEP_REASONING_URL", "http://127.0.0.1:8084")
GATEWAY_URL: Final[str] = _env("SYNAP_GATEWAY_URL", "http://127.0.0.1:8000")

#: Model identifiers sent to the llama-server endpoints.
MAIN_MODEL: Final[str] = _env("SYNAP_MAIN_MODEL", "Qwen2.5-14B-Instruct-Q4_K_M")
WORKER_MODEL: Final[str] = _env("SYNAP_WORKER_MODEL", "qwen2.5-3b-instruct-q8_0")
