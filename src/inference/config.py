"""Runtime configuration: model endpoints, identifiers and state locations.

Every value can be overridden from the environment, so one process can point
at a different llama-server or model without touching the code. This module is
a leaf: it imports nothing from the rest of the project, which keeps it safe to
use from any layer (inference, gateway, reasoning, mcp, pipeline, core).
"""

from __future__ import annotations

import hashlib
import os
import platform
from collections.abc import Mapping
from pathlib import Path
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

#: GGUF file of the main model, for callers that need a path rather than the
#: served name. Derived from ``MAIN_MODEL`` so the identity lives in one place.
MAIN_MODEL_PATH: Final[str] = _env("SYNAP_MAIN_MODEL_PATH", f"models/{MAIN_MODEL}.gguf")

#: OpenAI-compatible alias the gateway advertises for the main model. It is a
#: public API name, kept stable even when the served model changes.
MAIN_MODEL_ALIAS: Final[str] = _env("SYNAP_MODEL_ALIAS", "synap-reasoning-engine")

#: Short request id the CLI sends in its OpenAI payload. The default strips the
#: quantization suffix from ``MAIN_MODEL`` so both remain one identity.
MAIN_MODEL_REQUEST_ID: Final[str] = _env(
    "SYNAP_MODEL_REQUEST_ID", MAIN_MODEL.removesuffix("-Q4_K_M").lower()
)

#: Budget of one interactive gateway turn (streaming plus tool calls). The CLI
#: stream and the gateway share it so neither side cuts a slow turn short.
DEFAULT_TURN_TIMEOUT_SEC: Final[float] = 300.0

#: Dialectic approach used by the inner dialogue when the caller names none.
#: An unknown value falls back to ``standard`` at resolution time.
DIALECTIC_APPROACH: Final[str] = _env("SYNAP_DIALECTIC_APPROACH", "standard")

#: Fallback identity for a request that does not name its user. Empty means
#: anonymous: no recognition, no user directives and no user-state writes.
DEFAULT_USER_NAME: Final[str] = _env("SYNAP_DEFAULT_USER_NAME", "")

#: Web-search backend used by ``mcp.tools.web_search``. ``auto`` tries the
#: key-backed providers in order (brave, tavily, langsearch) and falls back to
#: SearXNG; ``searxng``, ``brave``, ``tavily`` and ``langsearch`` force one
#: provider. A key-backed provider without its key is unavailable, so the
#: caller reports it and runs SearXNG instead.
SEARCH_PROVIDER: Final[str] = _env("SYNAP_SEARCH_PROVIDER", "auto")

#: Preference order of the key-backed web-search providers. ``auto`` walks it
#: and then falls back to the keyless SearXNG; the search tool and the status
#: report share it so the documented order has a single source.
SEARCH_PROVIDER_ORDER: Final[tuple[str, ...]] = ("brave", "tavily", "langsearch")

#: SearXNG JSON endpoint. It is keyless, so it is always the default fallback.
SEARXNG_URL: Final[str] = _env("SYNAP_SEARXNG_URL", "http://127.0.0.1:8088/search")

#: Brave Search API endpoint and subscription token. Empty key = unavailable.
BRAVE_SEARCH_URL: Final[str] = _env(
    "SYNAP_BRAVE_SEARCH_URL", "https://api.search.brave.com/res/v1/web/search"
)
BRAVE_SEARCH_API_KEY: Final[str] = _env("SYNAP_BRAVE_SEARCH_API_KEY", "")

#: Tavily Search API endpoint and key. Empty key = unavailable.
TAVILY_SEARCH_URL: Final[str] = _env(
    "SYNAP_TAVILY_SEARCH_URL", "https://api.tavily.com/search"
)
TAVILY_SEARCH_API_KEY: Final[str] = _env("SYNAP_TAVILY_SEARCH_API_KEY", "")

#: LangSearch web-search API endpoint and key. Empty key = unavailable.
LANGSEARCH_SEARCH_URL: Final[str] = _env(
    "SYNAP_LANGSEARCH_SEARCH_URL", "https://api.langsearch.com/v1/web-search"
)
LANGSEARCH_API_KEY: Final[str] = _env("SYNAP_LANGSEARCH_API_KEY", "")


def search_provider_status() -> dict[str, object]:
    """Return the configured search provider and key availability.

    The report is safe to publish: it says which providers have a key, never
    the key itself. ``active_provider`` is the provider the resolver picks
    first (the first key-backed one under ``auto``), while ``fallback_chain``
    is the ordered list the search tool walks until one returns usable
    results.
    """
    keys = {
        "brave": bool(BRAVE_SEARCH_API_KEY),
        "tavily": bool(TAVILY_SEARCH_API_KEY),
        "langsearch": bool(LANGSEARCH_API_KEY),
    }
    configured = SEARCH_PROVIDER or "auto"
    if configured == "auto":
        chain = [name for name in SEARCH_PROVIDER_ORDER if keys[name]]
        chain.append("searxng")
        active = chain[0]
    elif configured in keys:
        active = configured if keys[configured] else "searxng"
        chain = [configured] if keys[configured] else ["searxng"]
    else:
        active = "searxng"
        chain = ["searxng"]
    return {
        "configured_provider": configured,
        "active_provider": active,
        "api_key_configured": keys,
        "fallback_chain": chain,
    }

#: Hardware labels shown in prompts and status displays. They describe the
#: deployment's configuration, never a measurement: endpoints that report
#: them must not present them as probed telemetry.
HARDWARE_GPU_LABEL: Final[str] = _env("SYNAP_HARDWARE_GPU_LABEL", "GPU Master")
HARDWARE_CPU_LABEL: Final[str] = _env("SYNAP_HARDWARE_CPU_LABEL", "CPU Worker Pool")
HARDWARE_RAM_LABEL: Final[str] = _env("SYNAP_HARDWARE_RAM_LABEL", "System RAM")


#: Application version embedded in the environment fingerprint. The default is
#: the package version; a deployment can pin the exact build it runs.
APP_VERSION: Final[str] = _env("SYNAP_APP_VERSION", "0.1.0")

#: Git commit of the running build, when the deployment knows it. Empty means
#: unknown, which still yields a stable fingerprint.
GIT_COMMIT: Final[str] = _env("SYNAP_GIT_COMMIT", "")

#: Hardware/OS label of the runtime. Like the other HARDWARE_* labels it
#: describes the deployment, never a measurement.
HARDWARE_OS_LABEL: Final[str] = _env(
    "SYNAP_HARDWARE_OS_LABEL", f"{platform.system()}-{platform.machine()}".strip("-")
)

#: Tool family the runtime exposes (for example ``kuzu``), when known.
TOOL_FAMILY: Final[str] = _env("SYNAP_TOOL_FAMILY", "")

#: Ordered components of the environment fingerprint. The order is part of the
#: contract: it makes the serialisation canonical regardless of input order.
ENVIRONMENT_FINGERPRINT_KEYS: Final[tuple[str, ...]] = (
    "model",
    "version",
    "commit",
    "hardware",
    "os",
    "tool_family",
)


def current_environment() -> dict[str, str]:
    """Return the runtime environment components used by the fingerprint."""
    return {
        "model": MAIN_MODEL,
        "version": APP_VERSION,
        "commit": GIT_COMMIT,
        "hardware": HARDWARE_GPU_LABEL,
        "os": HARDWARE_OS_LABEL,
        "tool_family": TOOL_FAMILY,
    }


def environment_fingerprint(env: Mapping[str, str] | None = None) -> str:
    """Return a small deterministic fingerprint of a runtime environment.

    It is a pure function of the supplied mapping (or of
    :func:`current_environment` when none is given): the same components always
    produce the same digest, and the mapping order never matters. Missing keys
    count as empty, so a partially-known environment still yields a stable
    value. The wall clock is deliberately ignored: running it twice in the same
    environment is a no-op, which is what makes staleness comparable.
    """
    source = current_environment() if env is None else env
    canonical = "\n".join(
        f"{key}={str(source.get(key, '')).strip()}"
        for key in ENVIRONMENT_FINGERPRINT_KEYS
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def resolve_state_dir() -> Path:
    """Return the writable directory for CLI history and process state.

    ``SYNAP_STATE_DIR`` is authoritative when set, which keeps the
    repository-local ``./data`` convention available as an explicit choice.
    Otherwise state lives under the XDG state home (``~/.local/state/synap``),
    so an installed CLI never writes into its own checkout. The reasoning data
    (the KùzuDB graph and its WAL) stays in ``./data`` because the gateway and
    storage serve it from there.
    """
    explicit = os.environ.get("SYNAP_STATE_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    xdg_state = os.environ.get("XDG_STATE_HOME", "").strip()
    base = Path(xdg_state).expanduser() if xdg_state else Path.home() / ".local" / "state"
    return base / "synap"


#: Resolved once at import. Tests call :func:`resolve_state_dir` for variants.
STATE_DIR: Final[Path] = resolve_state_dir()
