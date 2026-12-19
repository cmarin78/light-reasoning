"""Ephemeral CPU sub-agent delegation tool for Synap.

The Master (the GPU model) delegates a bounded task to a micro-agent served by
the CPU worker pool (``http://127.0.0.1:8082``): four concurrent slots, zero
VRAM. The GPU stays dedicated to the main reasoning loop while the delegated
work (auditing, summarising, fact checking, formatting) runs on the CPU.
"""

from __future__ import annotations

from inference.config import CPU_WORKER_URL, WORKER_MODEL
import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Any, Final

logger = logging.getLogger("synap.mcp.spawn_subagent")

__all__ = [
    "SPAWN_SUBAGENT_SCHEMA",
    "spawn_subagent",
    "resolve_role_prompt",
    "ROLES",
    "ROLE_PROMPTS",
    "DEFAULT_ROLE",
]

#: Base URL of the CPU worker pool.
DEFAULT_CPU_SERVER_URL: Final[str] = CPU_WORKER_URL

#: Default specialisation of a delegated task.
DEFAULT_ROLE: Final[str] = "general_worker"

#: Default generation budget of the micro-agent.
DEFAULT_MAX_TOKENS: Final[int] = 1500

#: Default sampling temperature of the micro-agent.
DEFAULT_TEMPERATURE: Final[float] = 0.2

#: Default wall-clock budget of one delegation.
DEFAULT_TIMEOUT_SEC: Final[float] = 120.0

#: Maximum characters of context forwarded with the task.
MAX_CONTEXT_CHARS: Final[int] = 24_000

#: Specialised system prompts of the micro-agents.
ROLE_PROMPTS: Final[dict[str, str]] = {
    "code_auditor": (
        "Eres un auditor de codigo senior. Analiza el fragmento buscando bugs, "
        "condiciones de carrera, errores off-by-one, fugas de recursos, riesgos de "
        "seguridad y problemas de tipado. Para cada hallazgo indica la causa raiz "
        "exacta, la severidad y una correccion minima verificable. No inventes "
        "problemas: si el codigo es correcto, dilo."
    ),
    "summarizer": (
        "Eres un sintetizador de alta densidad. Resume el material conservando "
        "cada dato tecnico, cifra, nombre propio y relacion causal. Prioriza la "
        "informacion accionable y elimina la redundancia sin perder precision. "
        "Responde en el idioma del material."
    ),
    "fact_checker": (
        "Eres un verificador de premisas tecnicas. Contrasta cada afirmacion "
        "contra la evidencia del contexto: distingue lo verificado de lo "
        "inferido, senala las contradicciones internas y refuta de forma "
        "explicita cualquier premisa que el material contradiga."
    ),
    "formatter": (
        "Eres un formateador de datos. Transforma el material en JSON "
        "estructurado o en tablas Markdown limpias, sin alterar el contenido y "
        "sin anadir informacion que no esteja en la fuente. Devuelve solo el "
        "payload formateado, sin commentary."
    ),
    "general_worker": (
        "Eres un ejecutor tecnico general. Resuelve la tarea delegada de forma "
        "autonoma, con pasos verificables y un resultado concreto. Si la tarea "
        "no puede completarse, explica exactamente que falta."
    ),
}

#: The roles accepted by the tool.
ROLES: Final[tuple[str, ...]] = tuple(ROLE_PROMPTS)


def resolve_role_prompt(role: str) -> str:
    """Return the system prompt of a role.

    Raises:
        ValueError: when the role is not one of the supported ones.
    """
    key = (role or DEFAULT_ROLE).strip().lower()
    if key not in ROLE_PROMPTS:
        raise ValueError(
            f"unknown role {role!r}; valid roles are: {', '.join(ROLES)}"
        )
    return ROLE_PROMPTS[key]


def _cpu_server_url(base_url: str | None = None) -> str:
    """Return the base URL of the CPU worker pool."""
    if base_url and base_url.strip():
        return base_url.strip().rstrip("/")
    for variable in ("SYNAP_CPU_SERVER_URL", "SYNAP_WORKER_URL"):
        value = os.getenv(variable, "").strip()
        if value:
            return value.rstrip("/")
    return DEFAULT_CPU_SERVER_URL


def _worker_model(base_url: str, timeout: float) -> str:
    """Return the model served by the CPU worker pool (empty when unknown)."""
    try:
        request = urllib.request.Request(f"{base_url}/v1/models", method="GET")
        with urllib.request.urlopen(request, timeout=min(timeout, 10.0)) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - the model name is a nicety
        logger.debug("could not read the worker model list: %s", exc)
        return ""
    models = payload.get("data") or payload.get("models") or []
    if models and isinstance(models[0], dict):
        return str(models[0].get("id") or models[0].get("name") or "")
    return ""


def spawn_subagent(
    task: str,
    role: str = DEFAULT_ROLE,
    context: str = "",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Delegate a bounded task to an ephemeral sub-agent on the CPU worker pool.

    The delegation never touches the GPU: the worker pool runs with the CUDA
    devices hidden and four concurrent slots.
    """
    clean_task = (task or "").strip()
    if not clean_task:
        return {
            "status": "error",
            "error": "task must be a non-empty string describing the delegated work",
            "role": (role or DEFAULT_ROLE).strip().lower(),
        }

    try:
        system_prompt = resolve_role_prompt(role)
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}

    clean_role = (role or DEFAULT_ROLE).strip().lower()
    clean_context = (context or "").strip()[:MAX_CONTEXT_CHARS]
    user_prompt = clean_task
    if clean_context:
        user_prompt = f"{clean_task}\n\n--- CONTEXTO ---\n{clean_context}"

    server = _cpu_server_url(base_url)
    worker_model = _worker_model(server, timeout)
    payload = {
        "model": worker_model or WORKER_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max(1, int(max_tokens)),
        "temperature": float(temperature),
        "stream": False,
    }
    request = urllib.request.Request(
        f"{server}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = ""
        try:
            detail = error.read().decode("utf-8", "replace")[:500]
        except Exception:  # noqa: BLE001 - the body is optional
            detail = ""
        return {
            "status": "error",
            "role": clean_role,
            "error": f"the CPU worker answered with HTTP {error.code}",
            "details": detail,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "worker_model": worker_model,
        }
    except TimeoutError:
        return {
            "status": "error",
            "role": clean_role,
            "error": f"the CPU worker did not answer within {timeout:.0f}s",
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "worker_model": worker_model,
        }
    except urllib.error.URLError as exc:
        return {
            "status": "error",
            "role": clean_role,
            "error": f"the CPU worker pool is unreachable at {server}: {exc.reason}",
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "worker_model": worker_model,
        }
    except Exception as exc:  # noqa: BLE001 - a failed delegation must not crash the loop
        return {
            "status": "error",
            "role": clean_role,
            "error": f"the delegation failed: {type(exc).__name__}: {exc}",
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "worker_model": worker_model,
        }

    choices = body.get("choices") or []
    message = (choices[0].get("message", {}) if choices else {}) or {}
    result = str(message.get("content", "") or "")
    if not result.strip():
        # An empty reply is not a delegation result: report the failure but keep
        # the latency and model evidence gathered from the worker.
        return {
            "status": "error",
            "role": clean_role,
            "result": result,
            "error": "the CPU worker returned an empty result",
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "worker_model": worker_model or str(payload["model"]),
        }
    return {
        "status": "success",
        "role": clean_role,
        "result": result,
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "worker_model": worker_model or str(payload["model"]),
    }


SPAWN_SUBAGENT_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "spawn_subagent",
        "description": (
            "Delegate a bounded task to an ephemeral sub-agent running on the CPU "
            "worker pool (four concurrent slots, zero VRAM, the GPU stays free "
            "for the main reasoning loop). Use it for code auditing, high density "
            "summarisation, fact checking and structured formatting."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Exact description of the delegated task.",
                },
                "role": {
                    "type": "string",
                    "enum": list(ROLES),
                    "description": (
                        "Specialisation of the micro-agent: 'code_auditor' "
                        "(code audit, bugs, typing and security), 'summarizer' "
                        "(high density extraction and synthesis), 'fact_checker' "
                        "(validation of technical premises and logical "
                        "consistency), 'formatter' (structured JSON or Markdown "
                        "tables) or 'general_worker' (general technical work)."
                    ),
                    "default": DEFAULT_ROLE,
                },
                "context": {
                    "type": "string",
                    "description": (
                        "Code fragments, text or logs the micro-agent has to "
                        "operate on."
                    ),
                },
                "max_tokens": {
                    "type": "integer",
                    "description": (
                        "Generation budget of the micro-agent (default: 1500)."
                    ),
                    "default": DEFAULT_MAX_TOKENS,
                },
                "temperature": {
                    "type": "number",
                    "description": "Sampling temperature (default: 0.2).",
                    "default": DEFAULT_TEMPERATURE,
                },
            },
            "required": ["task"],
        },
    },
}
