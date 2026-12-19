"""MCP Tool Registry for Synap with Reasoning Graph Cognitive Integration."""

from __future__ import annotations

import logging
import re
import time
import unicodedata
import uuid
from typing import Any, Callable, Final

from .tools.deep_reasoning import DEEP_REASONING_SCHEMA, deep_reasoning
from storage.kuzu_graph import STATE_FAILED_DEAD_END

from .guardrails import validate_code_arguments
from .tools.docker_sandbox import DOCKER_SANDBOX_SCHEMA, docker_sandbox
from .tools.git_tool import GIT_CLONE_SCHEMA, GIT_INSPECT_SCHEMA, git_clone, git_inspect
from .tools.host_cli import HOST_CLI_SCHEMA, host_cli
from .tools.ocr import OCR_SCHEMA, ocr
from .tools.record_dead_end import RECORD_DEAD_END_SCHEMA, record_dead_end
from .tools.spawn_subagent import SPAWN_SUBAGENT_SCHEMA, spawn_subagent
from .tools.web_search import (
    VERIFY_SOURCE_SCHEMA,
    WEB_SEARCH_SCHEMA,
    verify_source,
    web_search,
)
from .tools.workspace import (
    WORKSPACE_EXEC_SCHEMA,
    WORKSPACE_INDEX_SCHEMA,
    WORKSPACE_INSPECT_SCHEMA,
    WORKSPACE_MAP_SCHEMA,
    WORKSPACE_QUERY_SCHEMA,
    WORKSPACE_WRITE_SCHEMA,
    workspace_exec,
    workspace_index,
    workspace_inspect,
    workspace_map,
    workspace_query,
    workspace_write,
)

logger = logging.getLogger("synap.mcp.registry")

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_]+")


def _slugify(text: str) -> str:
    cleaned = _SLUG_RE.sub("_", text.strip().lower()).strip("_")
    return cleaned[:36] or "unnamed"


#: Capability tags of every built-in tool. A turn only advertises the tools
#: whose capability its wording asks for, which keeps the injected catalogue
#: (part of the prompt) bounded and focused.
_TOOL_CAPABILITIES: Final[dict[str, frozenset[str]]] = {
    "web_search": frozenset({"search"}),
    "verify_source": frozenset({"search"}),
    "host_cli": frozenset({"execute", "diagnostics"}),
    "docker_sandbox": frozenset({"execute", "code"}),
    "deep_reasoning": frozenset({"reason"}),
    "ocr": frozenset({"vision"}),
    "record_dead_end": frozenset({"memory"}),
    "spawn_subagent": frozenset({"delegate"}),
    "git_clone": frozenset({"git", "workspace"}),
    "git_inspect": frozenset({"git", "workspace"}),
    "workspace_index": frozenset({"workspace"}),
    "workspace_map": frozenset({"workspace"}),
    "workspace_query": frozenset({"workspace"}),
    "workspace_inspect": frozenset({"workspace"}),
    "workspace_write": frozenset({"workspace", "write", "code"}),
    "workspace_exec": frozenset({"workspace", "execute", "code"}),
}

#: Names of every built-in tool, in catalogue order.
BUILTIN_TOOL_NAMES: Final[tuple[str, ...]] = tuple(_TOOL_CAPABILITIES)

#: Tools advertised when the turn does not ask for any capability.
_CORE_TOOL_NAMES: Final[tuple[str, ...]] = (
    "web_search",
    "workspace_query",
    "record_dead_end",
)

#: Maximum number of tools advertised in one turn.
DEFAULT_TOOL_LIMIT: Final[int] = 8

#: Vocabulary (Spanish and English, accent-free) of every capability.
_CAPABILITY_KEYWORDS: Final[dict[str, tuple[str, ...]]] = {
    "search": (
        "busca", "buscar", "internet", "web", "url", "enlace", "link", "noticia",
        "noticias", "documentacion", "docs", "precio", "clima", "github",
        "repositorio", "search", "latest", "version", "descarga", "download",
    ),
    "execute": (
        "ejecuta", "corre", "test", "tests", "pytest", "compila", "script",
        "terminal", "comando", "run", "execute", "bash", "shell", "benchmark",
    ),
    "code": (
        "codigo", "code", "programa", "funcion", "clase", "implementa",
        "refactor", "bug", "debug", "fix",
    ),
    "write": (
        "escribe", "escribi", "guarda", "crea", "modifica", "edita", "write",
        "save", "create", "edit", "patch",
    ),
    "workspace": (
        "archivo", "archivos", "directorio", "carpeta", "file", "files",
        "directory", "workspace", "repo", "proyecto", "project", "ruta", "path",
    ),
    "git": (
        "git", "commit", "diff", "branch", "rama", "clone", "clona", "merge",
        "rebase",
    ),
    "vision": (
        "imagen", "foto", "captura", "ocr", "pdf", "documento", "escanea",
        "image", "screenshot",
    ),
    "reason": (
        "analiza", "razona", "por que", "disena", "arquitectura", "compara",
        "why", "analyze", "design", "plan", "explica",
    ),
    "delegate": ("subagente", "subagent", "delega", "delegate", "paralelo", "parallel"),
    "memory": (
        "recorda", "memoria", "dead end", "callejon", "antipatron", "no repitas",
        "aprendi", "remember",
    ),
    "diagnostics": (
        "diagnostico", "estado", "proceso", "cpu", "ram", "disco", "disk",
        "nvidia", "gpu", "vram",
    ),
}


def detect_capabilities(intent: str) -> frozenset[str]:
    """Return the capabilities the wording of a turn asks for."""
    normalized = "".join(
        char
        for char in unicodedata.normalize("NFKD", intent)
        if not unicodedata.combining(char)
    ).lower()
    matched: set[str] = set()
    for capability, keywords in _CAPABILITY_KEYWORDS.items():
        if any(
            re.search(rf"\b{re.escape(keyword)}\b", normalized) for keyword in keywords
        ):
            matched.add(capability)
    return frozenset(matched)



class MCPRegistry:
    """Registry of MCP tools executable by models, integrated with Synap's memory."""

    def __init__(self) -> None:
        self._tools: dict[str, Callable[..., dict[str, Any]]] = {}
        self._schemas: dict[str, dict[str, Any]] = {}
        self._register_builtins()

    def _register_builtins(self) -> None:
        self.register("web_search", web_search, WEB_SEARCH_SCHEMA)
        self.register("verify_source", verify_source, VERIFY_SOURCE_SCHEMA)
        self.register("host_cli", host_cli, HOST_CLI_SCHEMA)
        self.register("docker_sandbox", docker_sandbox, DOCKER_SANDBOX_SCHEMA)
        self.register("deep_reasoning", deep_reasoning, DEEP_REASONING_SCHEMA)
        self.register("ocr", ocr, OCR_SCHEMA)
        self.register("record_dead_end", record_dead_end, RECORD_DEAD_END_SCHEMA)
        self.register("spawn_subagent", spawn_subagent, SPAWN_SUBAGENT_SCHEMA)
        self.register("git_clone", git_clone, GIT_CLONE_SCHEMA)
        self.register("git_inspect", git_inspect, GIT_INSPECT_SCHEMA)
        self.register("workspace_index", workspace_index, WORKSPACE_INDEX_SCHEMA)
        self.register("workspace_map", workspace_map, WORKSPACE_MAP_SCHEMA)
        self.register("workspace_query", workspace_query, WORKSPACE_QUERY_SCHEMA)
        self.register("workspace_inspect", workspace_inspect, WORKSPACE_INSPECT_SCHEMA)
        self.register("workspace_write", workspace_write, WORKSPACE_WRITE_SCHEMA)
        self.register("workspace_exec", workspace_exec, WORKSPACE_EXEC_SCHEMA)

    @property
    def tool_names(self) -> list[str]:
        """Return the names of all currently registered tools."""
        return list(self._tools.keys())

    def register(
        self,
        name: str,
        func: Callable[..., dict[str, Any]],
        schema: dict[str, Any],
    ) -> None:
        """Register a new tool handler and its OpenAI-compatible schema."""
        self._tools[name] = func
        self._schemas[name] = schema

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Return all registered tool definitions in OpenAI tools format."""
        return list(self._schemas.values())

    def select_tools(
        self, intent: str, *, limit: int = DEFAULT_TOOL_LIMIT
    ) -> list[dict[str, Any]]:
        """Return a bounded catalogue for the capabilities the turn asks for.

        The catalogue is part of the prompt prefix, so advertising all sixteen
        tools on every turn costs tokens and dilutes the instruction. The
        selection is deterministic: capability matches are scored, ties keep
        the registration order, and a turn with no recognizable intent gets
        the core set.
        """
        if limit <= 0:
            return []
        capabilities = detect_capabilities(intent)
        scored: list[tuple[int, int, str]] = []
        for order, name in enumerate(self._tools):
            matches = len(_TOOL_CAPABILITIES.get(name, frozenset()) & capabilities)
            if matches:
                scored.append((-matches, order, name))
        scored.sort()
        selected = [name for _, _, name in scored[:limit]]
        if not selected:
            selected = [name for name in _CORE_TOOL_NAMES if name in self._tools]
            selected += [
                name for name in self._tools if name not in _TOOL_CAPABILITIES
            ]
            selected = selected[:limit]
        return [self._schemas[name] for name in selected]

    def get_tool(self, name: str) -> tuple[Callable[..., dict[str, Any]], dict[str, Any]] | None:
        """Return the handler and the schema of a registered tool."""
        handler = self._tools.get(name)
        if handler is None:
            return None
        return handler, self._schemas.get(name, {})

    def unregister(self, name: str) -> bool:
        """Remove a registered tool and return whether it existed."""
        existed = name in self._tools
        self._tools.pop(name, None)
        self._schemas.pop(name, None)
        return existed

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        universe_id: str = "univ-default",
        session: Any | None = None,
    ) -> dict[str, Any]:
        """Execute a tool and log cognitive successes or dead-ends into KuzuDB."""
        handler = self._tools.get(name)
        if handler is None:
            return {
                "tool": name,
                "error": f"Tool {name!r} is not registered. Available: {sorted(self._tools.keys())}",
                "status": "error",
            }

        started = time.perf_counter()
        # Deterministic pre-execution guardrail: a payload that does not parse
        # is rejected on the CPU, before a container is instantiated.
        verdict = validate_code_arguments(name, arguments)
        if not verdict.ok:
            result = {
                "tool": name,
                "status": "error",
                "error": verdict.details,
                **verdict.to_observation(),
            }
            result["guardrail_us"] = round(verdict.elapsed_us, 2)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            result["elapsed_ms"] = round(elapsed_ms, 2)
            self._record_guardrail_rejection(name, arguments, result, universe_id, session)
            return result

        try:
            if name == "record_dead_end":
                result = handler(**arguments, session=session, universe_id=universe_id)
            else:
                result = handler(**arguments)
        except Exception as exc:
            logger.exception("Error executing tool %s with %s", name, arguments)
            result = {"tool": name, "error": str(exc), "status": "error"}

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        result["elapsed_ms"] = round(elapsed_ms, 2)
        result["tool"] = name

        # Cognitive Memory Integration with KuzuDB Graph
        if session is not None and hasattr(session, "multiverse") and hasattr(session, "graph"):
            self._record_cognitive_memory(session, universe_id, name, arguments, result)

        return result

    def _record_guardrail_rejection(
        self,
        name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        universe_id: str,
        session: Any | None,
    ) -> None:
        """Persist a guardrail rejection as a dead end of the tool family."""
        if session is None or not hasattr(session, "multiverse"):
            return
        try:
            concept_slug = f"tool_guardrail_{_slugify(name)}"
            session.graph.upsert_concept(
                concept_id=concept_slug,
                name=f"{name} guardrail rejection",
                domain="tool_failure",
                state=STATE_FAILED_DEAD_END,
                penalty_weight=1.0,
            )
            session.multiverse.record_failure(
                origin_universe_id=universe_id,
                concept_id=concept_slug,
                failed_decision_summary=(
                    f"Guardrail rejected a {name} payload before execution"
                ),
                rationale=str(result.get("details", ""))[:240],
                penalty_weight=1.0,
            )
        except Exception as exc:
            logger.debug("could not persist guardrail rejection: %s", exc)

    def _record_cognitive_memory(
        self,
        session: Any,
        universe_id: str,
        name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        """Persist verified outcomes or dead-ends into KuzuDB."""
        try:
            outcome = result.get("status")
            arg_summary = str(list(arguments.values())[0]) if arguments else ""
            concept_slug = f"tool_{name}_{_slugify(arg_summary)}"

            if outcome == "error":
                # Ensure the tool-failure concept exists in KuzuDB before recording the dead-end
                error_msg = str(
                    result.get("error") or result.get("stderr") or "Unknown tool error"
                ).strip()[:240]
                session.graph.upsert_concept(
                    concept_id=concept_slug,
                    name=f"{name} failure",
                    domain="tool_failure",
                    state="FAILED_DEAD_END",
                    penalty_weight=1.5,
                )
                session.multiverse.record_failure(
                    origin_universe_id=universe_id,
                    concept_id=concept_slug,
                    failed_decision_summary=f"Tool {name} failed with args {arg_summary[:60]}",
                    rationale=error_msg,
                    penalty_weight=1.5,
                )
            elif outcome == "success":
                # Record successful decision in KuzuDB
                decision_id = f"dec_{uuid.uuid4().hex[:12]}"
                session.graph.upsert_decision(
                    decision_id=decision_id,
                    universe_id=universe_id,
                    summary=f"Tool {name} executed successfully",
                    rationale=f"Result verified: {str(result.get('stdout', result.get('total_found', 'ok')))[:80]}",
                    state="ACTIVE",
                    confidence=0.95,
                )
        except Exception as exc:
            logger.warning("Could not persist tool execution to cognitive graph: %s", exc)


default_registry: Final[MCPRegistry] = MCPRegistry()
