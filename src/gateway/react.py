"""ReAct (reason + act) tool-calling support for the Synap gateway.

Two tool-call dialects are supported:

* the Qwen/Llama inline format emitted by the local GGUF models::

      <tool_call>{"name": "web_search", "arguments": {"query": "kuzu"}}</tool_call>

* the OpenAI standard ``choices[].delta.tool_calls`` array.

The module owns the parsing, the stream sanitiser (so the raw tool markup
never reaches the user interface) and the observation formatting; the
gateway drives the iterative loop.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Final, Mapping, Sequence

from inference.prompt_fragments import (
    WEB_SEARCH_EMPTY_GUIDANCE,
    WEB_SEARCH_EVIDENCE_GUIDANCE,
)
from mcp.registry import BUILTIN_TOOL_NAMES

from reasoning.mcts_planner import (
    BRANCH_FAILURE_THRESHOLD,
    MCTSPlanner,
    MCTSResult,
    should_branch,
)

__all__ = [
    "DEFAULT_KNOWN_TOOLS",
    "ToolCall",
    "ToolCallStreamParser",
    "MAX_TOOL_ITERATIONS",
    "MAX_TOOL_ITERATIONS_CEILING",
    "resolve_max_tool_iterations",
    "TOOL_CALL_MARKER",
    "TOOL_CALL_END",
    "DEEP_THINK_DIRECTIVE",
    "WEB_SEARCH_SYNTHESIS_CONTRACT",
    "WEB_SEARCH_NO_REPEAT_GUIDANCE",
    "BRANCH_FAILURE_THRESHOLD",
    "detect_deep_exploration",
    "strip_deep_directive",
    "should_branch",
    "run_deep_exploration",
    "parse_tool_calls",
    "parse_openai_tool_calls",
    "parse_tool_call_block",
    "strip_tool_calls",
    "sanitize_markdown_links",
    "format_observation",
    "tool_event_start",
    "tool_event_result",
]

#: Directives that ask the turn to explore in depth instead of retrying linearly.
DEEP_THINK_DIRECTIVE: Final[str] = "/think:deep"
DEEP_THINK_DIRECTIVES: Final[tuple[str, ...]] = ("/think:deep", "/think")

#: Extra contract appended to a web search observation that carries evidence.
#: The model must answer from the snippets and, when they do not state the
#: requested fact, name the missing evidence instead of asserting a remembered
#: value as if the sources had confirmed it.
WEB_SEARCH_SYNTHESIS_CONTRACT: Final[str] = (
    "CONTRATO DE SÍNTESIS: respondé la pregunta usando title/snippet de los resultados. "
    "Si una fuente oficial afirma el dato, dalo y citá su URL exacta como [Título](URL). "
    "Si NINGUNA fuente afirma el dato pedido, enumerá exactamente qué evidencia faltó "
    "(por ejemplo 'ninguna fuente indica la versión vigente') y NO presentes un dato de "
    "memoria como si estuviera confirmado. Nunca inventes versiones, fechas, claves ni "
    "identificadores."
)

#: Extra contract after a web search without usable sources. It names the query
#: already tried so the model cannot silently repeat it, and it overrides any
#: instruction to hide the failed search: the honest unknown is the answer.
WEB_SEARCH_NO_REPEAT_GUIDANCE: Final[str] = (
    "NO repitas esa misma query: ya fue ejecutada en este turno y devolvió cero fuentes. "
    "Reformulá con 2-4 términos clave distintos (entidades exactas, sin palabras de "
    "relleno) o respondé declarando explícitamente que no hubo evidencia web. Si no hubo "
    "evidencia, decilo con franqueza y no presentes datos de memoria como vigentes. "
    "Nunca inventes una versión, cifra, clave, identificador ni fecha para llenar el vacío."
)

#: Maximum number of tool iterations in a single ReAct loop.
MAX_TOOL_ITERATIONS: Final[int] = 10

#: Hard safety ceiling for a client-requested iteration budget.
MAX_TOOL_ITERATIONS_CEILING: Final[int] = 20


def detect_deep_exploration(text: str) -> bool:
    """Return whether the text asks for a deep (branching) exploration.

    Recognises both ``/think:deep`` and ``/think`` anywhere in the message,
    so either directive can be appended or prepended to a question.
    """
    lower = (text or "").lower()
    return any(d in lower for d in DEEP_THINK_DIRECTIVES)


def strip_deep_directive(text: str) -> str:
    """Return the text without deep-exploration directives."""
    if not text:
        return ""
    cleaned = text
    for directive in sorted(DEEP_THINK_DIRECTIVES, key=len, reverse=True):
        cleaned = re.sub(re.escape(directive), "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


async def run_deep_exploration(
    planner: MCTSPlanner,
    problem: str,
    context: str = "",
    *,
    trigger: str = "deep",
) -> MCTSResult:
    """Explore the problem in parallel branches and return the search result.

    The planner forks the current universe, evaluates every leaf and prunes the
    dead branches; the caller receives the winner and the list of pruned
    universes.
    """
    return await planner.explore(problem, context, trigger=trigger)


def resolve_max_tool_iterations(value: int | None) -> int:
    """Clamp a requested ReAct iteration budget into ``[1, MAX_TOOL_ITERATIONS_CEILING]``.

    ``None`` (or a non-positive value) falls back to the default budget of
    :data:`MAX_TOOL_ITERATIONS`.
    """
    if value is None or value <= 0:
        return MAX_TOOL_ITERATIONS
    return max(1, min(int(value), MAX_TOOL_ITERATIONS_CEILING))

#: Default tool names recognized for bare tool calls when no registry is supplied.
DEFAULT_KNOWN_TOOLS: Final[tuple[str, ...]] = BUILTIN_TOOL_NAMES

#: Opening marker of the inline tool-call dialect.
TOOL_CALL_MARKER: Final[str] = "<tool_call>"

#: Closing marker of the inline tool-call dialect.
TOOL_CALL_END: Final[str] = "</tool_call>"

#: Longest prefix of the markers that may still be completed by the next chunk.
_TAG_PREFIXES: Final[tuple[str, ...]] = tuple(
    sorted(
        set(
            tag[:i]
            for tag in (
                TOOL_CALL_MARKER,
                TOOL_CALL_END,
                "<toolcall>",
                "</toolcall>",
                "<call>",
                "</call>",
            )
            for i in range(1, len(tag) + 1)
        ),
        key=len,
        reverse=True,
    )
)
_MARKER_PREFIXES: Final[tuple[str, ...]] = _TAG_PREFIXES


@dataclass(frozen=True)
class ToolCall:
    """A tool invocation requested by the model."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    #: Identifier of the call, forwarded verbatim to an external client.
    id: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON payload of the call."""
        return {"name": self.name, "arguments": dict(self.arguments)}

    def to_openai(self, index: int = 0) -> dict[str, Any]:
        """Return the OpenAI-compatible ``tool_calls`` entry of the call."""
        return {
            "index": index,
            "id": self.id or _call_id(self.name, self.arguments),
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, default=str, ensure_ascii=False),
            },
        }


def _call_id(name: str, arguments: Mapping[str, Any]) -> str:
    """Return a stable OpenAI-style identifier for a tool call."""
    digest = hashlib.blake2b(
        json.dumps(dict(arguments), sort_keys=True, default=str).encode("utf-8"),
        digest_size=8,
    ).hexdigest()
    return f"call_{name}_{digest}"


def _loads_arguments(value: Any) -> dict[str, Any]:
    """Coerce tool arguments into a mapping."""
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"input": value}
        if isinstance(parsed, Mapping):
            return {str(key): item for key, item in parsed.items()}
        return {"input": parsed}
    return {}


def extract_balanced_json(s: str) -> tuple[str | None, int]:
    """Extract the first balanced JSON object {...} starting from s."""
    start = s.find("{")
    if start < 0:
        return None, 0
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(s)):
        c = s[i]
        if escape:
            escape = False
            continue
        if c == "\\":
            escape = True
            continue
        if c == '"':
            in_string = not in_string
            continue
        if not in_string:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return s[start : i + 1], i + 1
    return None, 0


def parse_tool_call_block(
    block: str,
    default_name: str | None = None,
) -> ToolCall | None:
    """Parse the JSON body or shorthand syntax of a tool invocation."""
    text = block.strip()
    if not text:
        return None
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()

    payload: Any = None
    inferred_name: str | None = default_name

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        brace_idx = text.find("{")
        if brace_idx > 0:
            prefix = text[:brace_idx].strip()
            prefix_clean = re.sub(r"[\s(:=]+$", "", prefix).strip()
            if re.match(r"^[a-zA-Z0-9_-]+$", prefix_clean):
                inferred_name = prefix_clean

        extracted, _ = extract_balanced_json(text)
        if extracted:
            try:
                payload = json.loads(extracted)
            except json.JSONDecodeError:
                return None
        else:
            return None

    if not isinstance(payload, Mapping):
        return None

    name = str(payload.get("name") or payload.get("tool") or "").strip()
    if not name and isinstance(payload.get("function"), Mapping):
        name = str(payload["function"].get("name") or "").strip()
    if not name and inferred_name:
        name = inferred_name.strip()

    if not name:
        return None

    if "arguments" in payload or "parameters" in payload or "args" in payload:
        raw_args = payload.get("arguments", payload.get("parameters", payload.get("args")))
        arguments = _loads_arguments(raw_args)
    elif isinstance(payload.get("function"), Mapping) and "arguments" in payload["function"]:
        arguments = _loads_arguments(payload["function"]["arguments"])
    elif inferred_name and name == inferred_name:
        arguments = _loads_arguments(payload)
    else:
        arguments = {}

    return ToolCall(name=name, arguments=arguments, raw=text, id=_call_id(name, arguments))


def _build_bare_tool_pattern(tools: tuple[str, ...]) -> re.Pattern[str]:
    """Compile the regex matching bare, bracketed, or corrupted tool calls."""
    tools_pipe = "|".join(re.escape(t) for t in tools)
    return re.compile(
        rf"(?:^|(?<=[\s\n]))(?:"
        rf"(?:[\(\[\`\*]+\s*)?(?P<bare_name>{tools_pipe})(?:\s*[\)\]\`\*]+)?\s*(?:[\(\:]\s*)?\{{"
        rf"|"
        rf"(?:```(?:json)?\s*|[A-Za-z0-9_]{{1,16}}[\s:]*)?\{{\s*(?:\"(?:name|tool)\"\s*:\s*\"(?P<json_name>{tools_pipe})\"|\"function\"\s*:\s*\{{\s*\"name\"\s*:\s*\"(?P<fn_name>{tools_pipe})\")"
        rf")"
    )


def _scan_bare_tool_calls(
    text: str,
    tools: tuple[str, ...],
) -> list[ToolCall]:
    """Extract bare tool calls like `web_search{"query": "..."}` or `(workspace_map){...}`."""
    calls: list[ToolCall] = []
    if not text or not tools:
        return calls
    pattern = _build_bare_tool_pattern(tools)
    pos = 0
    while pos < len(text):
        m = pattern.search(text, pos)
        if not m:
            break
        tool_name = m.group("bare_name") or m.group("json_name") or m.group("fn_name")
        start_idx = m.start()
        brace_pos = text.find("{", start_idx)
        if brace_pos < 0:
            pos = m.end()
            continue
        json_str, json_end = extract_balanced_json(text[brace_pos:])
        if json_str is not None:
            end_idx = brace_pos + json_end
            if end_idx < len(text) and text[end_idx] == ")":
                end_idx += 1
            if text[end_idx:].lstrip().startswith("```"):
                fence_idx = text.find("```", end_idx)
                if fence_idx >= 0:
                    end_idx = fence_idx + 3
            trailing = text[end_idx:].lstrip()
            for tag in (TOOL_CALL_END, "</toolcall>", "</call>"):
                if trailing.startswith(tag):
                    tag_idx = text.find(tag, end_idx)
                    if tag_idx >= 0:
                        end_idx = tag_idx + len(tag)
                    break
            raw_block = text[start_idx:end_idx]
            call = parse_tool_call_block(raw_block, default_name=tool_name)
            if call is not None:
                calls.append(call)
            pos = end_idx
        else:
            pos = m.end()
    return calls


def parse_tool_calls(
    text: str,
    known_tools: Sequence[str] | None = None,
) -> list[ToolCall]:
    """Return every inline tool call contained in ``text``."""
    calls: list[ToolCall] = []
    if not text:
        return calls
    tools = tuple(known_tools) if known_tools is not None else DEFAULT_KNOWN_TOOLS
    remainder = text
    while True:
        start = remainder.find(TOOL_CALL_MARKER)
        if start < 0:
            break
        head = remainder[:start]
        if head.strip():
            calls.extend(_scan_bare_tool_calls(head, tools))

        remainder = remainder[start + len(TOOL_CALL_MARKER) :]
        end = remainder.find(TOOL_CALL_END)
        if end >= 0:
            call = parse_tool_call_block(remainder[:end])
            if call is not None:
                calls.append(call)
            remainder = remainder[end + len(TOOL_CALL_END) :]
            continue

        # Tolerant extraction: balanced JSON without standard closing tag
        json_str, json_end = extract_balanced_json(remainder)
        if json_str is not None:
            prefix = remainder[: remainder.find("{")].strip()
            call = parse_tool_call_block(prefix + json_str)
            if call is not None:
                calls.append(call)
            after = remainder[json_end:].lstrip()
            for tag in (TOOL_CALL_END, TOOL_CALL_MARKER, "</toolcall>"):
                if after.startswith(tag):
                    after = after[len(tag) :].lstrip()
            remainder = after
            continue
        break

    if remainder.strip():
        calls.extend(_scan_bare_tool_calls(remainder, tools))

    return calls


def parse_openai_tool_calls(payload: Mapping[str, Any]) -> list[ToolCall]:
    """Return the tool calls of an OpenAI style response or delta."""
    calls: list[ToolCall] = []
    choices = payload.get("choices")
    if not isinstance(choices, Sequence):
        return calls
    for choice in choices:
        if not isinstance(choice, Mapping):
            continue
        delta = choice.get("delta")
        message = choice.get("message")
        source: Any = delta if isinstance(delta, Mapping) else message
        if not isinstance(source, Mapping):
            continue
        raw_calls = source.get("tool_calls")
        if not isinstance(raw_calls, Sequence):
            continue
        for raw_call in raw_calls:
            if not isinstance(raw_call, Mapping):
                continue
            function = raw_call.get("function")
            if not isinstance(function, Mapping):
                continue
            name = str(function.get("name") or "").strip()
            if not name:
                continue
            arguments = _loads_arguments(function.get("arguments"))
            calls.append(
                ToolCall(
                    name=name,
                    arguments=arguments,
                    raw=json.dumps(dict(function), default=str),
                    id=str(raw_call.get("id") or "") or _call_id(name, arguments),
                )
            )
    return calls


def strip_role_markers(text: str) -> str:
    """Remove hallucinated chat/role markers like [TOOL], [OBSERVATION], [ASSISTANT]."""
    if not text:
        return ""
    cleaned = re.sub(r"(?m)^\s*\[OBSERVATION\b.*$\n?", "", text)
    cleaned = re.sub(r"(?m)^\s*\[(?:TOOL|ASSISTANT|USER|SYSTEM)\b[^\]]*\]\s*", "", cleaned)
    return cleaned.strip()


def strip_tool_calls(
    text: str,
    known_tools: Sequence[str] | None = None,
) -> str:
    """Remove both inline <tool_call> tags, bare tool-call blocks, and role markers."""
    if not text:
        return ""
    tools = tuple(known_tools) if known_tools is not None else DEFAULT_KNOWN_TOOLS
    cleaned = re.sub(
        re.escape(TOOL_CALL_MARKER) + r".*?" + re.escape(TOOL_CALL_END),
        "",
        text,
        flags=re.DOTALL,
    )
    cleaned = re.sub(r"</?(?:tool_call|toolcall|call)>", "", cleaned)

    pattern = _build_bare_tool_pattern(tools)
    while True:
        m = pattern.search(cleaned)
        if not m:
            break
        start_idx = m.start()
        brace_pos = cleaned.find("{", start_idx)
        if brace_pos < 0:
            break
        json_str, json_end = extract_balanced_json(cleaned[brace_pos:])
        if json_str is not None:
            end_idx = brace_pos + json_end
            if end_idx < len(cleaned) and cleaned[end_idx] == ")":
                end_idx += 1
            if cleaned[end_idx:].lstrip().startswith("```"):
                fence_idx = cleaned.find("```", end_idx)
                if fence_idx >= 0:
                    end_idx = fence_idx + 3
            trailing = cleaned[end_idx:].lstrip()
            for tag in (TOOL_CALL_END, "</toolcall>", "</call>"):
                if trailing.startswith(tag):
                    tag_idx = cleaned.find(tag, end_idx)
                    if tag_idx >= 0:
                        end_idx = tag_idx + len(tag)
                    break
            cleaned = cleaned[:start_idx] + cleaned[end_idx:]
        else:
            break
    cleaned = strip_role_markers(cleaned)
    return cleaned.strip()


def format_observation(
    tool: str,
    result: Mapping[str, Any],
    max_field_length: int = 4000,
) -> str:
    """Render a tool result as the observation injected into the buffer.

    Preserves all informative fields (text, stdout, stderr, output, results,
    counts, etc.) while safely truncating excessively long string fields
    before serialisation to preserve valid JSON formatting.
    """
    status = str(result.get("status", "unknown"))
    payload: dict[str, Any] = {
        "tool": tool,
        "status": status,
    }
    skip_keys = {"tool", "status", "elapsed_ms"}
    for key, value in result.items():
        if key in skip_keys:
            continue
        if isinstance(value, str):
            if len(value) > max_field_length:
                payload[key] = (
                    value[:max_field_length]
                    + f"... [truncated {len(value) - max_field_length} chars]"
                )
            else:
                payload[key] = value
        else:
            payload[key] = value

    if tool == "web_search":
        raw_results = result.get("results")
        count = result.get("count", len(raw_results) if isinstance(raw_results, list) else 0)
        is_empty = count == 0 or (isinstance(raw_results, list) and len(raw_results) == 0) or "no results" in str(result.get("output", "")).lower()
        attempted_query = str(result.get("query") or "").strip()
        if is_empty:
            # The base guidance asks the model to hide the failed search. That
            # contradicts the honest-unknown rule: with zero sources there is
            # nothing to hide, so the failure is stated instead.
            guidance = WEB_SEARCH_EMPTY_GUIDANCE.replace(
                "sin mencionar que la búsqueda falló",
                "declarando explícitamente que no hubo evidencia web",
            )
            if attempted_query:
                guidance += f" QUERY YA INTENTADA: {attempted_query!r}."
            if result.get("duplicate_query"):
                guidance += " Esa query exacta ya se ejecutó antes en este turno."
            payload["_guidance"] = f"{guidance} {WEB_SEARCH_NO_REPEAT_GUIDANCE}"
        else:
            payload["_guidance"] = (
                f"{WEB_SEARCH_EVIDENCE_GUIDANCE} {WEB_SEARCH_SYNTHESIS_CONTRACT}"
            )

    return f"[OBSERVATION] tool={tool} status={status} " + json.dumps(
        payload, ensure_ascii=False, default=str
    )


def tool_event_start(call: ToolCall) -> dict[str, Any]:
    """Return the SSE telemetry payload announcing a tool call."""
    return {
        "type": "tool_call_start",
        "tool": call.name,
        "arguments": dict(call.arguments),
    }


def tool_event_result(
    call: ToolCall,
    result: Mapping[str, Any],
    duration_ms: float,
) -> dict[str, Any]:
    """Return the SSE telemetry payload carrying the tool result."""
    output: Any = result.get("output")
    if output is None:
        output = {
            key: value
            for key, value in result.items()
            if key not in {"tool", "status", "elapsed_ms"}
        }
    return {
        "type": "tool_call_result",
        "tool": call.name,
        "status": str(result.get("status", "unknown")),
        "output": output,
        "duration_ms": round(float(duration_ms), 2),
        "error": result.get("error"),
    }


_MD_LINK_RE: Final[re.Pattern[str]] = re.compile(
    r"\[(?P<label>[^\[\]\n]+)\]\((?P<url>https?://[^\s\)\n]+)\)"
)
_INCOMPLETE_MD_LINK_RE: Final[re.Pattern[str]] = re.compile(
    r"\[[^\[\]\n]{1,160}\]\([^\)\n]{0,240}$"
)
_SHARED_HOST_PLATFORMS: Final[frozenset[str]] = frozenset({
    "github.com",
    "www.github.com",
    "gitlab.com",
    "bitbucket.org",
    "youtube.com",
    "www.youtube.com",
    "youtu.be",
    "reddit.com",
    "www.reddit.com",
    "medium.com",
    "stackoverflow.com",
    "hub.docker.com",
    "ghcr.io",
    "pypi.org",
    "www.npmjs.com",
    "storage.googleapis.com",
})


def sanitize_markdown_links(text: str) -> str:
    """Verify markdown links `[label](https://...)` and strip or repair dead (404) URLs."""
    if "](" not in text or "http" not in text:
        return text
    import urllib.parse
    from mcp.tools.web_search import resolve_live_url_for_label, verify_source_url

    def _replace(match: re.Match[str]) -> str:
        label = match.group("label")
        url = match.group("url")
        check = verify_source_url(url, timeout=2.0, use_cache=True)
        if check.get("alive"):
            canonical = str(check.get("url") or url)
            return f"[{label}]({canonical})"
        # If a deep path on a dedicated project domain (e.g. https://headscale.net/docs/)
        # is 404, check whether the domain root (https://headscale.net/) is live.
        parsed = urllib.parse.urlparse(url)
        host = parsed.netloc.lower()
        if (
            parsed.scheme in ("http", "https")
            and host
            and host not in _SHARED_HOST_PLATFORMS
            and not host.endswith(".github.io")
            and parsed.path not in ("", "/")
        ):
            root_url = f"{parsed.scheme}://{parsed.netloc}/"
            root_check = verify_source_url(root_url, timeout=2.0, use_cache=True)
            if root_check.get("alive"):
                canonical_root = str(root_check.get("url") or root_url)
                return f"[{label}]({canonical_root})"
        # Fallback: resolve the live URL for the label via SearXNG (e.g.
        # [Headscale - GitHub](https://github.com/headscale/headscale) ->
        # [Headscale - GitHub](https://github.com/juanfont/headscale))
        resolved_url = resolve_live_url_for_label(label, url)
        if resolved_url:
            return f"[{label}]({resolved_url})"
        return label

    return _MD_LINK_RE.sub(_replace, text)


class ToolCallStreamParser:
    """Incrementally extracts inline tool calls from a token stream.

    The parser forwards only the *safe* text: everything that looks like an
    in-flight tool call (either <tool_call> markup or bare tool names like
    web_search{...}) is held back until the block is complete, so the raw
    tool syntax never reaches the chat view.
    """

    def __init__(
        self,
        known_tools: Sequence[str] | None = None,
        verify_links: bool = False,
    ) -> None:
        self._buffer = ""
        self.calls: list[ToolCall] = []
        self._known_tools: tuple[str, ...] = (
            tuple(known_tools) if known_tools is not None else DEFAULT_KNOWN_TOOLS
        )
        self._tool_pattern = _build_bare_tool_pattern(self._known_tools)
        self._verify_links = verify_links

    def feed(self, chunk: str) -> str:
        """Consume a streamed chunk and return the text safe to forward."""
        if not chunk:
            return ""
        self._buffer += chunk
        out = self._drain(final=False)
        return sanitize_markdown_links(out) if (self._verify_links and out) else out

    def flush(self) -> str:
        """Finish the stream and return any remaining safe text."""
        remainder = self._drain(final=True)
        remainder += self._buffer
        self._buffer = ""
        remainder = re.sub(r"</?(?:tool_call|toolcall|call)>", "", remainder)
        remainder = strip_role_markers(remainder)
        return (
            sanitize_markdown_links(remainder)
            if (self._verify_links and remainder)
            else remainder
        )

    def _drain(self, final: bool) -> str:
        # 0. Clean standalone tags or role markers at buffer head
        while True:
            m_tag = re.match(r"^\s*</?(?:tool_call|toolcall|call)>\s*", self._buffer)
            if m_tag:
                self._buffer = self._buffer[m_tag.end():]
                continue
            m_role = re.match(r"^\s*\[(?:TOOL|OBSERVATION|ASSISTANT|USER|SYSTEM)\b[^\]]*\]\s*", self._buffer)
            if m_role:
                self._buffer = self._buffer[m_role.end():]
                continue
            break

        # 1. Standard <tool_call> marker
        index = self._buffer.find(TOOL_CALL_MARKER)
        if index >= 0:
            head = self._buffer[:index]
            rest = self._buffer[index + len(TOOL_CALL_MARKER) :]
            end = rest.find(TOOL_CALL_END)
            if end >= 0:
                call = parse_tool_call_block(rest[:end])
                if call is not None:
                    self.calls.append(call)
                self._buffer = rest[end + len(TOOL_CALL_END) :]
                return head + self._drain(final)

            if final:
                json_str, _ = extract_balanced_json(rest)
                if json_str is not None:
                    call = parse_tool_call_block(json_str)
                    if call is not None:
                        self.calls.append(call)
                self._buffer = ""
                return head

            self._buffer = TOOL_CALL_MARKER + rest
            return head

        # 2. Bare tool call (e.g. web_search{"query": ...} or {"name": "host_cli", ...})
        m = self._tool_pattern.search(self._buffer)
        if m:
            head = self._buffer[: m.start()]
            tool_start = m.start()
            tool_name = m.group("bare_name") or m.group("json_name") or m.group("fn_name")
            brace_pos = self._buffer.find("{", tool_start)
            json_str, json_end = extract_balanced_json(self._buffer[brace_pos:])
            if json_str is not None:
                end_pos = brace_pos + json_end
                if end_pos < len(self._buffer) and self._buffer[end_pos] == ")":
                    end_pos += 1
                if self._buffer[end_pos:].lstrip().startswith("```"):
                    fence_idx = self._buffer.find("```", end_pos)
                    if fence_idx >= 0:
                        end_pos = fence_idx + 3
                trailing = self._buffer[end_pos:].lstrip()
                for tag in (TOOL_CALL_END, "</toolcall>", "</call>"):
                    if trailing.startswith(tag):
                        tag_idx = self._buffer.find(tag, end_pos)
                        if tag_idx >= 0:
                            end_pos = tag_idx + len(tag)
                        break
                raw_block = self._buffer[tool_start:end_pos]
                call = parse_tool_call_block(raw_block, default_name=tool_name)
                if call is not None:
                    self.calls.append(call)
                self._buffer = self._buffer[end_pos:]
                return head + self._drain(final)

            if final:
                json_str_tol, json_end_tol = extract_balanced_json(self._buffer[brace_pos:])
                if json_str_tol is not None:
                    end_pos = brace_pos + json_end_tol
                    if self._buffer[end_pos:].lstrip().startswith("```"):
                        fence_idx = self._buffer.find("```", end_pos)
                        if fence_idx >= 0:
                            end_pos = fence_idx + 3
                    trailing = self._buffer[end_pos:].lstrip()
                    for tag in (TOOL_CALL_END, "</toolcall>", "</call>"):
                        if trailing.startswith(tag):
                            tag_idx = self._buffer.find(tag, end_pos)
                            if tag_idx >= 0:
                                end_pos = tag_idx + len(tag)
                            break
                    call = parse_tool_call_block(
                        self._buffer[tool_start:end_pos],
                        default_name=tool_name,
                    )
                    if call is not None:
                        self.calls.append(call)
                    self._buffer = self._buffer[end_pos:]
                    return head + self._drain(final)
                out = self._buffer
                self._buffer = ""
                return re.sub(r"</?(?:tool_call|toolcall|call)>", "", out)

            self._buffer = self._buffer[tool_start:]
            return head

        if final:
            out = self._buffer
            self._buffer = ""
            return re.sub(r"</?(?:tool_call|toolcall|call)>", "", out)

        # 3. Check in-flight candidate prefixes at the buffer tail
        keep = 0
        for prefix in _MARKER_PREFIXES:
            if self._buffer.endswith(prefix):
                keep = len(prefix)
                break

        if not keep:
            for t in self._known_tools:
                base_forms = (t, f"({t}", f"[{t}", f"`{t}")
                candidates: list[str] = ["(", "[", "`"]
                for form in base_forms:
                    candidates.extend(form[:i] for i in range(1, len(form) + 1))
                candidates.extend([
                    t + "(", t + " (", t + "{", t + " {", t + ":", t + ": ",
                    f"({t})", f"({t})(", f"({t}) ",
                    f"[{t}]", f"[{t}](", f"[{t}] ",
                    f"`{t}`", f"`{t}`(", f"`{t}` ",
                ])
                for cand in candidates:
                    if self._buffer.endswith(cand):
                        pos = len(self._buffer) - len(cand)
                        if pos == 0 or self._buffer[pos - 1].isspace():
                            keep = max(keep, len(cand))

        if not keep:
            m_tail = re.search(
                r"(?:^|(?<=[\s\n]))(?:```(?:json)?\s*|[A-Za-z0-9_]{1,16}[\s:]*)?(?:\{|\{\"[^\"]*\"?|\{\s*\"(?:name|tool)\"[^}]*)$",
                self._buffer,
            )
            if m_tail:
                keep = len(self._buffer) - m_tail.start()
            elif not self.calls and len(self._buffer) <= 8 and not any(c.isspace() for c in self._buffer):
                keep = len(self._buffer)

        if not keep and self._verify_links:
            m_link = _INCOMPLETE_MD_LINK_RE.search(self._buffer)
            if m_link:
                keep = len(self._buffer) - m_link.start()
            elif "[" in self._buffer:
                last_bracket = self._buffer.rfind("[")
                tail_slice = self._buffer[last_bracket:]
                if "\n" not in tail_slice and "]" not in tail_slice and len(tail_slice) <= 120:
                    keep = len(tail_slice)

        if keep:
            out = self._buffer[:-keep]
            self._buffer = self._buffer[-keep:]
            return re.sub(r"</?(?:tool_call|toolcall|call)>", "", out)

        out = self._buffer
        self._buffer = ""
        return re.sub(r"</?(?:tool_call|toolcall|call)>", "", out)
