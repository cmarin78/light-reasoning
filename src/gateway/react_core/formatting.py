"""Sanitising model text and formatting tool observations."""

from __future__ import annotations

import json
import re
from typing import Any, Final, Mapping, Sequence

from inference.prompt_fragments import (
    WEB_SEARCH_EMPTY_GUIDANCE,
    WEB_SEARCH_EVIDENCE_GUIDANCE,
)

from .parser import (
    DEFAULT_KNOWN_TOOLS,
    TOOL_CALL_END,
    TOOL_CALL_MARKER,
    ToolCall,
    _build_bare_tool_pattern,
    extract_balanced_json,
)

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
