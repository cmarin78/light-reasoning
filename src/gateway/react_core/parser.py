"""Parsing of the inline and OpenAI tool-call dialects."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Final, Mapping, Sequence

from mcp.registry import BUILTIN_TOOL_NAMES

#: Default tool names recognized for bare tool calls when no registry is supplied.
DEFAULT_KNOWN_TOOLS: Final[tuple[str, ...]] = BUILTIN_TOOL_NAMES

#: Opening marker of the inline tool-call dialect.
TOOL_CALL_MARKER: Final[str] = "<tool_call>"

#: Closing marker of the inline tool-call dialect.
TOOL_CALL_END: Final[str] = "</tool_call>"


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
