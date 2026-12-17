"""OpenAI-compatible SSE frame builders for the gateway."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from gateway.react import ToolCall


def _reset_frame(completion_id: str, created_time: int, model_name: str) -> str:
    """Return the SSE frame that drops the text streamed so far in the bubble."""
    reset_event = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": {"content": "", "reset": True},
                "finish_reason": None,
            }
        ],
    }
    return f"data: {json.dumps(reset_event)}\n\n"


def _openai_calls(raw_calls: Sequence[Any]) -> list[ToolCall]:
    """Convert the transport's tool calls into :class:`ToolCall` objects."""
    calls: list[ToolCall] = []
    for raw in raw_calls:
        if not isinstance(raw, Mapping):
            continue
        name = str(raw.get("name") or "").strip()
        if not name:
            continue
        arguments = raw.get("arguments")
        parsed: dict[str, Any] = {}
        if isinstance(arguments, Mapping):
            parsed = {str(key): value for key, value in arguments.items()}
        elif isinstance(arguments, str) and arguments.strip():
            try:
                decoded = json.loads(arguments)
            except json.JSONDecodeError:
                decoded = None
            if isinstance(decoded, Mapping):
                parsed = {str(key): value for key, value in decoded.items()}
        calls.append(ToolCall(name=name, arguments=parsed, raw=json.dumps(raw, default=str)))
    return calls


def _content_frame(
    completion_id: str,
    created_time: int,
    model_name: str,
    content: str,
) -> str:
    """Render an assistant text chunk as an SSE frame."""
    event = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": {"content": content},
                "finish_reason": None,
            }
        ],
    }
    return f"data: {json.dumps(event)}\n\n"


def _tool_call_frame(
    completion_id: str,
    created_time: int,
    model_name: str,
    calls: Sequence[ToolCall],
    finish_reason: str | None = None,
) -> str:
    """Render the tool calls of a turn as OpenAI-compatible SSE deltas.

    External orchestrators (Hermes and any other OpenAI-compatible client)
    own the execution of their own tools: the gateway only forwards the call.
    """
    event = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [call.to_openai(index) for index, call in enumerate(calls)]
                },
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(event)}\n\n"


def _tool_frame(
    completion_id: str,
    created_time: int,
    model_name: str,
    payload: Mapping[str, Any],
) -> str:
    """Render a tool telemetry frame as an SSE chunk."""
    event = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model_name,
        "choices": [],
        **dict(payload),
    }
    return f"data: {json.dumps(event)}\n\n"
