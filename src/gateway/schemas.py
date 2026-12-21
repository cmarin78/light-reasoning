"""Pydantic request schemas of the gateway API."""

from __future__ import annotations

from typing import Any, Final

from pydantic import BaseModel, Field, field_validator

from inference import config as inference_config

from gateway.react import MAX_TOOL_ITERATIONS, MAX_TOOL_ITERATIONS_CEILING
from gateway.routes.workspace import OutputConstraintsRequest

#: Public OpenAI-compatible model id. The alias lives in ``inference.config``
#: so the CLI, the gateway and the serving name stay one identity.
DEFAULT_MODEL_NAME: Final[str] = inference_config.MAIN_MODEL_ALIAS


class ChatMessage(BaseModel):
    """OpenAI chat message schema."""

    role: str
    content: str = ""

    @field_validator("content", mode="before")
    @classmethod
    def normalize_content(cls, v: Any) -> str:
        """Accept either raw strings or OpenAI structured content block arrays."""
        if isinstance(v, str):
            return v
        if isinstance(v, list):
            parts: list[str] = []
            for item in v:
                if isinstance(item, dict):
                    txt = item.get("text")
                    if txt:
                        parts.append(str(txt))
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(parts)
        return str(v or "")


class ChatCompletionRequest(BaseModel):
    """OpenAI chat completion request schema."""

    model: str = DEFAULT_MODEL_NAME
    messages: list[ChatMessage]
    temperature: float = 0.2
    max_tokens: int = Field(default=-1, ge=-1, le=131072)
    stream: bool = False
    user: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    output_constraints: OutputConstraintsRequest | None = Field(
        default=None,
        description=(
            "Deterministic output rules (forbidden patterns/characters and "
            "schema enforcement) applied to the answer before it is delivered."
        ),
    )
    max_tool_iterations: int | None = Field(
        default=None,
        ge=1,
        le=MAX_TOOL_ITERATIONS_CEILING,
        description=(
            "Maximum number of ReAct tool rounds for this request. "
            f"Defaults to {MAX_TOOL_ITERATIONS}; hard ceiling {MAX_TOOL_ITERATIONS_CEILING}."
        ),
    )
    deep_exploration: bool = Field(
        default=False,
        description=(
            "Explore the turn in parallel branches (MCTS) instead of retrying "
            "linearly. Equivalent to the '/think:deep' directive."
        ),
    )


class ToolExecuteRequest(BaseModel):
    """MCP tool execution request schema."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    universe_id: str | None = None


class GoalRequest(BaseModel):
    """Autonomous goal execution request schema."""

    objective: str = Field(..., min_length=1, description="Autonomous goal objective description.")
    master_url: str | None = None
    worker_url: str | None = None
