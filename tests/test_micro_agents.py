"""Tests of the ephemeral micro-agent executor (no live stack).

The CPU worker is replaced by a scripted transport injected into the existing
InferenceClient, so every test is deterministic and offline.
"""

from __future__ import annotations

import asyncio
from typing import Any, AsyncGenerator, Mapping

import pytest

from inference.client import InferenceClient
from core.micro_agents import (
    BUILTIN_MICRO_AGENTS,
    MicroAgent,
    MicroAgentResult,
    get_micro_agent,
    run_micro_agent,
)


def _run(coro: Any) -> Any:
    """Drive one coroutine on a fresh event loop."""
    return asyncio.run(coro)


class _ScriptedTransport:
    """Transport that replays a fixed script of chunks or a fixed failure."""

    def __init__(
        self,
        chunks: list[str],
        *,
        delay: float = 0.0,
        fail: Exception | None = None,
    ) -> None:
        self.chunks = chunks
        self.delay = delay
        self.fail = fail
        self.payloads: list[dict[str, Any]] = []
        self.last_finish_reason: str = "stop"

    @property
    def time_scale(self) -> float:
        return 1.0

    async def stream(
        self, payload: Mapping[str, Any]
    ) -> AsyncGenerator[str, None]:
        self.payloads.append(dict(payload))
        if self.fail is not None:
            raise self.fail
        for chunk in self.chunks:
            if self.delay:
                await asyncio.sleep(self.delay)
            yield chunk


class _EchoTransport:
    """Transport that answers with the user text of the received prompt."""

    def __init__(self) -> None:
        self.last_finish_reason: str = "stop"
        self.calls: int = 0

    @property
    def time_scale(self) -> float:
        return 1.0

    async def stream(
        self, payload: Mapping[str, Any]
    ) -> AsyncGenerator[str, None]:
        self.calls += 1
        prompt = str(payload.get("prompt", ""))
        user = prompt.rsplit("<|im_start|>user\n", 1)[-1]
        user = user.split("<|im_end|>", 1)[0].strip()
        for word in user.split():
            yield f"{word} "


def _agent(**overrides: Any) -> MicroAgent:
    fields: dict[str, Any] = {
        "name": "test_agent",
        "purpose": "exercise the executor",
        "system_prompt": "You are a terse test agent.",
        "max_tokens": 8,
        "timeout_sec": 5.0,
        "temperature": 0.0,
    }
    fields.update(overrides)
    return MicroAgent(**fields)


# ----------------------------------------------------------------------
# Happy path
# ----------------------------------------------------------------------
def test_run_returns_a_result() -> None:
    transport = _ScriptedTransport(["hola ", "mundo "])
    client = InferenceClient(transport=transport)

    result = _run(run_micro_agent(_agent(), "say hello", client=client))

    assert isinstance(result, MicroAgentResult)
    assert result.ok is True
    assert result.error is None
    assert result.agent_name == "test_agent"
    assert result.text == "hola mundo "
    assert result.tokens > 0
    assert result.elapsed_ms >= 0.0


def test_run_sends_the_agent_budget_and_temperature() -> None:
    transport = _ScriptedTransport(["ok "])
    client = InferenceClient(transport=transport)
    agent = _agent(max_tokens=12, temperature=0.3)

    _run(run_micro_agent(agent, "do it", client=client))

    payload = transport.payloads[-1]
    assert payload["max_tokens"] == 12
    assert payload["temperature"] == pytest.approx(0.3)
    assert "<|im_start|>system" in str(payload["prompt"])
    assert agent.system_prompt in str(payload["prompt"])


# ----------------------------------------------------------------------
# Bounds
# ----------------------------------------------------------------------
def test_run_enforces_the_token_budget() -> None:
    # One token per chunk so the stop point is exact.
    transport = _ScriptedTransport(["tok "] * 1000)
    client = InferenceClient(transport=transport)
    agent = _agent(max_tokens=8)

    result = _run(run_micro_agent(agent, "rambile", client=client))

    assert result.ok is True
    assert result.tokens == 8
    assert len(result.text.split()) == 8


def test_run_enforces_the_timeout() -> None:
    transport = _ScriptedTransport(["slow "] * 100, delay=1.0)
    client = InferenceClient(transport=transport)
    agent = _agent(timeout_sec=0.05)

    result = _run(run_micro_agent(agent, "take your time", client=client))

    assert result.ok is False
    assert result.error is not None
    assert "timed out" in result.error.lower()


# ----------------------------------------------------------------------
# Failure isolation
# ----------------------------------------------------------------------
def test_unavailable_worker_returns_an_error_result() -> None:
    transport = _ScriptedTransport([], fail=RuntimeError("connection refused"))
    client = InferenceClient(transport=transport)

    result = _run(run_micro_agent(_agent(), "anything", client=client))

    assert result.ok is False
    assert result.error is not None
    assert "connection refused" in result.error
    assert result.text == ""


def test_empty_task_returns_an_error_result_without_calling_the_worker() -> None:
    transport = _ScriptedTransport(["never "])
    client = InferenceClient(transport=transport)

    result = _run(run_micro_agent(_agent(), "   ", client=client))

    assert result.ok is False
    assert result.error is not None
    assert transport.payloads == []


# ----------------------------------------------------------------------
# Ephemerality
# ----------------------------------------------------------------------
def test_two_runs_share_no_state() -> None:
    transport = _EchoTransport()
    client = InferenceClient(transport=transport)
    agent = _agent()

    first = _run(run_micro_agent(agent, "alpha", client=client))
    second = _run(run_micro_agent(agent, "beta", client=client))

    assert first is not second
    assert "alpha" in first.text
    assert "beta" in second.text
    assert "alpha" not in second.text
    assert transport.calls == 2


def test_the_registry_is_immutable_by_construction() -> None:
    # A frozen dataclass plus a read-only lookup: callers cannot mutate the
    # shared definition of a built-in agent.
    agent = get_micro_agent("summarize")
    with pytest.raises(Exception):
        agent.max_tokens = 999  # type: ignore[misc]


# ----------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------
def test_builtin_registry_has_the_five_roles() -> None:
    assert set(BUILTIN_MICRO_AGENTS) == {
        "meditation",
        "reflection",
        "dream_association",
        "summarize",
        "classify",
    }
    for name, agent in BUILTIN_MICRO_AGENTS.items():
        assert agent.name == name
        assert agent.system_prompt.strip()
        assert agent.purpose.strip()
        # Micro means micro: tight budgets, bounded budgets.
        assert 0 < agent.max_tokens <= 256
        assert agent.timeout_sec > 0


def test_get_micro_agent_rejects_unknown_names() -> None:
    with pytest.raises(KeyError):
        get_micro_agent("does_not_exist")
