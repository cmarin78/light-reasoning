"""Ephemeral, task-scoped micro-agents.

A micro-agent is a tiny bounded worker: a tight system prompt, a small token
budget and a short timeout, served by the CPU worker pool. It exists for one
call and leaves nothing behind: :func:`run_micro_agent` writes to no graph, no
WAL and no memory store, and returns only the generated text inside a
:class:`MicroAgentResult`. The caller decides whether that result is worth
keeping.

The executor rides the existing :class:`inference.client.InferenceClient`, so
it shares the project's HTTP transport and can be exercised offline with an
injected transport. Failures never escape to the caller: an unreachable or
slow worker becomes an error result, not an exception.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Mapping

from inference.client import InferenceClient
from inference.config import CPU_WORKER_URL, WORKER_MODEL
from pipeline.eviction_monitor import HeuristicTokenCounter

__all__ = [
    "BUILTIN_MICRO_AGENTS",
    "MicroAgent",
    "MicroAgentResult",
    "get_micro_agent",
    "run_micro_agent",
]

#: Upper bound of the built-in budgets: a micro-agent is a few hundred tokens,
#: never a full reasoning turn.
MAX_MICRO_TOKENS: Final[int] = 256


@dataclass(frozen=True)
class MicroAgent:
    """An ephemeral worker definition: prompt, budget and deadline.

    The dataclass is frozen so the shared built-in definitions cannot be
    mutated by a caller; a custom agent is a new instance, not an edit.
    """

    name: str
    purpose: str
    system_prompt: str
    max_tokens: int = 128
    timeout_sec: float = 20.0
    temperature: float = 0.2

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("a micro-agent needs a non-empty name")
        if not self.system_prompt.strip():
            raise ValueError(f"micro-agent {self.name!r} needs a system prompt")
        if self.max_tokens <= 0:
            raise ValueError(f"micro-agent {self.name!r} needs max_tokens > 0")
        if self.timeout_sec <= 0:
            raise ValueError(f"micro-agent {self.name!r} needs timeout_sec > 0")
        if self.temperature < 0:
            raise ValueError(f"micro-agent {self.name!r} needs temperature >= 0")


@dataclass(frozen=True)
class MicroAgentResult:
    """The single-shot outcome of a micro-agent call.

    ``ok`` is false for every failure (timeout, unreachable worker, empty
    answer); ``error`` then carries the reason. Nothing here is persisted.
    """

    agent_name: str
    ok: bool
    text: str = ""
    error: str | None = None
    finish_reason: str = "stop"
    tokens: int = 0
    elapsed_ms: float = 0.0


def _agent(
    name: str,
    purpose: str,
    system_prompt: str,
    *,
    max_tokens: int,
    temperature: float,
    timeout_sec: float = 20.0,
) -> MicroAgent:
    """Build one built-in definition with a validated budget."""
    return MicroAgent(
        name=name,
        purpose=purpose,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        timeout_sec=timeout_sec,
        temperature=temperature,
    )


#: The built-in micro-agents. Read-only: a caller that wants a variant builds
#: its own :class:`MicroAgent` instead of editing these.
BUILTIN_MICRO_AGENTS: Final[Mapping[str, MicroAgent]] = MappingProxyType(
    {
        "meditation": _agent(
            "meditation",
            "A brief attentional reset before a reasoning turn.",
            "You are a meditation micro-agent. In two short sentences, state one "
            "thing to notice and one thing to release before the next reasoning "
            "step. No lists, no preamble, no greeting.",
            max_tokens=96,
            temperature=0.4,
        ),
        "reflection": _agent(
            "reflection",
            "A compact self-critique of a fragment of work.",
            "You are a reflection micro-agent. Given a fragment of work, name the "
            "key assumption, one risk and one concrete next check. At most three "
            "sentences; no restating of the input.",
            max_tokens=160,
            temperature=0.3,
        ),
        "dream_association": _agent(
            "dream_association",
            "Free association between fragments during idle time.",
            "You are a dream-association micro-agent. Connect the given fragments "
            "into one unexpected but defensible association. Return one sentence, "
            "then the single concept that bridges them. Do not summarize.",
            max_tokens=120,
            temperature=0.8,
        ),
        "summarize": _agent(
            "summarize",
            "High-density compression that keeps names, numbers and causes.",
            "You are a summarization micro-agent. Compress the input to its "
            "essential claim in at most three sentences, preserving names, "
            "numbers and causal links. Drop examples, hedging and filler.",
            max_tokens=160,
            temperature=0.2,
        ),
        "classify": _agent(
            "classify",
            "One-label classification against a task-supplied taxonomy.",
            "You are a classification micro-agent. Answer with exactly one "
            "lowercase label from the taxonomy given in the task, and nothing "
            "else. If no label fits, answer 'unknown'.",
            max_tokens=24,
            temperature=0.0,
        ),
    }
)


def get_micro_agent(name: str) -> MicroAgent:
    """Return a built-in micro-agent by name.

    Raises:
        KeyError: when ``name`` is not one of the built-ins.
    """
    key = (name or "").strip().lower()
    try:
        return BUILTIN_MICRO_AGENTS[key]
    except KeyError:
        known = ", ".join(sorted(BUILTIN_MICRO_AGENTS))
        raise KeyError(f"unknown micro-agent {name!r}; known agents are: {known}") from None


def _build_prompt(agent: MicroAgent, task: str) -> str:
    """Wrap the agent's system prompt and the task in ChatML."""
    return (
        "<|im_start|>system\n"
        f"{agent.system_prompt.strip()}\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{task}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


async def _consume_bounded(
    client: InferenceClient,
    prompt: str,
    agent: MicroAgent,
    counter: HeuristicTokenCounter,
) -> tuple[str, int, bool]:
    """Consume a completion, stopping once the token budget is spent.

    Returns ``(text, tokens, hit_budget)``. The stop is enforced locally as
    well as requested from the server, so a worker that ignores ``max_tokens``
    still cannot return unbounded text.
    """
    chunks: list[str] = []
    tokens = 0
    async for chunk in client.stream_completion(
        prompt, max_tokens=agent.max_tokens, temperature=agent.temperature
    ):
        chunks.append(chunk)
        tokens = counter.count("".join(chunks))
        if tokens >= agent.max_tokens:
            return "".join(chunks), tokens, True
    return "".join(chunks), tokens, False


async def run_micro_agent(
    agent: MicroAgent,
    task: str,
    *,
    client: InferenceClient | None = None,
) -> MicroAgentResult:
    """Run ``agent`` once on ``task`` and return its bounded result.

    The call is ephemeral: it holds no state between invocations and writes
    nothing anywhere. It never raises into the caller -- a timeout, an
    unreachable worker or a malformed answer comes back as an error result.

    ``client`` is injectable so tests can drive a scripted transport; by
    default the executor targets the CPU worker pool.
    """
    clean_task = (task or "").strip()
    if not clean_task:
        return MicroAgentResult(
            agent_name=agent.name,
            ok=False,
            error="task must be a non-empty string describing the work",
        )

    inference = client or InferenceClient(
        base_url=CPU_WORKER_URL,
        model=WORKER_MODEL,
        timeout_sec=agent.timeout_sec,
    )
    prompt = _build_prompt(agent, clean_task)
    counter = HeuristicTokenCounter()
    started = time.perf_counter()

    def _elapsed() -> float:
        return round((time.perf_counter() - started) * 1000.0, 2)

    try:
        text, tokens, hit_budget = await asyncio.wait_for(
            _consume_bounded(inference, prompt, agent, counter),
            timeout=agent.timeout_sec,
        )
    except TimeoutError:
        return MicroAgentResult(
            agent_name=agent.name,
            ok=False,
            error=f"micro-agent {agent.name!r} timed out after {agent.timeout_sec:g}s",
            elapsed_ms=_elapsed(),
        )
    except Exception as exc:  # noqa: BLE001 - a failed micro-agent must not crash the loop
        return MicroAgentResult(
            agent_name=agent.name,
            ok=False,
            error=f"micro-agent {agent.name!r} failed: {type(exc).__name__}: {exc}",
            elapsed_ms=_elapsed(),
        )

    if not text.strip():
        return MicroAgentResult(
            agent_name=agent.name,
            ok=False,
            text=text,
            error="the CPU worker returned an empty result",
            tokens=tokens,
            elapsed_ms=_elapsed(),
        )

    finish_reason = (
        "length"
        if hit_budget
        else str(getattr(inference.transport, "last_finish_reason", "stop") or "stop")
    )
    return MicroAgentResult(
        agent_name=agent.name,
        ok=True,
        text=text,
        finish_reason=finish_reason,
        tokens=tokens,
        elapsed_ms=_elapsed(),
    )
