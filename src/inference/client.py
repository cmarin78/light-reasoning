"""Streaming inference client and telemetry (Synap, Phase 3).

Talks to the local ``llama-server`` over its OpenAI-compatible streaming
endpoint and measures the metrics that drive the UX service level
agreements:

* **TTFT** (time to first token) — the decisive metric of the cached-prefix
  path; the budget is < 800 ms.
* **generation throughput** — 30-45 tokens/s on the RTX 4060 Ti.
* **prefix cache state** — whether the immutable Zone 1 prefix was byte
  identical to the previous request (and therefore reused the resident KV
  cache).

An offline simulator implements the same transport interface so the telemetry
pipeline and the SLA gates can be validated without a GPU.
"""

from __future__ import annotations

from inference.config import GPU_MASTER_URL
import asyncio
import json
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Final, Mapping, Protocol, Sequence

from pipeline.eviction_monitor import HeuristicTokenCounter, TokenCounter

from .context_assembler import prefix_digest

__all__ = [
    "InferenceClient",
    "InferenceMetrics",
    "CompletionTransport",
    "LlamaServerTransport",
    "SimulatedTransport",
    "format_chatml_prompt",
]


def format_chatml_prompt(prompt: str) -> str:
    """Format a 4-zone Synap prompt into ChatML for instruct models.

    Zones 1-3 form the immutable/associative system context, and Zone 4
    supplies the user turn followed by the assistant generation preamble.
    """
    if "<|im_start|>" in prompt:
        return prompt
    if "#<<<ZONE4_USER_PROMPT>>>" in prompt:
        parts = prompt.split("#<<<ZONE4_USER_PROMPT>>>", 1)
        system_content = parts[0].strip()
        user_content = parts[1].replace("#<<<END_ZONE4>>>", "").strip()
        return (
            f"<|im_start|>system\n{system_content}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    return prompt


@dataclass(frozen=True)
class InferenceMetrics:
    """Telemetry of a single completion."""

    ttft_ms: float
    tokens_per_sec: float
    total_tokens: int
    prefix_cached: bool
    finish_reason: str = "stop"


class CompletionTransport(Protocol):
    """Transport delivering the streamed completion chunks."""

    @property
    def time_scale(self) -> float:
        """Factor applied to the modelled durations of the transport."""
        ...
    def stream(self, payload: Mapping[str, Any]) -> AsyncGenerator[str, None]:
        """Yield the completion chunks of ``payload``."""
        ...


class LlamaServerTransport:
    """HTTP transport against ``llama-server``'s streaming endpoint."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        endpoint: str = "/v1/completions",
        timeout_sec: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.endpoint = endpoint
        self.timeout_sec = timeout_sec
        self.last_finish_reason: str = "stop"
        self.last_tool_calls: list[dict[str, Any]] = []

    @property
    def time_scale(self) -> float:
        return 1.0

    async def stream(self, payload: Mapping[str, Any]) -> AsyncGenerator[str, None]:
        """Yield the streamed chunks of the completion request."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | Exception | None] = asyncio.Queue()

        def _pump() -> None:
            try:
                for chunk in self._iter_sse(payload):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except Exception as error:  # noqa: BLE001 - forwarded to the caller
                loop.call_soon_threadsafe(queue.put_nowait, error)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        worker = threading.Thread(target=_pump, name="llama-sse-reader", daemon=True)
        worker.start()
        while True:
            item = await queue.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    def _iter_sse(self, payload: Mapping[str, Any]) -> Any:
        """Read the server-sent events of a completion request."""
        request = urllib.request.Request(
            f"{self.base_url}{self.endpoint}",
            data=json.dumps(dict(payload)).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
            method="POST",
        )
        try:
            response = urllib.request.urlopen(request, timeout=self.timeout_sec)
        except urllib.error.URLError as error:
            raise RuntimeError(f"llama-server request failed: {error}") from error
        with response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    return
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                finish_reason = _extract_finish_reason(event)
                if finish_reason:
                    self.last_finish_reason = finish_reason
                tool_calls = _extract_tool_calls(event)
                if tool_calls:
                    self.last_tool_calls.extend(tool_calls)
                text = _extract_text(event)
                if text:
                    yield text


#: Role markers of a buffered turn. The user turns may carry the question
#: ordinal (``[USER q=3]``), so the marker is matched with its optional
#: attributes instead of a literal prefix.
_ROLE_MARKER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^\[(?P<role>TOOL|OBSERVATION|ASSISTANT|USER|SYSTEM)\b[^\]]*\]\s"
)


def _extract_text(event: Mapping[str, Any]) -> str:
    """Extract the text delta of a streamed event."""
    choices = event.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            text = first.get("text")
            if isinstance(text, str):
                return text
            message = first.get("message")
            if isinstance(message, Mapping):
                content = message.get("content")
                if isinstance(content, str):
                    return content
    return ""


def _last_turn_is_tool_observation(prompt: str) -> bool:
    """Return True when the most recent buffered turn in Zone 3 is a tool observation."""
    end_z3 = prompt.find("#<<<END_ZONE3>>>")
    if end_z3 >= 0:
        start_z3 = prompt.find("#<<<ZONE3_ROLLING_BUFFER>>>")
        z3_slice = prompt[start_z3 if start_z3 >= 0 else 0 : end_z3]
        last_role = ""
        for line in z3_slice.splitlines():
            match = _ROLE_MARKER_PATTERN.match(line)
            if match is not None:
                last_role = match.group("role")
        return last_role == "TOOL"
    return "[OBSERVATION]" in prompt


def _inject_tool_catalog(prompt: str, tools: Sequence[Mapping[str, Any]]) -> str:
    """Advertise the available tools inside the prompt.

    The raw ``/v1/completions`` endpoint ignores the OpenAI ``tools`` field,
    so the catalogue is injected into the system section of the ChatML
    prompt. The block is constant for a given tool set, so the cached prefix
    stays stable across turns, while a lightweight recency anchor at the end
    of Zone 4 prevents long Zone 3 dialogue history from drowning out tool use.
    """
    if not tools:
        return prompt
    lines: list[str] = []
    for tool in tools:
        function = tool.get("function") if isinstance(tool, Mapping) else None
        if not isinstance(function, Mapping):
            continue
        name = str(function.get("name") or "")
        if not name:
            continue
        description = str(function.get("description") or "").strip()
        parameters = function.get("parameters")
        lines.append(
            f"- {name}: {description} | arguments: "
            + json.dumps(parameters, default=str, separators=(",", ":"))
            if isinstance(parameters, Mapping)
            else f"- {name}: {description}"
        )
    if not lines:
        return prompt

    tool_names = set()
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, Mapping) else None
        if isinstance(fn, Mapping) and fn.get("name"):
            tool_names.add(str(fn["name"]).strip())

    write_tool = next(
        (n for n in ("write_file", "workspace_write", "file_write") if n in tool_names),
        None,
    )
    exec_tool = next(
        (n for n in ("terminal", "workspace_exec", "bash", "execute_code") if n in tool_names),
        None,
    )
    search_tool = next(
        (n for n in ("web_search", "search", "google_search") if n in tool_names),
        None,
    )

    guidelines: list[str] = []
    if search_tool:
        guidelines.append(
            f"MANDATORY GROUNDING RULE: Whenever the user asks about a software project, open-source alternative, "
            f"documentation, repository, or installation/deployment steps (including follow-up questions like "
            f"'y acerca de X?', 'que alternativas hay?', or 'como puedo hacer una prueba de concepto de X?') "
            f"and its verified URLs or commands are NOT already present in an [OBSERVATION] in this conversation, "
            f"you MUST call `{search_tool}` FIRST before answering. NEVER guess URLs, GitHub orgs/repos, Docker images, "
            f"or CLI commands from memory, and NEVER list plain-text bullet items under 'enlaces' without a verified URL."
        )

    action_rules: list[str] = []
    if write_tool:
        action_rules.append(
            f"1. You MUST invoke `{write_tool}` to write the files to disk. NEVER print code in text and pretend you saved it."
        )
    if exec_tool:
        action_rules.append(
            f"2. You MUST invoke `{exec_tool}` (or sandbox) to execute and verify the code/tests. NEVER claim you tested in sandbox without a real tool [OBSERVATION]."
        )
    if action_rules:
        guidelines.append(
            "WORKSPACE ACTION RULE: Whenever the user asks to create, modify, write, test, or execute code or "
            "files in a local directory or workspace (e.g. 'escribi aca', 'guarda en el directorio', 'testea tu codigo'):\n"
            + "\n".join(action_rules)
        )

    guidelines.append(
        "For general knowledge, mathematics, physical laws, or encyclopedic definitions "
        "(such as algebra, Maxwell equations, gradient vector, biological terms), answer directly "
        "from internal knowledge without calling tools, unless the user explicitly requests live data, URLs, or web searching."
    )

    block = (
        "\n[AVAILABLE TOOLS]\n"
        + "\n".join(lines)
        + "\nWhen you need to call a tool, you MUST emit immediately:\n"
        '<tool_call>{"name": "<tool_name>", "arguments": <json_object>}</tool_call>\n'
        "CRITICAL: Always wrap tool calls inside <tool_call>...</tool_call> tags. "
        "Do NOT emit raw tool names like web_search{...}. "
        "Do not describe or talk about calling the tool. Directly emit the <tool_call> block.\n"
        + "\n".join(guidelines)
        + "\n"
    )
    system_marker = "<|im_start|>system\n"
    if system_marker in prompt:
        # The catalogue closes the system section instead of opening it: Zone 1
        # stays the byte-identical head of the prompt, so a change of tool set
        # only invalidates the tail of the KV prefix instead of all of it.
        start = prompt.index(system_marker) + len(system_marker)
        end = prompt.find("<|im_end|>", start)
        if end < 0:
            end = len(prompt)
        injected = prompt[:end] + block + prompt[end:]
    else:
        injected = block + prompt

    assistant_tail = "<|im_end|>\n<|im_start|>assistant\n"
    if assistant_tail in injected:
        if _last_turn_is_tool_observation(injected):
            recency_reminder = (
                "\n\n[SYNTHESIS REMINDER: Base your answer on the [OBSERVATION] above. "
                "When listing links, ONLY use exact `[Title](URL)` markdown links whose URL "
                "is verified in `[OBSERVATION]`. Never invent URLs, repositories, or "
                "unverified package/CLI registries.]"
            )
        else:
            recency_parts: list[str] = []
            if write_tool or exec_tool:
                target_name = write_tool or exec_tool
                recency_parts.append(
                    f"If this turn asks to write, save, or test code in a workspace, you MUST emit `<tool_call>{{\"name\": \"{target_name}\", ...}}</tool_call>` FIRST."
                )
            if search_tool:
                recency_parts.append(
                    f"If it asks for online software/docs/links, emit `<tool_call>{{\"name\": \"{search_tool}\", ...}}</tool_call>`."
                )
            recency_parts.append(
                "For general science, mathematics, or conceptual definitions, answer directly without tools."
            )
            recency_reminder = (
                "\n\n[TOOL GROUNDING REMINDER: Active tools are available. "
                + " ".join(recency_parts)
                + "]"
            )
        idx = injected.rfind(assistant_tail)
        injected = injected[:idx] + recency_reminder + injected[idx:]

    return injected


def _extract_tool_calls(event: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract the OpenAI standard ``tool_calls`` of a streamed event."""
    calls: list[dict[str, Any]] = []
    choices = event.get("choices")
    if not isinstance(choices, list):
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
        if not isinstance(raw_calls, list):
            continue
        for raw_call in raw_calls:
            if not isinstance(raw_call, Mapping):
                continue
            function = raw_call.get("function")
            if not isinstance(function, Mapping):
                continue
            name = str(function.get("name") or "")
            if not name:
                continue
            calls.append(
                {
                    "name": name,
                    "arguments": function.get("arguments"),
                }
            )
    return calls


def _extract_finish_reason(event: Mapping[str, Any]) -> str:
    """Extract the finish reason of a streamed event (empty when absent)."""
    choices = event.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            reason = first.get("finish_reason")
            if isinstance(reason, str) and reason:
                return reason
    return ""


class SimulatedTransport:
    """Offline transport modelling the RTX 4060 Ti inference envelope.

    The prefill model mirrors the hardware telemetry: ~2,200 tokens/s for an
    uncached prefix and a ~45 ms pointer advance for a cached one. Generation
    runs at the configured token rate. ``time_scale`` compresses the wall
    clock (the modelled durations are reported unchanged).
    """

    def __init__(
        self,
        *,
        prefill_tokens_per_sec: float = 2200.0,
        cached_overhead_ms: float = 45.0,
        generation_tokens_per_sec: float = 38.0,
        time_scale: float = 0.01,
        chars_per_token: float = 4.0,
        unbounded_tokens: int = 512,
    ) -> None:
        if prefill_tokens_per_sec <= 0 or generation_tokens_per_sec <= 0:
            raise ValueError("throughput values must be positive")
        if time_scale <= 0:
            raise ValueError("time_scale must be positive")
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        if unbounded_tokens <= 0:
            raise ValueError("unbounded_tokens must be positive")
        self.prefill_tokens_per_sec = prefill_tokens_per_sec
        self.cached_overhead_ms = cached_overhead_ms
        self.generation_tokens_per_sec = generation_tokens_per_sec
        self.chars_per_token = chars_per_token
        self.unbounded_tokens = unbounded_tokens
        self._time_scale = time_scale
        self._previous_prompt: str | None = None
        self.last_finish_reason: str = "stop"

    @property
    def time_scale(self) -> float:
        return self._time_scale

    async def stream(self, payload: Mapping[str, Any]) -> AsyncGenerator[str, None]:
        prompt = str(payload.get("prompt", ""))
        max_tokens = int(payload.get("max_tokens", 256))
        # A character ratio keeps the model cheap: tokenising a 55 kB prompt
        # would cost more than the simulated prefill itself and would pollute
        # the TTFT measurement.
        prompt_tokens = self._estimate_tokens(prompt)
        new_tokens = self._new_token_count(prompt, prompt_tokens)
        prefill_ms = (
            self.cached_overhead_ms + (new_tokens / self.prefill_tokens_per_sec) * 1000.0
            if self._previous_prompt is not None and self._is_prefix_cached(prompt)
            else (prompt_tokens / self.prefill_tokens_per_sec) * 1000.0
        )
        self._previous_prompt = prompt
        await asyncio.sleep(prefill_ms / 1000.0 * self._time_scale)
        per_token = (1.0 / self.generation_tokens_per_sec) * self._time_scale
        # A negative budget means "unbounded": the simulator generates until
        # its simulated end-of-sequence, bounded by ``unbounded_tokens``.
        unbounded = max_tokens <= 0
        budget = self.unbounded_tokens if unbounded else max_tokens
        # The scripted answer is shorter than a large budget, so the
        # simulation ends on the end-of-sequence token rather than on the cap.
        generated = min(budget, self.unbounded_tokens)
        started = time.perf_counter()
        for index in range(generated):
            # Deadline pacing keeps the cumulative drift at one timer
            # granularity instead of accumulating over the whole stream.
            target = started + (index + 1) * per_token
            delay = target - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            # Four-character unique words keep the token counter (and
            # therefore the reported throughput) aligned with one chunk per
            # token, and avoid tripping a repetition detector.
            yield f"t{index:03x} "
        # Unbounded generation ends on the end-of-sequence token; a capped
        # generation ends on the token limit only when the cap was reached.
        if unbounded:
            self.last_finish_reason = "stop"
        else:
            self.last_finish_reason = "length" if generated >= budget else "stop"

    def _is_prefix_cached(self, prompt: str) -> bool:
        previous = self._previous_prompt
        if not previous:
            return False
        return _common_prefix_length(previous, prompt) > 0

    def _new_token_count(self, prompt: str, prompt_tokens: int) -> int:
        previous = self._previous_prompt
        if not previous:
            return prompt_tokens
        shared = _common_prefix_length(previous, prompt)
        return max(0, prompt_tokens - self._estimate_tokens(previous[:shared]))

    def _estimate_tokens(self, text: str) -> int:
        """Estimate the token count of a text from its character length."""
        return max(1, int(len(text) / self.chars_per_token))


def _common_prefix_length(left: str, right: str) -> int:
    """Return the length of the common prefix of two strings.

    The comparison is done in blocks so the scan runs at C speed; a
    character-by-character loop over a 55 kB prompt would cost more than the
    prefill it is supposed to model.
    """
    limit = min(len(left), len(right))
    if limit == 0:
        return 0
    block = 4096
    start = 0
    while start < limit:
        end = min(start + block, limit)
        if left[start:end] != right[start:end]:
            low, high = 0, end - start
            while low < high:
                middle = (low + high + 1) // 2
                if left[start : start + middle] == right[start : start + middle]:
                    low = middle
                else:
                    high = middle - 1
            return start + low
        start = end
    return limit


class InferenceClient:
    """Streaming client for the local inference server."""

    def __init__(
        self,
        base_url: str = GPU_MASTER_URL,
        *,
        timeout_sec: float = 300.0,
        model: str | None = None,
        transport: CompletionTransport | None = None,
        token_counter: TokenCounter | None = None,
        endpoint: str = "/v1/completions",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.model = model
        self._transport: CompletionTransport = (
            transport
            if transport is not None
            else LlamaServerTransport(
                self.base_url, endpoint=endpoint, timeout_sec=timeout_sec
            )
        )
        self._counter: TokenCounter = (
            token_counter if token_counter is not None else HeuristicTokenCounter()
        )
        self._last_metrics: InferenceMetrics | None = None
        self._last_prefix_digest: str | None = None

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    @property
    def last_metrics(self) -> InferenceMetrics | None:
        """Metrics of the most recent completed stream."""
        return self._last_metrics

    @property
    def transport(self) -> CompletionTransport:
        """The transport in use (real server or simulator)."""
        return self._transport

    @property
    def last_tool_calls(self) -> list[dict[str, Any]]:
        """Tool calls requested by the model during the last stream."""
        return list(getattr(self._transport, "last_tool_calls", []) or [])

    # ------------------------------------------------------------------
    # Completion
    # ------------------------------------------------------------------
    async def stream_completion(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream a completion, yielding the text chunks as they arrive.

        ``max_tokens`` may be negative (or ``-1``) to request an unbounded
        generation: the server then stops on the model's end-of-sequence token
        instead of a token budget.

        The telemetry of the stream is stored in :attr:`last_metrics` once
        the stream completes.
        """
        if max_tokens == 0:
            raise ValueError("max_tokens must be positive or negative (unbounded)")
        payload: dict[str, Any] = {
            "prompt": _inject_tool_catalog(format_chatml_prompt(prompt), tools or []),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "cache_prompt": True,
            "stop": [
                "<|im_end|>",
                "\n[TOOL]",
                "\n[OBSERVATION]",
                "\n[USER]",
                "\n[ASSISTANT]",
                "\n[SYSTEM]",
            ],
        }
        if self.model:
            payload["model"] = self.model
        if tools:
            payload["tools"] = list(tools)

        digest = prefix_digest(prompt)
        prefix_cached = (
            self._last_prefix_digest is not None and digest == self._last_prefix_digest
        )
        self._last_prefix_digest = digest

        started = time.perf_counter()
        first_token_at: float | None = None
        produced: list[str] = []
        async for chunk in self._transport.stream(payload):
            now = time.perf_counter()
            if first_token_at is None:
                first_token_at = now
            produced.append(chunk)
            yield chunk
        ended = time.perf_counter()

        text = "".join(produced)
        total_tokens = self._counter.count(text)
        scale = max(getattr(self._transport, "time_scale", 1.0), 1e-9)
        ttft_ms = ((first_token_at or ended) - started) * 1000.0 / scale
        generation_seconds = max((ended - (first_token_at or ended)) / scale, 1e-9)
        tokens_per_sec = total_tokens / generation_seconds
        self._last_metrics = InferenceMetrics(
            ttft_ms=ttft_ms,
            tokens_per_sec=tokens_per_sec,
            total_tokens=total_tokens,
            prefix_cached=prefix_cached,
            finish_reason=str(getattr(self._transport, "last_finish_reason", "stop") or "stop"),
        )

    async def complete(
        self,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> tuple[str, InferenceMetrics]:
        """Consume a full completion and return ``(text, metrics)``."""
        chunks: list[str] = []
        async for chunk in self.stream_completion(
            prompt, max_tokens=max_tokens, temperature=temperature
        ):
            chunks.append(chunk)
        metrics = self._last_metrics
        if metrics is None:  # pragma: no cover - empty stream still records metrics
            metrics = InferenceMetrics(
                ttft_ms=0.0, tokens_per_sec=0.0, total_tokens=0, prefix_cached=False
            )
        return "".join(chunks), metrics


#: SLA gates of the architecture document.
WARM_TTFT_BUDGET_MS: Final[float] = 800.0
GENERATION_RATE_FLOOR: Final[float] = 30.0
GENERATION_RATE_CEILING: Final[float] = 45.0
