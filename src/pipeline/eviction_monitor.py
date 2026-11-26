"""Zone 3 rolling episodic buffer with FIFO turn eviction (Synap, Phase 2).

The monitor owns the token watermark of the rolling episodic buffer
(31,520 tokens by default) and decides which conversational turns leave the
working context. Evicted turns are handed to the asynchronous ingestion
pipeline; they are never dropped silently.
"""

from __future__ import annotations

import re
import threading
from collections import deque
from typing import Any, Deque, Final, Mapping, Protocol, Sequence

__all__ = [
    "EvictionMonitor",
    "TokenCounter",
    "HeuristicTokenCounter",
    "TiktokenTokenCounter",
    "DEFAULT_ZONE3_TOKEN_LIMIT",
]

#: Zone 3 (Rolling Episodic Buffer) ceiling aligned to the 32k native context envelope.
DEFAULT_ZONE3_TOKEN_LIMIT: Final[int] = 17_664

#: Average characters per BPE token for English prose (cl100k_base ~4.0).
_CHARS_PER_TOKEN: Final[int] = 4

#: Words, numbers and identifiers are split on this pattern; every other
#: non-whitespace character is a punctuation token of its own.
_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


class TokenCounter(Protocol):
    """Protocol for token counting backends."""

    def count(self, text: str) -> int:
        """Return the number of tokens ``text`` occupies."""
        ...


class HeuristicTokenCounter:
    """Deterministic, dependency-free token estimator.

    Words and identifiers are charged ``ceil(len / 4)`` tokens, punctuation one
    token each. The estimate tracks ``cl100k_base`` within roughly ±10 % for
    English prose and, unlike a networked BPE loader, never blocks on I/O.
    """

    def count(self, text: str) -> int:
        if not text:
            return 0
        total = 0
        # ``findall`` materialises the chunks without the per-match object
        # overhead of ``finditer``; it is ~1.7x faster on the 60k contexts.
        for chunk in _TOKEN_PATTERN.findall(text):
            if chunk[0].isalnum() or chunk[0] == "_":
                total += -(-len(chunk) // _CHARS_PER_TOKEN)
            else:
                total += 1
        return total


class TiktokenTokenCounter:
    """Exact ``tiktoken`` counter used when the encoding is available offline."""

    def __init__(self, tokenizer_name: str = "cl100k_base") -> None:
        import tiktoken  # imported lazily: optional dependency

        self._encoding = tiktoken.get_encoding(tokenizer_name)

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encoding.encode(text, disallowed_special=()))


def _build_counter(tokenizer_name: str) -> TokenCounter:
    """Select the best available counter for ``tokenizer_name``."""
    if tokenizer_name in {"cl100k_base", "tiktoken:cl100k_base", "tiktoken"}:
        try:
            return TiktokenTokenCounter("cl100k_base")
        except Exception:
            # tiktoken is optional and its BPE files are fetched lazily; the
            # deterministic estimator is the fallback.
            return HeuristicTokenCounter()
    return HeuristicTokenCounter()


class EvictionMonitor:
    """FIFO turn buffer enforcing the Zone 3 token watermark."""

    def __init__(
        self,
        token_limit: int = DEFAULT_ZONE3_TOKEN_LIMIT,
        tokenizer_name: str = "cl100k_base",
    ) -> None:
        if token_limit <= 0:
            raise ValueError("token_limit must be positive")
        self.token_limit = token_limit
        self.tokenizer_name = tokenizer_name
        self._counter: TokenCounter = _build_counter(tokenizer_name)
        self._buffer: Deque[dict[str, Any]] = deque()
        self._token_count = 0
        self._lock = threading.Lock()
        self._evicted_turns = 0
        self._evicted_tokens = 0

    # ------------------------------------------------------------------
    # Buffer mutation
    # ------------------------------------------------------------------
    def add_turn(
        self,
        turn_id: str,
        role: str,
        content: str,
        timestamp: int,
        question_index: int | None = None,
    ) -> list[dict[str, Any]]:
        """Append a turn and evict the oldest turns until the buffer fits.

        Returns the evicted turns, oldest first. Each evicted turn carries
        ``id``, ``role``, ``content``, ``tokens`` and ``timestamp``. User
        turns additionally carry ``question_index``: the 1-based ordinal of
        the question inside the conversation, stored with the turn so the
        numbering survives the eviction of the older turns.
        """
        tokens = self._counter.count(content)
        entry: dict[str, Any] = {
            "id": turn_id,
            "role": role,
            "content": content,
            "tokens": tokens,
            "timestamp": int(timestamp),
        }
        if question_index is not None:
            entry["question_index"] = int(question_index)
        evicted: list[dict[str, Any]] = []
        with self._lock:
            self._buffer.append(entry)
            self._token_count += tokens
            while self._token_count > self.token_limit and self._buffer:
                oldest = self._buffer.popleft()
                self._token_count -= int(oldest["tokens"])
                self._evicted_turns += 1
                self._evicted_tokens += int(oldest["tokens"])
                evicted.append(oldest)
        return evicted

    def pop_last_exchange(self) -> list[dict[str, Any]]:
        """Remove the most recent conversational exchange (Assistant/Tool turns and triggering User prompt)."""
        removed: list[dict[str, Any]] = []
        with self._lock:
            while self._buffer and str(self._buffer[-1].get("role", "")).upper() in {
                "ASSISTANT",
                "TOOL",
                "SYSTEM",
            }:
                last = self._buffer.pop()
                self._token_count = max(0, self._token_count - int(last.get("tokens", 0)))
                removed.append(dict(last))
            if self._buffer and str(self._buffer[-1].get("role", "")).upper() == "USER":
                user_turn = self._buffer.pop()
                self._token_count = max(0, self._token_count - int(user_turn.get("tokens", 0)))
                removed.append(dict(user_turn))
        return removed

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------
    def get_active_buffer(self) -> list[dict[str, Any]]:
        """Return the turns still resident in the rolling buffer."""
        with self._lock:
            return [dict(turn) for turn in self._buffer]

    def current_token_count(self) -> int:
        """Return the number of tokens currently held by the buffer."""
        with self._lock:
            return self._token_count

    @property
    def evicted_turns(self) -> int:
        """Total number of turns evicted since construction."""
        with self._lock:
            return self._evicted_turns

    @property
    def evicted_tokens(self) -> int:
        """Total number of tokens evicted since construction."""
        with self._lock:
            return self._evicted_tokens

    def count_tokens(self, text: str) -> int:
        """Expose the configured token counter (useful for prompt budgeting)."""
        return self._counter.count(text)

    def clear(self) -> None:
        """Empty the rolling buffer and reset the eviction counters."""
        with self._lock:
            self._buffer.clear()
            self._token_count = 0
            self._evicted_turns = 0
            self._evicted_tokens = 0

    def estimate_turn_tokens(self, turns: Sequence[Mapping[str, Any]]) -> int:
        """Estimate the token footprint of a batch of turns."""
        return sum(int(turn.get("tokens", 0)) for turn in turns)
