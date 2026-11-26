"""Deterministic 60k context assembler (Synap, Phase 3).

The assembler renders the four functional zones of the working context:

===== =====================================================
Zone  Purpose
===== =====================================================
1     Immutable prefix (byte-identical across every turn).
2     Dynamically injected activation subgraph.
3     Rolling episodic buffer.
4     Current user prompt (+ reserved generation headroom).
===== =====================================================

Cache invariance is a hard requirement: Zone 1 must never change between
turns, otherwise the KV cache of the prefix is invalidated and the TTFT
budget is lost. Everything in Zone 2 is therefore rendered deterministically
(sorted by ``(hops, -score, id)``) and truncated by a fixed rule, so the same
graph state always produces the same bytes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Final, Mapping, Sequence

from pipeline.eviction_monitor import HeuristicTokenCounter, TokenCounter

__all__ = [
    "ContextAssembler",
    "ContextBudgetError",
    "ZoneBudget",
    "ZONE_MARKERS",
    "extract_zone",
    "prefix_digest",
    "render_experience_directive",
]

#: Markers delimiting the zones inside a rendered prompt.
ZONE_MARKERS: Final[dict[int, str]] = {
    1: "#<<<ZONE1_IMMUTABLE_PREFIX>>>",
    2: "#<<<ZONE2_ACTIVATED_SUBGRAPH>>>",
    3: "#<<<ZONE3_ROLLING_BUFFER>>>",
    4: "#<<<ZONE4_USER_PROMPT>>>",
}


def render_experience_directive(experience: Mapping[str, Any]) -> str:
    """Render a consolidated heuristic as a proactive grounding directive.

    The directive states what failed before, what to do instead and how much
    the engine trusts the lesson, so the model can weigh it before acting.
    """
    trigger = str(experience.get("trigger", "")).strip()
    avoid = str(experience.get("avoid", "")).strip()
    action = str(experience.get("action", "")).strip()
    lesson = str(experience.get("lesson", "")).strip()
    confidence = float(experience.get("confidence", 0.0))
    failed = avoid or trigger or "la via anterior"
    recommended = action or lesson or "la leccion aprendida"
    return (
        "[EXPERIENCIA PREVIA CONSOLIDADA: En situaciones similares anteriores, "
        f"la accion «{failed}» fallo; se recomienda «{recommended}». "
        f"Leccion: {lesson or recommended}. Confianza: {confidence:.2f}. "
        "(Aplica solo si corresponde al dominio tecnico de la consulta)]"
    )


#: Marker placed in front of every known dead end.
DEAD_END_MARKER: Final[str] = "⚠️ KNOWN DEAD-END"

#: Heading of the high-priority dead-end block inside Zone 2.
DEAD_END_HEADING: Final[str] = "### ⚠️ KNOWN DEAD-ENDS"

#: Node state of a disproven path.
DEAD_END_STATE: Final[str] = "FAILED_DEAD_END"

#: Total deterministic working-context budget aligned to the 32,768-token native
#: Qwen 2.5 window (with 768 tokens of BPE tokenization safety margin).
TOTAL_CONTEXT_TOKENS: Final[int] = 32_000

#: Conservative token overhead of the ``[ROLE] `` prefix of a buffered turn.
_TURN_OVERHEAD_TOKENS: Final[int] = 6

#: Conservative token overhead of the ``q=N`` ordinal of an indexed user turn.
#: The rendered prefix grows from ``[USER] `` (3 tokens) to ``[USER q=123] ``
#: (7 tokens), so the per-turn estimate must cover the difference.
_QUESTION_INDEX_OVERHEAD_TOKENS: Final[int] = 4

#: Legend explaining the question ordinal convention of Zone 3. It is a
#: comment line (not a role marker) so it never interferes with the role
#: detection of the buffered turns.
_QUESTION_INDEX_LEGEND: Final[str] = (
    "# q=N marks the Nth question asked by the user; assistant and tool turns "
    "are not questions."
)

#: Conservative token overhead of the zone markers and headers.
_ZONE_MARKER_TOKENS: Final[int] = 24


class ContextBudgetError(ValueError):
    """Raised when a rendered prompt exceeds the deterministic input budget."""

    def __init__(self, message: str, zones: Mapping[str, int]) -> None:
        self.zones = dict(zones)
        super().__init__(message)


@dataclass(frozen=True)
class ZoneBudget:
    """Token allocation of the four zones (32k native Q8_0 envelope)."""

    prefix_tokens: int = 2_048
    subgraph_tokens: int = 8_192
    buffer_tokens: int = 17_664
    headroom_tokens: int = 4_096

    @property
    def input_tokens(self) -> int:
        """Tokens available for the prompt itself (zones 1-3)."""
        return self.prefix_tokens + self.subgraph_tokens + self.buffer_tokens

    @property
    def total_tokens(self) -> int:
        """Total working-context budget including the generation headroom."""
        return self.input_tokens + self.headroom_tokens


def _question_index(turn: Mapping[str, Any]) -> int | None:
    """Return the question ordinal carried by a turn, or ``None``.

    Only the turns of the user carry an ordinal: the assistant turns and the
    tool observations of the ReAct loop are not questions, so they never
    consume an ordinal and never render a ``q=`` marker.
    """
    if str(turn.get("role", "USER")).upper() != "USER":
        return None
    raw = turn.get("question_index")
    if raw is None:
        return None
    try:
        index = int(raw)
    except (TypeError, ValueError):
        return None
    return index if index >= 1 else None


class ContextAssembler:
    """Renders the deterministic four-zone working context."""

    def __init__(
        self,
        prefix_tokens: int = 2_048,
        subgraph_tokens: int = 8_192,
        buffer_tokens: int = 17_664,
        headroom_tokens: int = 4_096,
        *,
        prompt_reserve_tokens: int = 2_048,
        token_counter: TokenCounter | None = None,
    ) -> None:
        if min(prefix_tokens, subgraph_tokens, buffer_tokens, headroom_tokens) < 0:
            raise ValueError("zone budgets must be non-negative")
        if prompt_reserve_tokens < 0:
            raise ValueError("prompt_reserve_tokens must be non-negative")
        self.budget = ZoneBudget(
            prefix_tokens=prefix_tokens,
            subgraph_tokens=subgraph_tokens,
            buffer_tokens=buffer_tokens,
            headroom_tokens=headroom_tokens,
        )
        self.prompt_reserve_tokens = prompt_reserve_tokens
        self._counter: TokenCounter = token_counter if token_counter is not None else HeuristicTokenCounter()
        self._prefix_cache: dict[str, tuple[str, int]] = {}

    # ------------------------------------------------------------------
    # Token accounting
    # ------------------------------------------------------------------
    def count_tokens(self, text: str) -> int:
        """Count the tokens of a text fragment."""
        return self._counter.count(text)

    # ------------------------------------------------------------------
    # Zone 1
    # ------------------------------------------------------------------
    def render_prefix(self, system_manifest: str) -> tuple[str, int]:
        """Render Zone 1 and return ``(text, tokens)``.

        The rendering is a pure function of the manifest: identical manifests
        always produce byte-identical output, which is what locks the KV
        cache. Results are memoised because the manifest never changes
        between turns.
        """
        cached = self._prefix_cache.get(system_manifest)
        if cached is not None:
            return cached
        text = "\n".join(
            [
                ZONE_MARKERS[1],
                system_manifest.rstrip("\n"),
                "#<<<END_ZONE1>>>",
                "",
            ]
        )
        tokens = self.count_tokens(text)
        self._prefix_cache[system_manifest] = (text, tokens)
        return text, tokens

    # ------------------------------------------------------------------
    # Zone 2
    # ------------------------------------------------------------------
    def sort_activated(self, activated_subgraph: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Sort the activated subgraph by ``(hops, -score, id)``.

        The ordering is total and deterministic, so the rendered Zone 2 bytes
        only depend on the graph state.
        """
        rows = [dict(row) for row in activated_subgraph]
        rows.sort(
            key=lambda row: (
                int(row.get("hops", 0)),
                -float(row.get("score", 0.0)),
                str(row.get("id", row.get("node_id", ""))),
            )
        )
        return rows

    def render_subgraph(
        self,
        activated_subgraph: Sequence[Mapping[str, Any]],
        budget_tokens: int,
        procedural_heuristics: Sequence[Mapping[str, Any]] | None = None,
        procedural_experiences: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[str, int, int]:
        """Render Zone 2; returns ``(text, tokens, omitted_rows)``.

        The zone is truncated deterministically when it exceeds the budget:
        the lowest-priority rows (the tail of the ``(hops, -score, id)``
        ordering) are dropped first. The number of retained rows is derived
        from the measured cost of a single render, so the result stays
        deterministic while costing at most two token counts.
        """
        rows = self.sort_activated(activated_subgraph)
        dead_ends = [
            row
            for row in rows
            if str(row.get("state", "")) == DEAD_END_STATE
        ]

        text = self._render_subgraph_text(
            rows, dead_ends, procedural_heuristics, procedural_experiences
        )
        tokens = self.count_tokens(text)
        omitted = 0
        if budget_tokens > 0 and tokens > budget_tokens and rows:
            overhead = self.count_tokens(
                self._render_subgraph_text(
                    [], dead_ends, procedural_heuristics, procedural_experiences
                )
            )
            per_row = max(1.0, (tokens - overhead) / len(rows))
            keep = max(0, int((budget_tokens - overhead) // per_row))
            kept = rows[:keep]
            text = self._render_subgraph_text(
                kept, dead_ends, procedural_heuristics, procedural_experiences
            )
            tokens = self.count_tokens(text)
            omitted = len(rows) - len(kept)
        return text, tokens, omitted

    def _render_subgraph_text(
        self,
        rows: Sequence[Mapping[str, Any]],
        dead_ends: Sequence[Mapping[str, Any]],
        procedural_heuristics: Sequence[Mapping[str, Any]] | None = None,
        procedural_experiences: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        lines: list[str] = [ZONE_MARKERS[2], ""]
        if procedural_experiences:
            lines.append(
                "### 🧠 CONSOLIDATED EXPERIENCE (PROCEDURAL MEMORY)"
            )
            for experience in procedural_experiences:
                lines.append(render_experience_directive(experience))
            lines.append("")
        if procedural_heuristics:
            lines.append("### 🛠️ PROCEDURAL RECIPES (LEARNED STRATEGIES & HEURISTICS)")
            active_rec = [
                r
                for r in procedural_heuristics
                if str(r.get("state", "")) != DEAD_END_STATE
                and float(r.get("reward_weight", 1.0)) >= float(r.get("penalty_weight", 0.0))
            ]
            dead_rec = [
                r
                for r in procedural_heuristics
                if str(r.get("state", "")) == DEAD_END_STATE
                or float(r.get("penalty_weight", 0.0)) > float(r.get("reward_weight", 1.0))
            ]
            for rec in active_rec:
                name = str(rec.get("name", rec.get("id", "")))
                guide = str(rec.get("guidelines", "")).strip()
                reward = float(rec.get("reward_weight", 1.0))
                lines.append(f"- [VERIFIED RECIPE] **{name}** (score {reward:.2f}): {guide}")
            for rec in dead_rec:
                name = str(rec.get("name", rec.get("id", "")))
                guide = str(rec.get("guidelines", "")).strip()
                penalty = float(rec.get("penalty_weight", 1.0))
                lines.append(f"- [⚠️ PROCEDURAL DEAD-END] **{name}** (penalty {penalty:.2f}): {guide}")
            lines.append("")

        if dead_ends:
            lines.append(DEAD_END_HEADING)
            for row in dead_ends:
                identifier = str(row.get("id", row.get("node_id", "")))
                name = str(row.get("name", identifier))
                penalty = float(row.get("penalty", row.get("penalty_weight", 0.0)))
                rationale = str(row.get("rationale", "")).strip()
                suffix = f" Reason: {rationale}" if rationale else ""
                lines.append(f"- `{identifier}` {name} — penalty {penalty:.2f}; do not revisit.{suffix}")
            lines.append("")
        lines.append("| Concept | Domain | State | Score | Hops |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in rows:
            identifier = str(row.get("id", row.get("node_id", "")))
            name = str(row.get("name", identifier))
            domain = str(row.get("domain", ""))
            state = str(row.get("state", ""))
            score = float(row.get("score", 0.0))
            hops = int(row.get("hops", 0))
            badge = f" {DEAD_END_MARKER}" if state == DEAD_END_STATE else ""
            lines.append(
                f"| `{identifier}` | {name} | {state}{badge} | {score:.3f} | {hops} |"
            )
        if not rows:
            lines.append("| _none_ | | | | |")
        lines.append("#<<<END_ZONE2>>>")
        lines.append("")
        return "\n".join(lines)

    def _fit_rows(
        self,
        rows: Sequence[Mapping[str, Any]],
        dead_ends: Sequence[Mapping[str, Any]],
        budget_tokens: int,
    ) -> list[dict[str, Any]]:
        """Return the longest prefix of ``rows`` that fits the budget."""
        kept = [dict(row) for row in rows]
        while kept:
            candidate = self._render_subgraph_text(kept, dead_ends)
            if self.count_tokens(candidate) <= budget_tokens:
                break
            kept.pop()
        return kept

    # ------------------------------------------------------------------
    # Zone 3
    # ------------------------------------------------------------------
    def render_buffer(
        self,
        episodic_turns: Sequence[Mapping[str, Any]],
        budget_tokens: int,
    ) -> tuple[str, int, int]:
        """Render Zone 3; returns ``(text, tokens, dropped_turns)``.

        The zone accounting reuses the token counts computed by the eviction
        monitor instead of re-counting the rendered text: counting 31,520
        tokens of dialogue costs ~8 ms, which alone would blow the 5 ms
        assembly budget. The per-turn overhead of the ``[ROLE] `` prefix is
        added conservatively so the estimate never under-counts.

        User turns are rendered as ``[USER q=N] …`` where ``N`` is the 1-based
        ordinal of the question inside the conversation. The ordinal is
        stored with the turn (not computed here) so it stays truthful after
        the eviction of the older turns; the assistant turns and the tool
        observations keep the plain role marker.
        """
        lines: list[str] = [ZONE_MARKERS[3], ""]
        kept: list[dict[str, Any]] = []
        used = 0
        dropped = 0
        for turn in episodic_turns:
            role = str(turn.get("role", "USER")).upper()
            content = str(turn.get("content", ""))
            turn_tokens = int(turn.get("tokens", 0)) or self.count_tokens(content)
            turn_tokens += _TURN_OVERHEAD_TOKENS
            if _question_index(turn) is not None:
                turn_tokens += _QUESTION_INDEX_OVERHEAD_TOKENS
            if budget_tokens > 0 and used + turn_tokens > budget_tokens:
                dropped += 1
                continue
            kept.append(dict(turn))
            used += turn_tokens
        indexed = any(_question_index(turn) is not None for turn in kept)
        if indexed:
            lines.append(_QUESTION_INDEX_LEGEND)
        for turn in kept:
            role = str(turn.get("role", "USER")).upper()
            content = str(turn.get("content", ""))
            index = _question_index(turn)
            if index is not None:
                lines.append(f"[{role} q={index}] {content}")
            else:
                lines.append(f"[{role}] {content}")
        if not kept:
            lines.append("[SYSTEM] (rolling buffer empty)")
        lines.append("#<<<END_ZONE3>>>")
        lines.append("")
        text = "\n".join(lines)
        tokens = used + _ZONE_MARKER_TOKENS
        if indexed:
            # The legend is a line of the zone: its newline is part of the cost.
            tokens += self.count_tokens(_QUESTION_INDEX_LEGEND + "\n")
        return text, tokens, dropped

    # ------------------------------------------------------------------
    # Zone 4
    # ------------------------------------------------------------------
    def render_prompt(self, user_prompt: str, budget_tokens: int) -> tuple[str, int]:
        """Render Zone 4; returns ``(text, tokens)``.

        The prompt is truncated deterministically when it does not fit the
        remaining input budget.
        """
        content = user_prompt
        if budget_tokens > 0:
            while content and self.count_tokens(content) > budget_tokens:
                content = content[: max(0, int(len(content) * 0.9))]
                if not content:
                    break
        text = "\n".join(
            [
                ZONE_MARKERS[4],
                content,
                "#<<<END_ZONE4>>>",
                "",
            ]
        )
        return text, self.count_tokens(text)

    # ------------------------------------------------------------------
    # Assembly
    # ------------------------------------------------------------------
    def assemble_context(
        self,
        system_manifest: str,
        activated_subgraph: list[dict[str, Any]],
        episodic_turns: list[dict[str, Any]],
        user_prompt: str,
        procedural_heuristics: Sequence[Mapping[str, Any]] | None = None,
        procedural_experiences: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        """Render the complete four-zone working context.

        The allocation is deterministic and *prompt-independent*: Zone 3 is
        capped at ``buffer_tokens - prompt_reserve_tokens`` and the user
        prompt draws from the reserved slice. Making the rolling buffer
        depend on the size of the current prompt would shift its content on
        every turn and invalidate the resident KV prefix, which is exactly
        what the cache-invariance rule forbids.
        """
        input_budget = self.budget.input_tokens
        prefix_text, prefix_tokens = self.render_prefix(system_manifest)

        reserve = min(self.prompt_reserve_tokens, max(0, input_budget - prefix_tokens))
        subgraph_budget = min(
            self.budget.subgraph_tokens,
            max(0, input_budget - prefix_tokens - reserve),
        )
        subgraph_text, subgraph_tokens, _omitted = self.render_subgraph(
            activated_subgraph,
            subgraph_budget,
            procedural_heuristics,
            procedural_experiences,
        )

        buffer_budget = min(
            max(0, self.budget.buffer_tokens - reserve),
            max(0, input_budget - prefix_tokens - subgraph_tokens - reserve),
        )
        buffer_text, _buffer_tokens, _dropped = self.render_buffer(
            episodic_turns, buffer_budget
        )

        prompt_budget = max(0, input_budget - prefix_tokens - subgraph_tokens - buffer_budget)
        prompt_text, _prompt_tokens = self.render_prompt(user_prompt, prompt_budget)

        # Place the stable chronological Zone 3 buffer BEFORE the dynamic Zone 2
        # subgraph so GPU KV prefix caching retains both Zone 1 and the rolling
        # conversation history across turns instead of re-prefilling Zone 3
        # whenever Zone 2 retrieved concepts change.
        return "\n".join([prefix_text, buffer_text, subgraph_text, prompt_text])

    # ------------------------------------------------------------------
    # Budget validation
    # ------------------------------------------------------------------
    def validate_budget(self, full_prompt: str, *, strict: bool = True) -> dict[str, int]:
        """Return the per-zone token accounting of a rendered prompt.

        Raises :class:`ContextBudgetError` when the prompt exceeds the
        deterministic input budget (52,000 tokens by default).
        """
        zones: dict[str, int] = {}
        for index in (1, 2, 3, 4):
            body = extract_zone(full_prompt, index)
            zones[f"zone{index}_tokens"] = self.count_tokens(body)
        total = sum(zones.values())
        zones["total_tokens"] = total
        zones["input_budget_tokens"] = self.budget.input_tokens
        zones["generation_headroom_tokens"] = self.budget.headroom_tokens
        zones["total_budget_tokens"] = self.budget.total_tokens
        zones["within_budget"] = 1 if total <= self.budget.input_tokens else 0
        if strict and total > self.budget.input_tokens:
            raise ContextBudgetError(
                f"context of {total} tokens exceeds the input budget of "
                f"{self.budget.input_tokens} tokens: {zones}",
                zones,
            )
        return zones


def extract_zone(prompt: str, zone: int) -> str:
    """Return the body of a zone (including its markers) of a rendered prompt."""
    if zone not in ZONE_MARKERS:
        raise ValueError(f"unknown zone: {zone}")
    start_marker = ZONE_MARKERS[zone]
    end_marker = f"#<<<END_ZONE{zone}>>>"
    start = prompt.find(start_marker)
    if start < 0:
        return ""
    end = prompt.find(end_marker, start)
    if end < 0:
        return prompt[start:]
    return prompt[start : end + len(end_marker)]


def prefix_digest(prompt: str) -> str:
    """Return the SHA256 digest of the immutable prefix of a rendered prompt.

    Two prompts share their KV cache prefix exactly when their digests
    match, which is what the inference client reports as ``prefix_cached``.
    """
    return hashlib.sha256(extract_zone(prompt, 1).encode("utf-8")).hexdigest()
