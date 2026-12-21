"""ReAct (reason + act) tool-calling support for the Synap gateway.

Two tool-call dialects are supported:

* the Qwen/Llama inline format emitted by the local GGUF models::

      <tool_call>{"name": "web_search", "arguments": {"query": "kuzu"}}</tool_call>

* the OpenAI standard ``choices[].delta.tool_calls`` array.

The module owns the parsing, the stream sanitiser (so the raw tool markup
never reaches the user interface) and the observation formatting; the
gateway drives the iterative loop.

The implementation lives in :mod:`gateway.react_core` and is re-exported here
so every existing import path keeps resolving.
"""

from __future__ import annotations

from inference.prompt_fragments import (
    WEB_SEARCH_EMPTY_GUIDANCE as WEB_SEARCH_EMPTY_GUIDANCE,
    WEB_SEARCH_EVIDENCE_GUIDANCE as WEB_SEARCH_EVIDENCE_GUIDANCE,
)
from reasoning.mcts_planner import (
    BRANCH_FAILURE_THRESHOLD as BRANCH_FAILURE_THRESHOLD,
    should_branch as should_branch,
)

from .react_core.exploration import (
    DEEP_THINK_DIRECTIVE as DEEP_THINK_DIRECTIVE,
    DEEP_THINK_DIRECTIVES as DEEP_THINK_DIRECTIVES,
    MAX_TOOL_ITERATIONS as MAX_TOOL_ITERATIONS,
    MAX_TOOL_ITERATIONS_CEILING as MAX_TOOL_ITERATIONS_CEILING,
    detect_deep_exploration as detect_deep_exploration,
    resolve_max_tool_iterations as resolve_max_tool_iterations,
    run_deep_exploration as run_deep_exploration,
    strip_deep_directive as strip_deep_directive,
)
from .react_core.formatting import (
    WEB_SEARCH_NO_REPEAT_GUIDANCE as WEB_SEARCH_NO_REPEAT_GUIDANCE,
    WEB_SEARCH_SYNTHESIS_CONTRACT as WEB_SEARCH_SYNTHESIS_CONTRACT,
    _MD_LINK_RE as _MD_LINK_RE,
    _SHARED_HOST_PLATFORMS as _SHARED_HOST_PLATFORMS,
    format_observation as format_observation,
    sanitize_markdown_links as sanitize_markdown_links,
    strip_role_markers as strip_role_markers,
    strip_tool_calls as strip_tool_calls,
    tool_event_result as tool_event_result,
    tool_event_start as tool_event_start,
)
from .react_core.parser import (
    DEFAULT_KNOWN_TOOLS as DEFAULT_KNOWN_TOOLS,
    TOOL_CALL_END as TOOL_CALL_END,
    TOOL_CALL_MARKER as TOOL_CALL_MARKER,
    ToolCall as ToolCall,
    _build_bare_tool_pattern as _build_bare_tool_pattern,
    _call_id as _call_id,
    _loads_arguments as _loads_arguments,
    _scan_bare_tool_calls as _scan_bare_tool_calls,
    extract_balanced_json as extract_balanced_json,
    parse_openai_tool_calls as parse_openai_tool_calls,
    parse_tool_call_block as parse_tool_call_block,
    parse_tool_calls as parse_tool_calls,
)
from .react_core.stream_parser import (
    ToolCallStreamParser as ToolCallStreamParser,
    _INCOMPLETE_MD_LINK_RE as _INCOMPLETE_MD_LINK_RE,
    _MARKER_PREFIXES as _MARKER_PREFIXES,
    _TAG_PREFIXES as _TAG_PREFIXES,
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
