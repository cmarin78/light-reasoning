"""Incremental sanitiser that hides in-flight tool markup from the stream."""

from __future__ import annotations

import re
from typing import Final, Sequence

from .formatting import sanitize_markdown_links, strip_role_markers
from .parser import (
    DEFAULT_KNOWN_TOOLS,
    TOOL_CALL_END,
    TOOL_CALL_MARKER,
    ToolCall,
    _build_bare_tool_pattern,
    extract_balanced_json,
    parse_tool_call_block,
)

#: Longest prefix of the markers that may still be completed by the next chunk.
_TAG_PREFIXES: Final[tuple[str, ...]] = tuple(
    sorted(
        set(
            tag[:i]
            for tag in (
                TOOL_CALL_MARKER,
                TOOL_CALL_END,
                "<toolcall>",
                "</toolcall>",
                "<call>",
                "</call>",
            )
            for i in range(1, len(tag) + 1)
        ),
        key=len,
        reverse=True,
    )
)
_MARKER_PREFIXES: Final[tuple[str, ...]] = _TAG_PREFIXES

_INCOMPLETE_MD_LINK_RE: Final[re.Pattern[str]] = re.compile(
    r"\[[^\[\]\n]{1,160}\]\([^\)\n]{0,240}$"
)


class ToolCallStreamParser:
    """Incrementally extracts inline tool calls from a token stream.

    The parser forwards only the *safe* text: everything that looks like an
    in-flight tool call (either <tool_call> markup or bare tool names like
    web_search{...}) is held back until the block is complete, so the raw
    tool syntax never reaches the chat view.
    """

    def __init__(
        self,
        known_tools: Sequence[str] | None = None,
        verify_links: bool = False,
    ) -> None:
        self._buffer = ""
        self.calls: list[ToolCall] = []
        self._known_tools: tuple[str, ...] = (
            tuple(known_tools) if known_tools is not None else DEFAULT_KNOWN_TOOLS
        )
        self._tool_pattern = _build_bare_tool_pattern(self._known_tools)
        self._verify_links = verify_links

    def feed(self, chunk: str) -> str:
        """Consume a streamed chunk and return the text safe to forward."""
        if not chunk:
            return ""
        self._buffer += chunk
        out = self._drain(final=False)
        return sanitize_markdown_links(out) if (self._verify_links and out) else out

    def flush(self) -> str:
        """Finish the stream and return any remaining safe text."""
        remainder = self._drain(final=True)
        remainder += self._buffer
        self._buffer = ""
        remainder = re.sub(r"</?(?:tool_call|toolcall|call)>", "", remainder)
        remainder = strip_role_markers(remainder)
        return (
            sanitize_markdown_links(remainder)
            if (self._verify_links and remainder)
            else remainder
        )

    def _drain(self, final: bool) -> str:
        # 0. Clean standalone tags or role markers at buffer head
        while True:
            m_tag = re.match(r"^\s*</?(?:tool_call|toolcall|call)>\s*", self._buffer)
            if m_tag:
                self._buffer = self._buffer[m_tag.end():]
                continue
            m_role = re.match(r"^\s*\[(?:TOOL|OBSERVATION|ASSISTANT|USER|SYSTEM)\b[^\]]*\]\s*", self._buffer)
            if m_role:
                self._buffer = self._buffer[m_role.end():]
                continue
            break

        # 1. Standard <tool_call> marker
        index = self._buffer.find(TOOL_CALL_MARKER)
        if index >= 0:
            head = self._buffer[:index]
            rest = self._buffer[index + len(TOOL_CALL_MARKER) :]
            end = rest.find(TOOL_CALL_END)
            if end >= 0:
                call = parse_tool_call_block(rest[:end])
                if call is not None:
                    self.calls.append(call)
                self._buffer = rest[end + len(TOOL_CALL_END) :]
                return head + self._drain(final)

            if final:
                json_str, _ = extract_balanced_json(rest)
                if json_str is not None:
                    call = parse_tool_call_block(json_str)
                    if call is not None:
                        self.calls.append(call)
                self._buffer = ""
                return head

            self._buffer = TOOL_CALL_MARKER + rest
            return head

        # 2. Bare tool call (e.g. web_search{"query": ...} or {"name": "host_cli", ...})
        m = self._tool_pattern.search(self._buffer)
        if m:
            head = self._buffer[: m.start()]
            tool_start = m.start()
            tool_name = m.group("bare_name") or m.group("json_name") or m.group("fn_name")
            brace_pos = self._buffer.find("{", tool_start)
            json_str, json_end = extract_balanced_json(self._buffer[brace_pos:])
            if json_str is not None:
                end_pos = brace_pos + json_end
                if end_pos < len(self._buffer) and self._buffer[end_pos] == ")":
                    end_pos += 1
                if self._buffer[end_pos:].lstrip().startswith("```"):
                    fence_idx = self._buffer.find("```", end_pos)
                    if fence_idx >= 0:
                        end_pos = fence_idx + 3
                trailing = self._buffer[end_pos:].lstrip()
                for tag in (TOOL_CALL_END, "</toolcall>", "</call>"):
                    if trailing.startswith(tag):
                        tag_idx = self._buffer.find(tag, end_pos)
                        if tag_idx >= 0:
                            end_pos = tag_idx + len(tag)
                        break
                raw_block = self._buffer[tool_start:end_pos]
                call = parse_tool_call_block(raw_block, default_name=tool_name)
                if call is not None:
                    self.calls.append(call)
                self._buffer = self._buffer[end_pos:]
                return head + self._drain(final)

            if final:
                json_str_tol, json_end_tol = extract_balanced_json(self._buffer[brace_pos:])
                if json_str_tol is not None:
                    end_pos = brace_pos + json_end_tol
                    if self._buffer[end_pos:].lstrip().startswith("```"):
                        fence_idx = self._buffer.find("```", end_pos)
                        if fence_idx >= 0:
                            end_pos = fence_idx + 3
                    trailing = self._buffer[end_pos:].lstrip()
                    for tag in (TOOL_CALL_END, "</toolcall>", "</call>"):
                        if trailing.startswith(tag):
                            tag_idx = self._buffer.find(tag, end_pos)
                            if tag_idx >= 0:
                                end_pos = tag_idx + len(tag)
                            break
                    call = parse_tool_call_block(
                        self._buffer[tool_start:end_pos],
                        default_name=tool_name,
                    )
                    if call is not None:
                        self.calls.append(call)
                    self._buffer = self._buffer[end_pos:]
                    return head + self._drain(final)
                out = self._buffer
                self._buffer = ""
                return re.sub(r"</?(?:tool_call|toolcall|call)>", "", out)

            self._buffer = self._buffer[tool_start:]
            return head

        if final:
            out = self._buffer
            self._buffer = ""
            return re.sub(r"</?(?:tool_call|toolcall|call)>", "", out)

        # 3. Check in-flight candidate prefixes at the buffer tail
        keep = 0
        for prefix in _MARKER_PREFIXES:
            if self._buffer.endswith(prefix):
                keep = len(prefix)
                break

        if not keep:
            for t in self._known_tools:
                base_forms = (t, f"({t}", f"[{t}", f"`{t}")
                candidates: list[str] = ["(", "[", "`"]
                for form in base_forms:
                    candidates.extend(form[:i] for i in range(1, len(form) + 1))
                candidates.extend([
                    t + "(", t + " (", t + "{", t + " {", t + ":", t + ": ",
                    f"({t})", f"({t})(", f"({t}) ",
                    f"[{t}]", f"[{t}](", f"[{t}] ",
                    f"`{t}`", f"`{t}`(", f"`{t}` ",
                ])
                for cand in candidates:
                    if self._buffer.endswith(cand):
                        pos = len(self._buffer) - len(cand)
                        if pos == 0 or self._buffer[pos - 1].isspace():
                            keep = max(keep, len(cand))

        if not keep:
            m_tail = re.search(
                r"(?:^|(?<=[\s\n]))(?:```(?:json)?\s*|[A-Za-z0-9_]{1,16}[\s:]*)?(?:\{|\{\"[^\"]*\"?|\{\s*\"(?:name|tool)\"[^}]*)$",
                self._buffer,
            )
            if m_tail:
                keep = len(self._buffer) - m_tail.start()
            elif not self.calls and len(self._buffer) <= 8 and not any(c.isspace() for c in self._buffer):
                keep = len(self._buffer)

        if not keep and self._verify_links:
            m_link = _INCOMPLETE_MD_LINK_RE.search(self._buffer)
            if m_link:
                keep = len(self._buffer) - m_link.start()
            elif "[" in self._buffer:
                last_bracket = self._buffer.rfind("[")
                tail_slice = self._buffer[last_bracket:]
                if "\n" not in tail_slice and "]" not in tail_slice and len(tail_slice) <= 120:
                    keep = len(tail_slice)

        if keep:
            out = self._buffer[:-keep]
            self._buffer = self._buffer[-keep:]
            return re.sub(r"</?(?:tool_call|toolcall|call)>", "", out)

        out = self._buffer
        self._buffer = ""
        return re.sub(r"</?(?:tool_call|toolcall|call)>", "", out)
