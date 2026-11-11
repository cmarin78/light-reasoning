"""Synap command line interface: interactive REPL and command suite."""

from .chat_session import (
    SYSTEM_MANIFEST,
    ChatSession,
    LocalHashEmbedder,
    PreparedTurn,
)
from .display import (
    get_console,
    print_banner,
    print_metrics,
    render_markdown_stream,
    render_metrics,
    render_warning_banner,
)

__all__ = [
    "ChatSession",
    "LocalHashEmbedder",
    "PreparedTurn",
    "SYSTEM_MANIFEST",
    "get_console",
    "print_banner",
    "print_metrics",
    "render_markdown_stream",
    "render_metrics",
    "render_warning_banner",
]
