"""Late-bound callables that preserve the ``cli.repl.commands`` seams.

The REPL handlers live in sibling modules, but callers (and the tests) patch
``cli.repl.commands._gateway_json`` and ``cli.repl.commands._execute_host_command``.
Reading those attributes through this module at call time keeps every
monkeypatch intercepting the calls, no matter which module owns the handler.
"""

from __future__ import annotations

from typing import Any

from rich.console import Console


def gateway_json(*args: Any, **kwargs: Any) -> Any:
    """Call the current ``cli.repl.commands._gateway_json`` binding."""
    from cli.repl import commands

    return commands._gateway_json(*args, **kwargs)


def execute_host_command(command_str: str, console: Console) -> None:
    """Call the current ``cli.repl.commands._execute_host_command`` binding."""
    from cli.repl import commands

    commands._execute_host_command(command_str, console)
