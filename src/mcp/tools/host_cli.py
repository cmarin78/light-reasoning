"""Safe host CLI diagnostic tool for Synap with command allowlisting."""

from __future__ import annotations

import logging
import shlex
import subprocess
from typing import Any, Final

logger = logging.getLogger("synap.mcp.host_cli")

#: Strictly allowlisted binary executables for host system diagnostics.
ALLOWED_COMMANDS: Final[frozenset[str]] = frozenset({
    "cat",
    "curl",
    "df",
    "docker",
    "echo",
    "env",
    "free",
    "git",
    "grep",
    "head",
    "ip",
    "ls",
    "nvidia-smi",
    "ps",
    "pwd",
    "pytest",
    "python",
    "python3",
    "sleep",
    "synap",
    "tail",
    "uname",
    "uptime",
    "wc",
    "which",
    "whoami",
})

#: Prohibited patterns to prevent destructive operations or command injection.
BLOCKED_PATTERNS: Final[frozenset[str]] = frozenset({
    "rm ",
    "mkfs",
    "dd ",
    "shutdown",
    "reboot",
    "poweroff",
    ":(){",
    ">/dev/",
    "kill -9 1",
    "|",
    ";",
    "&",
    "`",
    "$(",
})

DEFAULT_TIMEOUT_SEC: Final[float] = 10.0
MAX_OUTPUT_CHARS: Final[int] = 32_768


def host_cli(command: str, timeout: float = DEFAULT_TIMEOUT_SEC) -> dict[str, Any]:
    """Execute a safe, allowlisted diagnostic command on the host machine."""
    clean_command = command.strip()
    if not clean_command:
        return {"error": "Command cannot be empty", "status": "error"}

    # Check blocked destructive patterns
    lower = clean_command.lower()
    for blocked in BLOCKED_PATTERNS:
        if blocked in lower:
            return {
                "command": clean_command,
                "error": f"Security boundary violation: command contains prohibited pattern {blocked!r}",
                "status": "error",
            }

    try:
        parts = shlex.split(clean_command)
    except Exception as exc:
        return {"command": clean_command, "error": f"Invalid command syntax: {exc}", "status": "error"}

    if not parts:
        return {"error": "Empty parsed command", "status": "error"}

    executable = parts[0].lower()
    if executable.startswith("./") or executable.startswith("/"):
        executable = executable.split("/")[-1]

    if executable not in ALLOWED_COMMANDS:
        return {
            "command": clean_command,
            "error": (
                f"Security boundary: {executable!r} is not in the allowed diagnostic whitelist: "
                f"{sorted(ALLOWED_COMMANDS)}"
            ),
            "status": "error",
        }

    try:
        proc = subprocess.run(
            parts,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout = proc.stdout[:MAX_OUTPUT_CHARS]
        stderr = proc.stderr[:MAX_OUTPUT_CHARS]
        return {
            "command": clean_command,
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "truncated": len(proc.stdout) > MAX_OUTPUT_CHARS or len(proc.stderr) > MAX_OUTPUT_CHARS,
            "status": "success" if proc.returncode == 0 else "error",
        }
    except subprocess.TimeoutExpired:
        return {
            "command": clean_command,
            "error": f"Command timed out after {timeout:.1f} seconds",
            "status": "error",
        }
    except Exception as exc:
        return {
            "command": clean_command,
            "error": f"Execution error: {exc}",
            "status": "error",
        }


HOST_CLI_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "host_cli",
        "description": "Execute a safe host diagnostic CLI command (e.g. git status, df -h, free -m, docker ps, uname -a).",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The exact shell command string to run (must be an allowlisted diagnostic tool)."
                }
            },
            "required": ["command"]
        }
    }
}
