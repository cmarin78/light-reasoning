"""Docker Sandbox execution tool for Synap: isolated, safe code execution."""

from __future__ import annotations

import logging
import subprocess
from typing import Any, Final

logger = logging.getLogger("synap.mcp.docker_sandbox")

DEFAULT_IMAGE_PYTHON: Final[str] = "python:3.12-slim"
DEFAULT_IMAGE_BASH: Final[str] = "alpine:latest"
DEFAULT_IMAGE_NODE: Final[str] = "node:20-alpine"

DEFAULT_TIMEOUT_SEC: Final[float] = 15.0
DEFAULT_MEMORY_LIMIT: Final[str] = "512m"
DEFAULT_CPU_LIMIT: Final[str] = "1.0"
MAX_OUTPUT_CHARS: Final[int] = 32_768


def docker_sandbox(
    code: str,
    language: str = "python",
    allow_network: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
) -> dict[str, Any]:
    """Execute code in an isolated, resource-constrained ephemeral Docker container."""
    clean_code = code.strip()
    if not clean_code:
        return {"error": "Code cannot be empty", "status": "error"}

    lang = language.strip().lower()
    if lang in {"python", "py", "python3"}:
        image = DEFAULT_IMAGE_PYTHON
        cmd = ["docker", "run", "--rm"]
        if not allow_network:
            cmd.extend(["--network", "none"])
        cmd.extend([
            "-m", memory_limit,
            "--cpus", DEFAULT_CPU_LIMIT,
            image,
            "python", "-c", clean_code,
        ])
    elif lang in {"bash", "sh", "shell"}:
        image = DEFAULT_IMAGE_BASH
        cmd = ["docker", "run", "--rm"]
        if not allow_network:
            cmd.extend(["--network", "none"])
        cmd.extend([
            "-m", memory_limit,
            "--cpus", DEFAULT_CPU_LIMIT,
            image,
            "sh", "-c", clean_code,
        ])
    elif lang in {"javascript", "js", "node"}:
        image = DEFAULT_IMAGE_NODE
        cmd = ["docker", "run", "--rm"]
        if not allow_network:
            cmd.extend(["--network", "none"])
        cmd.extend([
            "-m", memory_limit,
            "--cpus", DEFAULT_CPU_LIMIT,
            image,
            "node", "-e", clean_code,
        ])
    else:
        return {
            "error": f"Unsupported language {language!r}. Supported: 'python', 'bash', 'node'.",
            "status": "error",
        }

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout = proc.stdout[:MAX_OUTPUT_CHARS]
        stderr = proc.stderr[:MAX_OUTPUT_CHARS]
        return {
            "language": lang,
            "image": image,
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "status": "success" if proc.returncode == 0 else "error",
        }
    except subprocess.TimeoutExpired:
        return {
            "language": lang,
            "error": f"Sandbox execution timed out after {timeout:.1f} seconds",
            "status": "error",
        }
    except Exception as exc:
        return {
            "language": lang,
            "error": f"Docker sandbox error: {exc}",
            "status": "error",
        }


DOCKER_SANDBOX_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "docker_sandbox",
        "description": "Execute code inside an isolated, safe Docker container (supports python, bash, node).",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "The script code to execute."
                },
                "language": {
                    "type": "string",
                    "enum": ["python", "bash", "node"],
                    "description": "The programming language (default: 'python').",
                    "default": "python"
                },
                "allow_network": {
                    "type": "boolean",
                    "description": "Whether to grant internet access inside the sandbox (default: false).",
                    "default": False
                }
            },
            "required": ["code"]
        }
    }
}
