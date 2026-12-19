"""Deep Reasoning specialist tool delegating to DeepSeek-R1-Distill on isolated port."""

from __future__ import annotations

from inference.config import DEEP_REASONING_URL
import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any, Final

logger = logging.getLogger("synap.mcp.deep_reasoning")

DEFAULT_DEEP_REASONING_URL: Final[str] = DEEP_REASONING_URL
DEFAULT_TIMEOUT_SEC: Final[float] = 90.0

DEEP_REASONING_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "deep_reasoning",
        "description": (
            "Delegates complex mathematical proofs, logic puzzles, constraint satisfaction problems, "
            "or non-trivial algorithmic derivations to an isolated deep reasoning engine (DeepSeek-R1). "
            "Returns a step-by-step chain of thought and verified solution."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "problem": {
                    "type": "string",
                    "description": "The exact problem statement, mathematical formula, or logical deduction task.",
                },
            },
            "required": ["problem"],
        },
    },
}


def deep_reasoning(
    problem: str,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    service_url: str | None = None,
) -> dict[str, Any]:
    """Execute deep chain-of-thought reasoning over an isolated DeepSeek-R1 instance."""
    clean_problem = problem.strip()
    if not clean_problem:
        return {"status": "error", "error": "Problem statement cannot be empty"}

    raw_url = service_url or os.getenv("SYNAP_REASONING_ORACLE_URL") or DEFAULT_DEEP_REASONING_URL
    base_url = raw_url.rstrip("/")
    endpoint = f"{base_url}/v1/chat/completions"

    payload = {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Solve this problem step-by-step. Verify your deduction thoroughly, "
                    f"then provide the definitive solution:\n\n{clean_problem}"
                ),
            }
        ],
        "max_tokens": 3000,
        "temperature": 0.6,
        "stream": False,
    }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            data = json.loads(raw)
    except urllib.error.URLError as exc:
        logger.warning("Deep reasoning engine unreachable at %s: %s", endpoint, exc)
        return {
            "status": "error",
            "error": f"Deep reasoning engine unreachable at {base_url}: {exc}",
        }
    except Exception as exc:
        logger.exception("Deep reasoning query failed: %s", exc)
        return {"status": "error", "error": str(exc)}

    choices = data.get("choices", [])
    if not choices:
        return {"status": "error", "error": "No response returned from reasoning engine"}

    msg = choices[0].get("message", {})
    reasoning_content = msg.get("reasoning_content", "").strip()
    content = msg.get("content", "").strip()

    # If the output tokens were consumed within reasoning_content, ensure we extract the core conclusion
    final_output = content or reasoning_content

    tokens_evaluated = data.get("usage", {}).get("total_tokens", 0)
    if not final_output:
        # Neither content nor reasoning came back: there is no solution to
        # report, so the call is a failure even though the HTTP request worked.
        return {
            "status": "error",
            "error": "the reasoning engine returned an empty solution",
            "solution": "",
            "chain_of_thought_preview": "",
            "tokens_evaluated": tokens_evaluated,
        }

    return {
        "status": "success",
        "solution": final_output,
        "chain_of_thought_preview": reasoning_content[:800] if reasoning_content else "",
        "tokens_evaluated": tokens_evaluated,
    }
