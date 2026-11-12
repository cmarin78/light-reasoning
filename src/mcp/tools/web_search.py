"""Web search tool for Synap via local SearXNG instance with fallback."""

from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from typing import Any, Final

from retrieval.reranker import CognitiveReranker

logger = logging.getLogger("synap.mcp.web_search")

DEFAULT_SEARXNG_URL: Final[str] = "http://127.0.0.1:8088/search"
DEFAULT_MAX_RESULTS: Final[int] = 5
DEFAULT_TIMEOUT_SEC: Final[float] = 6.0

#: SearXNG is asked for a wider pool; the reranker then keeps the best.
POOL_MULTIPLIER: Final[int] = 3
MIN_POOL_SIZE: Final[int] = 10
MAX_POOL_SIZE: Final[int] = 15

#: The cross-encoder is loaded once and shared by every call.
_RERANKER: Final[CognitiveReranker] = CognitiveReranker()


def web_search(
    query: str,
    max_results: int = DEFAULT_MAX_RESULTS,
    searxng_url: str = DEFAULT_SEARXNG_URL,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Execute a web search query and return the reranked top results.

    SearXNG returns a wide, noisy pool; the CPU cross-encoder re-scores it so
    only the information-dense snippets reach the model.
    """
    clean_query = query.strip()
    if not clean_query:
        return {"error": "Query cannot be empty", "results": []}

    target_results = max(1, min(max_results, 15))
    pool_size = min(MAX_POOL_SIZE, max(MIN_POOL_SIZE, target_results * POOL_MULTIPLIER))
    encoded = urllib.parse.quote(clean_query)
    url = f"{searxng_url}?q={encoded}&format=json"

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Synap-Cognitive-Engine/1.0", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            data = json.loads(raw)
            raw_results = data.get("results", [])
            pool: list[dict[str, str]] = []
            for item in raw_results[:pool_size]:
                pool.append({
                    "title": str(item.get("title", "")).strip(),
                    "url": str(item.get("url", "")).strip(),
                    "snippet": str(item.get("content", "")).strip(),
                    "engine": str(item.get("engine", "")).strip(),
                })
            if not pool:
                return {
                    "query": clean_query,
                    "total_found": 0,
                    "results": [],
                    "status": "success",
                }
            reranked = _RERANKER.rerank(clean_query, pool, top_k=target_results)
            return {
                "query": clean_query,
                "total_found": len(reranked),
                "results": reranked,
                "status": "success",
                "pool_size": len(pool),
                "reranked": True,
                "reranker": _RERANKER.backend,
            }
    except Exception as exc:
        logger.warning("SearXNG search error for %r: %s", clean_query, exc)
        return {
            "query": clean_query,
            "error": f"Search failed: {exc}",
            "results": [],
            "status": "error",
        }


WEB_SEARCH_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the web for up-to-date technical documentation, libraries, educational programs, "
            "facts, and live information. Always synthesize the retrieved URLs as clickable Markdown links "
            "([Title](url) or [link text](url)) in the final answer so the user can visit them directly."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search keywords or question."
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of search results to return (default: 5).",
                    "default": 5
                }
            },
            "required": ["query"]
        }
    }
}
