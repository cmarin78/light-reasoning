"""Web search tool for Synap via local SearXNG instance with live source verification."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Final

from retrieval.reranker import CognitiveReranker

logger = logging.getLogger("synap.mcp.web_search")

DEFAULT_SEARXNG_URL: Final[str] = "http://127.0.0.1:8088/search"
DEFAULT_MAX_RESULTS: Final[int] = 5
DEFAULT_TIMEOUT_SEC: Final[float] = 6.0
DEFAULT_VERIFY_TIMEOUT_SEC: Final[float] = 2.5
DEFAULT_VERIFY_WORKERS: Final[int] = 8

BROWSER_USER_AGENT: Final[str] = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)

#: SearXNG is asked for a wider pool; the reranker then keeps the best.
POOL_MULTIPLIER: Final[int] = 3
MIN_POOL_SIZE: Final[int] = 10
MAX_POOL_SIZE: Final[int] = 15

#: The cross-encoder is loaded once and shared by every call.
_RERANKER: Final[CognitiveReranker] = CognitiveReranker()


def verify_source_url(
    url: str,
    timeout: float = DEFAULT_VERIFY_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Verify whether a single source URL is live, reachable, and not broken.

    Performs a lightweight GET request with standard browser headers and a
    byte range to verify connectivity without downloading full payloads.
    Resolves redirects to the canonical live URL.
    """
    clean_url = url.strip()
    parsed = urllib.parse.urlparse(clean_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return {
            "url": clean_url,
            "alive": False,
            "status_code": None,
            "reason": "invalid_url_scheme_or_host",
        }

    headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "es,en;q=0.9",
        "Range": "bytes=0-1024",
    }
    req = urllib.request.Request(clean_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            final_url = response.geturl() if hasattr(response, "geturl") else clean_url
            try:
                response.read(512)
            except Exception:
                pass
            alive = 200 <= status < 400
            return {
                "url": str(final_url),
                "alive": alive,
                "status_code": int(status),
                "reason": "ok" if alive else f"HTTP {status}",
            }
    except urllib.error.HTTPError as exc:
        return {
            "url": clean_url,
            "alive": False,
            "status_code": exc.code,
            "reason": f"HTTP {exc.code}",
        }
    except Exception as exc:
        return {
            "url": clean_url,
            "alive": False,
            "status_code": None,
            "reason": str(exc),
        }


def verify_sources_pool(
    pool: list[dict[str, Any]],
    timeout: float = DEFAULT_VERIFY_TIMEOUT_SEC,
    max_workers: int = DEFAULT_VERIFY_WORKERS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Concurrently verify candidate items in a search pool.

    Returns ``(verified_items, broken_items)``.
    """
    if not pool:
        return [], []

    workers = max(1, min(len(pool), max_workers))
    verified: list[dict[str, Any]] = []
    broken: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_item = {
            executor.submit(verify_source_url, str(item.get("url", "")), timeout=timeout): item
            for item in pool
        }
        for future in concurrent.futures.as_completed(future_to_item):
            item = future_to_item[future]
            try:
                check = future.result()
            except Exception as exc:
                check = {"alive": False, "reason": str(exc), "status_code": None}

            if check.get("alive"):
                verified_item = dict(item)
                verified_item["url"] = check.get("url") or item.get("url")
                verified_item["verified"] = True
                verified_item["status_code"] = check.get("status_code", 200)
                verified.append(verified_item)
            else:
                broken_item = dict(item)
                broken_item["verified"] = False
                broken_item["error"] = check.get("reason", "unreachable")
                broken.append(broken_item)

    return verified, broken


def verify_source(
    url: str,
    timeout: float = DEFAULT_VERIFY_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Verify whether a web URL source is active and valid (HTTP 200..399)."""
    result = verify_source_url(url, timeout=timeout)
    return {
        "url": result["url"],
        "alive": result["alive"],
        "status_code": result["status_code"],
        "reason": result["reason"],
        "status": "success" if result["alive"] else "error",
    }


def web_search(
    query: str,
    max_results: int = DEFAULT_MAX_RESULTS,
    searxng_url: str = DEFAULT_SEARXNG_URL,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    verify_sources: bool = True,
    verify_timeout: float = DEFAULT_VERIFY_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Execute a web search query and return verified, reranked top results.

    SearXNG returns a wide candidate pool. If ``verify_sources`` is enabled,
    every URL is tested concurrently to ensure it is active, reachable, and not
    returning 404 or connection errors. The CPU cross-encoder then re-scores
    the verified candidates.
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
            pool: list[dict[str, Any]] = []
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

            verified_pool = pool
            filtered_count = 0
            if verify_sources:
                valid_items, broken_items = verify_sources_pool(
                    pool, timeout=verify_timeout
                )
                filtered_count = len(broken_items)
                if valid_items:
                    verified_pool = valid_items
                else:
                    logger.warning(
                        "All %d candidate search results failed verification for %r",
                        len(pool),
                        clean_query,
                    )
                    return {
                        "query": clean_query,
                        "total_found": 0,
                        "results": [],
                        "status": "success",
                        "pool_size": len(pool),
                        "verified_sources": 0,
                        "filtered_unverified": filtered_count,
                        "warning": "All candidate URLs were unreachable or returned broken status codes (404/error).",
                    }

            reranked = _RERANKER.rerank(clean_query, verified_pool, top_k=target_results)
            return {
                "query": clean_query,
                "total_found": len(reranked),
                "results": reranked,
                "status": "success",
                "pool_size": len(pool),
                "verified_sources": len(verified_pool),
                "filtered_unverified": filtered_count,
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
            "facts, and live information. Every result URL in `results` is pre-verified live to ensure it is active and accessible (no broken 404 links). "
            "Always synthesize the retrieved URLs as clickable Markdown links ([Title](url) or [link text](url)) in the final answer so the user can visit them directly. "
            "CRITICAL: You MUST ONLY cite the exact verified URLs provided in `results`. NEVER invent, predict, extrapolate, or hallucinate URLs."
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
                },
                "verify_sources": {
                    "type": "boolean",
                    "description": "Whether to verify that candidate URLs are active and reachable (default: true).",
                    "default": True
                }
            },
            "required": ["query"]
        }
    }
}

VERIFY_SOURCE_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "verify_source",
        "description": (
            "Verify whether a specific web URL is active, reachable, and not returning an HTTP error "
            "(such as 404 Not Found, 403 Forbidden, or DNS failure). "
            "Use this tool to validate sources and links before referencing them."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The HTTP or HTTPS URL to verify."
                },
                "timeout": {
                    "type": "number",
                    "description": "Timeout in seconds for the verification check (default: 2.5).",
                    "default": 2.5
                }
            },
            "required": ["url"]
        }
    }
}
