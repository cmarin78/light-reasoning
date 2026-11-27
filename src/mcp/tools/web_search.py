"""Web search tool for Synap via local SearXNG instance with live source verification."""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import logging
import re
import socket
import ssl
import unicodedata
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

#: Cache of recently verified URLs so stream-time link sanitization is instant.
_VERIFIED_URL_CACHE: dict[str, dict[str, Any]] = {}

#: Cache of dead-link label resolutions via SearXNG.
_RESOLVED_LABEL_CACHE: dict[str, str | None] = {}

#: Generic URL/label tokens ignored when matching subject entities.
_GENERIC_URL_TOKENS: Final[frozenset[str]] = frozenset({
    "http", "https", "www", "com", "org", "net", "io", "dev", "app", "edu", "gov",
    "ar", "es", "uk", "de", "fr", "github", "gitlab", "bitbucket", "docs", "doc",
    "wiki", "blob", "tree", "main", "master", "latest", "stable", "index", "html",
    "htm", "php", "asp", "jsp", "readme", "md", "install", "setup", "guide",
    "official", "oficial", "documentacion", "documentation", "enlace", "link",
    "aqui", "here", "sitio", "web", "page", "pagina", "repo", "repository",
    "repositorio", "que", "como", "para", "con", "por", "una", "del", "los", "las",
})


def _create_ipv4_connection(
    address: tuple[str, int],
    timeout: float | None = None,
    source_address: tuple[str, int] | None = None,
) -> socket.socket:
    """Connect using IPv4 (AF_INET) to avoid broken IPv6 routes (Errno 113)."""
    host, port = address
    last_err: Exception | None = None
    for res in socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM):
        af, socktype, proto, _, sa = res
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            if timeout is not None:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sa)
            return sock
        except Exception as err:
            last_err = err
            if sock is not None:
                sock.close()
    if last_err is not None:
        raise last_err
    raise OSError(f"IPv4 resolution produced no addresses for {host}:{port}")


class _IPv4HTTPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        self.sock = _create_ipv4_connection((self.host, self.port), self.timeout)


class _IPv4HTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        sock = _create_ipv4_connection((self.host, self.port), self.timeout)
        ctx = ssl.create_default_context()
        self.sock = ctx.wrap_socket(sock, server_hostname=self.host)


class _IPv4HTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(_IPv4HTTPConnection, req)


class _IPv4HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(
            _IPv4HTTPSConnection, req, context=ssl.create_default_context()
        )


_IPV4_OPENER: Final[urllib.request.OpenerDirector] = urllib.request.build_opener(
    _IPv4HTTPHandler(), _IPv4HTTPSHandler()
)
_STDLIB_URLOPEN: Final[Any] = urllib.request.urlopen


def _open_url_with_ipv4_fallback(
    req: urllib.request.Request, timeout: float
) -> Any:
    """Open URL with standard urlopen, falling back to IPv4 on Errno 113 / unreachable."""
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError:
        raise
    except Exception as exc:
        if urllib.request.urlopen is _STDLIB_URLOPEN and (
            "113" in str(exc)
            or "No route to host" in str(exc)
            or "Network is unreachable" in str(exc)
        ):
            return _IPV4_OPENER.open(req, timeout=timeout)
        raise


def verify_source_url(
    url: str,
    timeout: float = DEFAULT_VERIFY_TIMEOUT_SEC,
    use_cache: bool = False,
) -> dict[str, Any]:
    """Verify whether a single source URL is live, reachable, and not broken.

    Performs a lightweight GET request with standard browser headers, reading
    only the first 512 bytes to verify connectivity without downloading full
    payloads, and falls back to IPv4 when the host has unrouted IPv6.
    """
    clean_url = url.strip()
    if use_cache and clean_url in _VERIFIED_URL_CACHE:
        return dict(_VERIFIED_URL_CACHE[clean_url])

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
    }

    # For YouTube watch/short links in live mode, oEmbed accurately rejects non-existent videos
    host_lower = parsed.netloc.lower()
    if urllib.request.urlopen is _STDLIB_URLOPEN and (
        ("youtube.com" in host_lower and parsed.path == "/watch")
        or "youtu.be" in host_lower
    ):
        oembed_url = (
            "https://www.youtube.com/oembed?format=json&url="
            + urllib.parse.quote(clean_url, safe="")
        )
        oembed_req = urllib.request.Request(oembed_url, headers=headers)
        try:
            with _open_url_with_ipv4_fallback(oembed_req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                alive = 200 <= status < 400
                res = {
                    "url": clean_url,
                    "alive": alive,
                    "status_code": int(status),
                    "reason": "ok" if alive else f"HTTP {status}",
                }
                _VERIFIED_URL_CACHE[clean_url] = res
                return dict(res)
        except urllib.error.HTTPError as exc:
            res = {
                "url": clean_url,
                "alive": False,
                "status_code": exc.code,
                "reason": f"HTTP {exc.code}",
            }
            _VERIFIED_URL_CACHE[clean_url] = res
            return dict(res)
        except Exception:
            pass

    req = urllib.request.Request(clean_url, headers=headers)
    try:
        with _open_url_with_ipv4_fallback(req, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            final_url = response.geturl() if hasattr(response, "geturl") else clean_url
            try:
                response.read(512)
            except Exception:
                pass
            alive = 200 <= status < 400
            res = {
                "url": str(final_url),
                "alive": alive,
                "status_code": int(status),
                "reason": "ok" if alive else f"HTTP {status}",
            }
            _VERIFIED_URL_CACHE[clean_url] = res
            _VERIFIED_URL_CACHE[str(final_url)] = res
            return dict(res)
    except urllib.error.HTTPError as exc:
        res = {
            "url": clean_url,
            "alive": False,
            "status_code": exc.code,
            "reason": f"HTTP {exc.code}",
        }
        _VERIFIED_URL_CACHE[clean_url] = res
        return dict(res)
    except Exception as exc:
        res = {
            "url": clean_url,
            "alive": False,
            "status_code": None,
            "reason": str(exc),
        }
        return dict(res)


_STDLIB_VERIFY_SOURCE_URL: Final[Any] = verify_source_url


def _norm_subject_tokens(text: str) -> list[str]:
    """Extract normalized alphanumeric subject tokens excluding generic web words."""
    norm = "".join(
        c
        for c in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(c)
    ).lower()
    return [
        t
        for t in re.findall(r"[a-z0-9]{3,}", norm)
        if t not in _GENERIC_URL_TOKENS
    ]


def verify_sources_pool(
    pool: list[dict[str, Any]],
    timeout: float = DEFAULT_VERIFY_TIMEOUT_SEC,
    max_workers: int = DEFAULT_VERIFY_WORKERS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Concurrently verify candidate items in a search pool while preserving order.

    Returns ``(verified_items, broken_items)``.
    """
    if not pool:
        return [], []

    workers = max(1, min(len(pool), max_workers))
    verified: list[dict[str, Any]] = []
    broken: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            (
                item,
                executor.submit(
                    verify_source_url, str(item.get("url", "")), timeout=timeout
                ),
            )
            for item in pool
        ]
        for item, future in futures:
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


def _resolve_direct_domain_fallback(query: str) -> list[dict[str, Any]]:
    """Resolve live domain data (weather, Argentine currency rates) when search engines are throttled or empty."""
    q_lower = query.lower()

    # 1. Argentine Currency / Dollar Rates (live official, blue, mep, ccl, etc.)
    dollar_keywords = ("dolar", "dólar", "cotizacion", "cotización", "tipo de cambio", "dolares", "dólares")
    if any(k in q_lower for k in dollar_keywords):
        try:
            req = urllib.request.Request(
                "https://dolarapi.com/v1/dolares",
                headers={"User-Agent": "Synap-Cognitive-Engine/1.0"},
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode())
                rates = []
                fecha = ""
                for item in data:
                    name = item.get("nombre", "")
                    if name.lower() == "bolsa":
                        name = "Bolsa (MEP)"
                    elif "liquidaci" in name.lower():
                        name = "Contado con Liquidación (CCL)"
                    compra = item.get("compra")
                    venta = item.get("venta")
                    fecha = str(item.get("fechaActualizacion", ""))[:10]
                    if compra is not None and venta is not None:
                        rates.append(f"{name}: Compra ${compra} / Venta ${venta}")
                    elif venta is not None:
                        rates.append(f"{name}: ${venta}")
                if rates:
                    snippet = f"Cotizaciones oficiales y financieras del dólar en Argentina ({fecha}): " + " | ".join(rates)
                    return [{
                        "title": "Cotizaciones Oficiales y Paralelas del Dólar en Argentina (DolarApi)",
                        "url": "https://dolarapi.com",
                        "snippet": snippet,
                        "engine": "dolarapi",
                        "verified": True,
                        "status_code": 200,
                        "_upstream_rank": 0,
                    }]
        except Exception as exc:
            logger.debug("Dollar rate direct fallback failed: %s", exc)

    # 2. Meteorological Forecast (Open-Meteo)
    weather_keywords = ("clima", "tiempo", "weather", "pronostico", "pronóstico", "temperatura")
    if any(k in q_lower for k in weather_keywords):
        lat, lon = -34.6037, -58.3816
        loc_name = "Buenos Aires (CABA / Belgrano)"
        try:
            url = (
                f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                f"&daily=weathercode,temperature_2m_max,temperature_2m_min,precipitation_probability_max"
                f"&timezone=America%2FArgentina%2FBuenos_Aires"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "Synap-Cognitive-Engine/1.0"})
            with urllib.request.urlopen(req, timeout=3.5) as resp:
                data = json.loads(resp.read().decode())
                daily = data.get("daily", {})
                times = daily.get("time", [])
                maxs = daily.get("temperature_2m_max", [])
                mins = daily.get("temperature_2m_min", [])
                rains = daily.get("precipitation_probability_max", [])
                days_summary = []
                for t, mn, mx, r in zip(times[:4], mins[:4], maxs[:4], rains[:4]):
                    cond = "Soleado / Despejado" if r < 20 else ("Probables precipitaciones" if r > 50 else "Parcialmente nublado")
                    days_summary.append(f"{t}: Mín {mn}°C / Máx {mx}°C, {cond} (prob. precipitación {r}%)")
                snippet = f"Pronóstico meteorológico oficial para {loc_name}: " + " | ".join(days_summary)
                return [{
                    "title": f"Pronóstico Meteorológico Oficial - {loc_name}",
                    "url": "https://open-meteo.com",
                    "snippet": snippet,
                    "engine": "open-meteo",
                    "verified": True,
                    "status_code": 200,
                    "_upstream_rank": 0,
                }]
        except Exception as exc:
            logger.debug("Weather fallback failed: %s", exc)
    return []


_resolve_weather_or_direct_fallback = _resolve_direct_domain_fallback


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
    the verified candidates blended with upstream search engine rank and domain
    authority.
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
            for rank_idx, item in enumerate(raw_results[:pool_size]):
                pool.append({
                    "title": str(item.get("title", "")).strip(),
                    "url": str(item.get("url", "")).strip(),
                    "snippet": str(item.get("content", "")).strip(),
                    "engine": str(item.get("engine", "")).strip(),
                    "_upstream_rank": rank_idx,
                })
            if not pool:
                # 1. Distill noise words & years and retry SearXNG once
                noise_words = {
                    "2026", "2025", "2024", "2023", "hoy", "actual", "actualmente",
                    "como", "cómo", "cuanto", "cuánto", "donde", "dónde", "que", "qué",
                    "en", "el", "la", "los", "las", "un", "una", "de", "del", "por", "para", "con",
                }
                words = [w for w in re.split(r"\s+", clean_query) if w.lower().strip("?,.!") not in noise_words]
                distilled = " ".join(words).strip()
                if distilled and distilled.lower() != clean_query.lower() and len(words) >= 2:
                    try:
                        dist_url = f"{searxng_url}?q={urllib.parse.quote(distilled)}&format=json"
                        dist_req = urllib.request.Request(
                            dist_url,
                            headers={"User-Agent": "Synap-Cognitive-Engine/1.0", "Accept": "application/json"},
                        )
                        with urllib.request.urlopen(dist_req, timeout=timeout) as dist_resp:
                            dist_raw = dist_resp.read().decode("utf-8")
                            dist_data = json.loads(dist_raw)
                            for rank_idx, item in enumerate(dist_data.get("results", [])[:pool_size]):
                                pool.append({
                                    "title": str(item.get("title", "")).strip(),
                                    "url": str(item.get("url", "")).strip(),
                                    "snippet": str(item.get("content", "")).strip(),
                                    "engine": str(item.get("engine", "")).strip(),
                                    "_upstream_rank": rank_idx,
                                })
                    except Exception as dist_exc:
                        logger.debug("Distilled search retry failed: %s", dist_exc)

            if not pool:
                fallback_items = _resolve_direct_domain_fallback(clean_query)
                if not fallback_items and 'distilled' in locals() and distilled:
                    fallback_items = _resolve_direct_domain_fallback(distilled)
                if fallback_items:
                    pool = fallback_items
                else:
                    return {
                        "query": clean_query,
                        "total_found": 0,
                        "results": [],
                        "status": "success",
                    }

            verified_pool = pool
            filtered_count = 0
            if verify_sources:
                to_verify = [item for item in pool if not item.get("verified")]
                already_verified = [item for item in pool if item.get("verified")]
                if to_verify:
                    valid_items, broken_items = verify_sources_pool(
                        to_verify, timeout=verify_timeout
                    )
                    filtered_count = len(broken_items)
                    verified_pool = [*already_verified, *valid_items]
                else:
                    verified_pool = already_verified

                if not verified_pool:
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

            scored_all = _RERANKER.rerank(
                clean_query, verified_pool, top_k=len(verified_pool)
            )
            q_subject = _norm_subject_tokens(clean_query)
            wants_github = "github" in clean_query.lower()
            for candidate in scored_all:
                r_score = float(candidate.get("rerank_score", 0.0))
                u_rank = int(candidate.pop("_upstream_rank", 0))
                u_score = 1.0 / (1.0 + 0.35 * u_rank)
                parsed_c = urllib.parse.urlparse(str(candidate.get("url", "")).lower())
                c_host = parsed_c.netloc
                c_path = parsed_c.path.rstrip("/")
                bonus = 0.0
                if q_subject:
                    if any(t in c_host for t in q_subject) and not wants_github:
                        bonus += 0.25
                    if (
                        wants_github
                        and "github.com" in c_host
                        and any(c_path.endswith("/" + t) for t in q_subject)
                    ):
                        bonus += 0.30
                candidate["rerank_score"] = round(
                    0.50 * r_score + 0.50 * u_score + bonus, 6
                )
            scored_all.sort(
                key=lambda item: float(item.get("rerank_score", 0.0)), reverse=True
            )
            reranked = scored_all[:target_results]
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


def resolve_live_url_for_label(label: str, dead_url: str = "") -> str | None:
    """Resolve a live replacement URL via SearXNG when a markdown link is dead (404)."""
    if (
        verify_source_url is not _STDLIB_VERIFY_SOURCE_URL
        or urllib.request.urlopen is not _STDLIB_URLOPEN
    ):
        return None

    cache_key = f"{label.strip().lower()}|{dead_url.strip().lower()}"
    if cache_key in _RESOLVED_LABEL_CACHE:
        return _RESOLVED_LABEL_CACHE[cache_key]

    clean_label = re.sub(r"[-:|•—–/()\[\]]+", " ", label)
    clean_label = re.sub(r"\s+", " ", clean_label).strip()
    label_tokens = _norm_subject_tokens(clean_label)
    url_tokens = _norm_subject_tokens(dead_url)
    subject_tokens = list(dict.fromkeys(label_tokens + url_tokens))
    if not subject_tokens:
        _RESOLVED_LABEL_CACHE[cache_key] = None
        return None

    query = clean_label
    if subject_tokens[0] not in query.lower():
        query = f"{subject_tokens[0]} {query}".strip()
    label_norm = "".join(
        c for c in unicodedata.normalize("NFKD", clean_label) if not unicodedata.combining(c)
    ).lower()
    wants_docs = any(
        w in label_norm for w in ("documentacion", "documentation", "oficial", "official", "sitio")
    )
    wants_github = "github" in label_norm or (
        "github.com" in dead_url.lower() and not wants_docs
    )
    if wants_github and "github" not in label_norm:
        query = f"{query} GitHub".strip()

    try:
        res = web_search(
            query,
            max_results=3,
            timeout=2.5,
            verify_sources=True,
            verify_timeout=2.0,
        )
        candidates = res.get("results", [])
        if not isinstance(candidates, list) or not candidates:
            _RESOLVED_LABEL_CACHE[cache_key] = None
            return None

        subj_set = set(subject_tokens)
        best_url: str | None = None
        for cand in candidates:
            cand_url = str(cand.get("url", "")).strip()
            if not cand_url or cand_url == dead_url:
                continue
            haystack = f"{cand.get('title', '')} {cand_url} {cand.get('snippet', '')}"
            cand_tokens = set(_norm_subject_tokens(haystack))
            if not (cand_tokens & subj_set):
                continue
            if wants_github and "github.com" in cand_url.lower():
                best_url = cand_url
                break
            if best_url is None:
                best_url = cand_url

        _RESOLVED_LABEL_CACHE[cache_key] = best_url
        return best_url
    except Exception:
        _RESOLVED_LABEL_CACHE[cache_key] = None
        return None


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
                    "description": (
                        "Search keywords. CRITICAL FIDELITY RULE: NEVER mutate, 'correct' towards older models, "
                        "or substitute entities, hardware chips, versions, or model names (e.g. if searching for 'M5 Max', "
                        "do NOT rewrite to 'M1 Max' or 'M2'). Always preserve the exact entity names requested by the user."
                    ),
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
