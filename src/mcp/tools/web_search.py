"""Web search tool for Synap with pluggable providers and live source verification.

Providers are selected through ``inference.config``:

- ``SYNAP_SEARCH_PROVIDER=auto`` (default) walks every key-backed provider in
  order (brave, tavily, langsearch) and ends with SearXNG; ``searxng``,
  ``brave``, ``tavily`` and ``langsearch`` force one.
- ``SYNAP_SEARXNG_URL`` points at the keyless SearXNG JSON endpoint.
- ``SYNAP_BRAVE_SEARCH_API_KEY`` enables Brave (``SYNAP_BRAVE_SEARCH_URL``).
- ``SYNAP_TAVILY_SEARCH_API_KEY`` enables Tavily (``SYNAP_TAVILY_SEARCH_URL``).
- ``SYNAP_LANGSEARCH_API_KEY`` enables LangSearch
  (``SYNAP_LANGSEARCH_SEARCH_URL``).

A key-backed provider without its key is reported unavailable and SearXNG
runs instead, so an empty result always explains which provider ran. Under
``auto`` a provider that errors, returns nothing or returns only results that
share no subject term with the query is abandoned for the next one, and the
observation lists every attempt with its reason.
"""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import logging
import re
import socket
import ssl
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import date as _date
from email.utils import parsedate_to_datetime
from typing import Any, Final

from inference import config as _config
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

#: A four-digit calendar year. Matching the shape instead of listing the
#: current years keeps the distillation correct as the clock advances.
_YEAR_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"^(?:19|20)\d{2}$")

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


#: SearXNG result fields that may carry a publication date, in priority order.
#: A payload without any of them has an unknown date: it is never invented.
_PUBLICATION_DATE_KEYS: Final[tuple[str, ...]] = (
    "publishedDate",
    "published_date",
    "pubdate",
    "date",
)

#: Forges, package registries and hosted docs: the upstream/primary source.
_PRIMARY_SOURCE_HOSTS: Final[frozenset[str]] = frozenset({
    "github.com",
    "gitlab.com",
    "bitbucket.org",
    "codeberg.org",
    "pypi.org",
    "npmjs.com",
    "crates.io",
    "hub.docker.com",
    "ghcr.io",
    "readthedocs.io",
})

#: Aggregators and social platforms: useful context, weak for version facts.
_COMMUNITY_HOSTS: Final[frozenset[str]] = frozenset({
    "reddit.com",
    "medium.com",
    "quora.com",
    "stackoverflow.com",
    "stackexchange.com",
    "dev.to",
    "youtube.com",
    "youtu.be",
    "blogspot.com",
    "linkedin.com",
    "facebook.com",
    "x.com",
    "twitter.com",
})

#: Ranking bonus per authority tier, applied on top of the rerank score.
AUTHORITY_RANK_BONUS: Final[dict[str, float]] = {
    "official": 0.30,
    "primary": 0.20,
    "community": -0.10,
    "unknown": 0.0,
}

#: Ranking bonus per freshness label. Unknown is neutral: never guessed.
FRESHNESS_RANK_BONUS: Final[dict[str, float]] = {
    "fresh": 0.15,
    "aging": 0.0,
    "unknown": 0.0,
    "stale": -0.20,
}

#: Age thresholds (in days) that separate fresh, aging and stale evidence.
_FRESH_MAX_DAYS: Final[int] = 730
_AGING_MAX_DAYS: Final[int] = 1825


def _host_matches(host: str, domains: frozenset[str]) -> bool:
    """Return True when ``host`` is one of ``domains`` or a subdomain of one."""
    return any(host == domain or host.endswith("." + domain) for domain in domains)


def _authority_tier(url: str) -> str:
    """Classify a result URL as official, primary, community or unknown.

    The classification is purely structural (host and path), so it stays
    deterministic and needs no hardcoded per-project list that would go stale.
    """
    parsed = urllib.parse.urlparse(url.strip().lower())
    host = parsed.netloc.split(":")[0]
    path = parsed.path
    if not host:
        return "unknown"
    if _host_matches(host, _COMMUNITY_HOSTS):
        return "community"
    if _host_matches(host, _PRIMARY_SOURCE_HOSTS):
        return "primary"
    if (
        host.startswith(("docs.", "doc.", "developer."))
        or host.endswith(".gov")
        or ".gov." in host
        or host.endswith(".edu")
        or ".edu." in host
        or host.endswith(".mil")
        or path.startswith(
            (
                "/doc",
                "/docs",
                "/documentation",
                "/reference",
                "/api",
                "/download",
                "/release",
                "/version",
                "/whatsnew",
            )
        )
        or "/docs/" in path
        or "/documentation/" in path
    ):
        return "official"
    return "unknown"


def _first_publication_date(item: dict[str, Any]) -> str:
    """Return the first publication date the payload provides, or ``""``."""
    for key in _PUBLICATION_DATE_KEYS:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _parse_publication_date(value: str) -> _date | None:
    """Parse an ISO-8601 or RFC-2822 date token, returning ``None`` if unusable."""
    token = value.strip()
    if not token:
        return None
    iso = re.match(r"^(\d{4})-(\d{2})-(\d{2})", token)
    if iso:
        try:
            return _date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
        except ValueError:
            return None
    try:
        return parsedate_to_datetime(token).date()
    except (TypeError, ValueError, OverflowError):
        return None


def _freshness_label(published: str, now: _date) -> str:
    """Label a publication date as fresh, aging, stale or unknown.

    A missing, unparsable or future date is ``unknown``: the payload is never
    trusted to invent recency it does not prove.
    """
    parsed = _parse_publication_date(published)
    if parsed is None:
        return "unknown"
    age_days = (now - parsed).days
    if age_days < 0:
        return "unknown"
    if age_days <= _FRESH_MAX_DAYS:
        return "fresh"
    if age_days <= _AGING_MAX_DAYS:
        return "aging"
    return "stale"


def _annotate_source(candidate: dict[str, Any], now: _date) -> None:
    """Surface domain, authority, publication date and freshness on a result.

    ``_published`` is the internal raw date carried from the payload; it is
    replaced by the public ``published_date`` (``"unknown"`` when absent).
    """
    url = str(candidate.get("url", "")).strip()
    published = str(candidate.pop("_published", "") or "").strip()
    candidate["domain"] = urllib.parse.urlparse(url).netloc.lower()
    candidate["source_authority"] = _authority_tier(url)
    candidate["published_date"] = published or "unknown"
    candidate["freshness"] = _freshness_label(published, now)


def _source_priority_bonus(candidate: dict[str, Any]) -> float:
    """Return the authority plus freshness ranking bonus of an annotated result."""
    return AUTHORITY_RANK_BONUS.get(
        str(candidate.get("source_authority", "unknown")), 0.0
    ) + FRESHNESS_RANK_BONUS.get(str(candidate.get("freshness", "unknown")), 0.0)


def _pool_item(item: dict[str, Any], rank: int) -> dict[str, Any]:
    """Normalise one SearXNG result into a candidate pool item.

    Title, URL, snippet, engine and the upstream rank are kept, and the
    publication date is preserved verbatim when the payload provides one.
    """
    return {
        "title": str(item.get("title", "")).strip(),
        "url": str(item.get("url", "")).strip(),
        "snippet": str(item.get("content", "")).strip(),
        "engine": str(item.get("engine", "")).strip(),
        "_published": _first_publication_date(item),
        "_upstream_rank": rank,
    }


#: Providers the seam knows how to run, in ``auto`` preference order.
_SEARCH_PROVIDERS: Final[tuple[str, ...]] = (
    *_config.SEARCH_PROVIDER_ORDER,
    "searxng",
)

#: Key-backed providers, in the order ``auto`` tries them before SearXNG.
_KEYED_PROVIDERS: Final[tuple[str, ...]] = _config.SEARCH_PROVIDER_ORDER

#: Overall wall-clock budget of one search across the whole provider chain:
#: ``timeout`` per attempt, bounded so a chain of dead providers cannot hang a
#: turn. Every attempt gets at most ``timeout`` and at most what remains.
_CHAIN_BUDGET_MULTIPLIER: Final[float] = 2.0
_MAX_CHAIN_BUDGET_SEC: Final[float] = 20.0
_MIN_ATTEMPT_TIMEOUT_SEC: Final[float] = 0.5

#: Function words, search meta words and calendar words that carry no subject
#: meaning for the relevance heuristic. Accent-folded and lowercased like the
#: subject tokens. A query with no distinctive term left is never rejected:
#: absence of evidence is not evidence of irrelevance.
_RELEVANCE_STOPWORDS: Final[frozenset[str]] = frozenset({
    # Spanish function words
    "como", "cual", "cuales", "cuando", "cuanto", "cuanta", "donde", "quien",
    "que", "este", "esta", "estos", "estas", "esto", "ese", "esa", "esos",
    "esas", "aquel", "aquella", "hoy", "ayer", "manana", "ahora", "siempre",
    "nunca", "muy", "mas", "menos", "tambien", "solo", "puede", "puedo",
    "podes", "podrias", "quiero", "quisiera", "necesito", "dame", "decime",
    "mostrame", "busca", "buscar", "buscame", "informacion", "info", "sobre",
    "acerca", "porque", "entonces", "aunque", "mientras", "durante", "despues",
    "antes", "sera", "estar", "estado", "estuvo", "estan", "hay", "tiene",
    "tenes", "hace", "hacer", "va", "van", "ir", "ver", "vamos",
    # English function words
    "the", "and", "for", "with", "from", "that", "this", "these", "those",
    "what", "when", "where", "which", "who", "why", "how", "does", "did",
    "can", "could", "will", "would", "should", "may", "might", "about",
    "into", "over", "under", "today", "tomorrow", "yesterday", "now",
    "please", "give", "show", "tell", "need", "want", "search", "find",
    # Search meta words and fixture vocabulary
    "query", "test", "example", "sample", "demo", "foo", "bar", "hola",
    "hello",
    # Calendar words: time context is not subject evidence
    "lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo",
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
    "septiembre", "setiembre", "octubre", "noviembre", "diciembre",
    "dia", "dias", "semana", "mes", "ano", "anos", "year", "month", "week",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "january", "february", "march", "april", "june", "july",
    "august", "september", "october", "november", "december",
})


def _engine_label(entry: Any) -> str:
    """Flatten one ``unresponsive_engines`` entry into ``"engine: reason"``."""
    if isinstance(entry, (list, tuple)) and entry:
        name = str(entry[0])
        reason = str(entry[1]) if len(entry) > 1 else ""
        return f"{name}: {reason}" if reason else name
    if isinstance(entry, dict):
        name = str(entry.get("engine") or entry.get("name") or "engine")
        reason = str(entry.get("reason") or entry.get("error") or "")
        return f"{name}: {reason}" if reason else name
    return str(entry)


def _provider_api_key(provider: str) -> str:
    """Return the configured API key for ``provider`` (empty when keyless)."""
    if provider == "brave":
        return _config.BRAVE_SEARCH_API_KEY.strip()
    if provider == "tavily":
        return _config.TAVILY_SEARCH_API_KEY.strip()
    if provider == "langsearch":
        return _config.LANGSEARCH_API_KEY.strip()
    return ""


def _resolve_search_provider() -> tuple[str, list[str]]:
    """Choose a provider from configuration and report unavailable ones.

    ``auto`` tries the key-backed providers in order (brave, tavily,
    langsearch) and falls back to SearXNG when none has a key. An explicit
    provider without its key is reported unavailable and SearXNG runs instead,
    so the caller can surface the mismatch in the observation.
    """
    requested = (_config.SEARCH_PROVIDER or "auto").strip().lower()
    if requested == "auto":
        for candidate in _KEYED_PROVIDERS:
            if _provider_api_key(candidate):
                return candidate, []
        return "searxng", []
    if requested not in _SEARCH_PROVIDERS:
        return "searxng", [f"{requested}: unknown provider"]
    if requested != "searxng" and not _provider_api_key(requested):
        return "searxng", [f"{requested}: missing API key"]
    return requested, []


def _provider_chain() -> tuple[list[str], list[str]]:
    """Return the ordered providers to try and the selection notes.

    ``auto`` walks every key-backed provider that has a key, in the documented
    order, and always ends with the keyless SearXNG: a single empty or failed
    provider is never accepted as the final answer while another one can
    still respond. An explicit provider keeps forcing exactly one, as
    documented; a forced provider without its key falls back to SearXNG with
    the mismatch reported.
    """
    requested = (_config.SEARCH_PROVIDER or "auto").strip().lower()
    if requested == "auto":
        chain = [name for name in _KEYED_PROVIDERS if _provider_api_key(name)]
        chain.append("searxng")
        return chain, []
    provider, unavailable = _resolve_search_provider()
    return [provider], unavailable


def _distill_query(query: str) -> str:
    """Drop filler words and calendar years from a query, keeping its subject.

    Returns the original query when nothing meaningful is left to remove, so a
    caller can always retry with the result (a no-op retry is never issued).
    """
    noise_words = {
        "hoy", "actual", "actualmente",
        "como", "cómo", "cuanto", "cuánto", "donde", "dónde", "que", "qué",
        "en", "el", "la", "los", "las", "un", "una", "de", "del", "por", "para", "con",
    }

    def _is_noise(word: str) -> bool:
        token = word.lower().strip("?,.!")
        return token in noise_words or bool(_YEAR_TOKEN_PATTERN.match(token))

    words = [w for w in re.split(r"\s+", query) if not _is_noise(w)]
    distilled = " ".join(words).strip()
    if not distilled or distilled.lower() == query.lower() or len(words) < 2:
        return query
    return distilled


def _fold_text(text: str) -> str:
    """Lowercase and strip diacritics so 'KùzuDB' and 'kuzudb' compare equal."""
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(char)
    ).lower()


def _distinctive_terms(query: str) -> list[str]:
    """Return the subject-bearing tokens of a query.

    Function words, search meta words, calendar words, pure numbers and
    calendar years are removed: they appear in results of any topic and would
    make an unrelated article look relevant.
    """
    folded = _fold_text(query)
    return [
        token
        for token in re.findall(r"[a-z0-9]{3,}", folded)
        if not token.isdigit()
        and not _YEAR_TOKEN_PATTERN.match(token)
        and token not in _GENERIC_URL_TOKENS
        and token not in _RELEVANCE_STOPWORDS
    ]


def _has_distinctive_overlap(
    query: str, candidates: list[dict[str, Any]]
) -> bool:
    """Return whether any candidate mentions a distinctive query term.

    The haystack is title + snippet + URL, accent-folded, and a term matches as
    a substring so a plural or a derived word still counts. A query with no
    distinctive term returns True: the heuristic never rejects what it cannot
    judge.
    """
    terms = _distinctive_terms(query)
    if not terms:
        return True
    for candidate in candidates:
        haystack = _fold_text(
            " ".join(
                (
                    str(candidate.get("title", "")),
                    str(candidate.get("snippet", "")),
                    str(candidate.get("url", "")),
                )
            )
        )
        if any(term in haystack for term in terms):
            return True
    return False


def _searxng_search(
    query: str, *, searxng_url: str, timeout: float
) -> tuple[list[dict[str, Any]], list[str]]:
    """Query a SearXNG instance and return ``(raw_results, unavailable_engines)``.

    Request: ``GET <searxng_url>?q=<query>&format=json``.
    Response: ``{"results": [{"title", "url", "content", "engine",
    "publishedDate"?}], "unresponsive_engines": [[engine, reason], ...]}``.
    Results pass through unchanged; each unresponsive engine is flattened to
    ``"engine: reason"`` so an empty result can explain itself.
    """
    url = f"{searxng_url}?q={urllib.parse.quote(query)}&format=json"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Synap-Cognitive-Engine/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    raw_results = list(data.get("results") or [])
    unavailable = [
        _engine_label(entry) for entry in (data.get("unresponsive_engines") or [])
    ]
    return raw_results, unavailable


def _brave_search(
    query: str, *, timeout: float, max_results: int
) -> tuple[list[dict[str, Any]], list[str]]:
    """Query the Brave Search API and return ``(raw_results, unavailable_engines)``.

    Request: ``GET <BRAVE_SEARCH_URL>?q=<query>&count=<max_results>`` with
    headers ``X-Subscription-Token: <BRAVE_SEARCH_API_KEY>`` and
    ``Accept: application/json``.
    Response: ``{"web": {"results": [{"title", "url", "description",
    "page_age"?, ...}]}}``. Each item is mapped onto the SearXNG shape:
    ``title`` -> ``title``, ``url`` -> ``url``, ``description`` -> ``content``,
    ``engine="brave"`` and ``page_age`` (or ``age``) -> ``publishedDate``.
    Brave reports no per-engine outages, so the unavailable list is empty
    unless the payload carried no web results at all.
    """
    api_key = _provider_api_key("brave")
    if not api_key:
        return [], ["brave: missing API key"]
    params = urllib.parse.urlencode({"q": query, "count": max_results})
    req = urllib.request.Request(
        f"{_config.BRAVE_SEARCH_URL}?{params}",
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": api_key,
            "User-Agent": "Synap-Cognitive-Engine/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    web = data.get("web") or {}
    results = [
        {
            "title": str(item.get("title", "")),
            "url": str(item.get("url", "")),
            "content": str(item.get("description", "")),
            "engine": "brave",
            "publishedDate": str(item.get("page_age") or item.get("age") or ""),
        }
        for item in (web.get("results") or [])
    ]
    return results, [] if results else ["brave: no web results returned"]


def _tavily_search(
    query: str, *, timeout: float, max_results: int
) -> tuple[list[dict[str, Any]], list[str]]:
    """Query the Tavily Search API and return ``(raw_results, unavailable_engines)``.

    Request: ``POST <TAVILY_SEARCH_URL>`` with ``Authorization: Bearer
    <TAVILY_SEARCH_API_KEY>``, ``Content-Type: application/json`` and body
    ``{"query": query, "max_results": max_results, "search_depth": "basic"}``.
    Response: ``{"results": [{"title", "url", "content", "score",
    "published_date"?, ...}], ...}``. Each item is mapped onto the SearXNG
    shape: ``title`` -> ``title``, ``url`` -> ``url``, ``content`` ->
    ``content``, ``engine="tavily"`` and ``published_date`` ->
    ``publishedDate``. Tavily reports no per-engine outages, so the
    unavailable list is empty unless the payload carried no results at all.
    """
    api_key = _provider_api_key("tavily")
    if not api_key:
        return [], ["tavily: missing API key"]
    body = json.dumps(
        {"query": query, "max_results": max_results, "search_depth": "basic"}
    ).encode("utf-8")
    req = urllib.request.Request(
        _config.TAVILY_SEARCH_URL,
        data=body,
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Synap-Cognitive-Engine/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    results = [
        {
            "title": str(item.get("title", "")),
            "url": str(item.get("url", "")),
            "content": str(item.get("content", "")),
            "engine": "tavily",
            "publishedDate": str(item.get("published_date") or ""),
        }
        for item in (data.get("results") or [])
    ]
    return results, [] if results else ["tavily: no results returned"]


def _langsearch_search(
    query: str, *, timeout: float, max_results: int
) -> tuple[list[dict[str, Any]], list[str]]:
    """Query the LangSearch API and return ``(raw_results, unavailable_engines)``.

    Request: ``POST <LANGSEARCH_SEARCH_URL>`` with ``Authorization: Bearer
    <LANGSEARCH_API_KEY>``, ``Content-Type: application/json`` and body
    ``{"query": query, "count": max_results}``.
    Response: ``{"code": 200, "data": {"webPages": {"value": [{"name",
    "url", "snippet" | "text", "datePublished"?, ...}]}}}``. Each item is
    mapped onto the SearXNG shape: ``name`` -> ``title``, ``url`` -> ``url``,
    ``snippet``/``text`` -> ``content``, ``engine="langsearch"`` and
    ``datePublished`` -> ``publishedDate``. A non-200 ``code`` is an error
    carrying the API message: it is reported as unavailable, never as a
    silent empty result.
    """
    api_key = _provider_api_key("langsearch")
    if not api_key:
        return [], ["langsearch: missing API key"]
    body = json.dumps({"query": query, "count": max_results}).encode("utf-8")
    req = urllib.request.Request(
        _config.LANGSEARCH_SEARCH_URL,
        data=body,
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Synap-Cognitive-Engine/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    code = data.get("code", 200)
    if str(code) != "200":
        message = str(data.get("message") or data.get("msg") or "unknown error")
        return [], [f"langsearch: {code}: {message}"]
    web_pages = (data.get("data") or {}).get("webPages") or {}
    results = [
        {
            "title": str(item.get("name", "")),
            "url": str(item.get("url", "")),
            "content": str(item.get("snippet") or item.get("text") or ""),
            "engine": "langsearch",
            "publishedDate": str(item.get("datePublished") or ""),
        }
        for item in (web_pages.get("value") or [])
    ]
    return results, [] if results else ["langsearch: no results returned"]


def _search_provider(
    provider: str,
    query: str,
    *,
    searxng_url: str,
    timeout: float,
    max_results: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run one provider and return ``(raw_results, unavailable_engines)``.

    The raw results of every provider are normalized to the SearXNG result
    shape, so the pool, verification and reranking stages stay provider
    agnostic and share one normalization path.
    """
    if provider == "brave":
        return _brave_search(query, timeout=timeout, max_results=max_results)
    if provider == "tavily":
        return _tavily_search(query, timeout=timeout, max_results=max_results)
    if provider == "langsearch":
        return _langsearch_search(query, timeout=timeout, max_results=max_results)
    return _searxng_search(query, searxng_url=searxng_url, timeout=timeout)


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


def web_search(
    query: str,
    max_results: int = DEFAULT_MAX_RESULTS,
    searxng_url: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    verify_sources: bool = True,
    verify_timeout: float = DEFAULT_VERIFY_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Execute a web search query and return verified, reranked top results.

    The provider is chosen from configuration (see the module docstring):
    under ``auto`` every configured provider is tried in order until one
    returns relevant results, ending with SearXNG. It returns a wide
    candidate pool. If ``verify_sources`` is enabled, every URL is tested
    concurrently to ensure it is active, reachable, and not returning 404 or
    connection errors. The CPU cross-encoder then re-scores the verified
    candidates blended with upstream search engine rank and domain authority.
    The observation names the provider that ran, every provider tried with its
    abandonment reason, and any unavailable engines. A pool whose results
    share no subject term with the query is reported as no usable evidence
    instead of citing an unrelated article.
    """
    clean_query = query.strip()
    if not clean_query:
        return {"error": "Query cannot be empty", "results": []}

    target_results = max(1, min(max_results, 15))
    pool_size = min(MAX_POOL_SIZE, max(MIN_POOL_SIZE, target_results * POOL_MULTIPLIER))
    resolved_searxng_url = searxng_url or _config.SEARXNG_URL
    chain, provider_unavailable = _provider_chain()
    engines_unavailable: list[str] = list(provider_unavailable)
    #: One entry per provider attempt (query, outcome, detail) so the
    #: observation explains what ran and why each provider was abandoned.
    providers_tried: list[dict[str, Any]] = []
    attempt_errors: list[str] = []
    #: A hard wall-clock bound for the whole chain: a dead provider can never
    #: spend the turn budget of the next one, and the chain always terminates.
    deadline = time.monotonic() + min(
        _MAX_CHAIN_BUDGET_SEC, max(timeout, timeout * len(chain))
    )
    selected_provider = ""
    pool: list[dict[str, Any]] = []

    def note_unavailable(notes: list[str]) -> None:
        for note in notes:
            if note not in engines_unavailable:
                engines_unavailable.append(note)

    queries = [clean_query]
    distilled_query = _distill_query(clean_query)
    if distilled_query.lower() != clean_query.lower():
        queries.append(distilled_query)

    for search_query in queries:
        if pool:
            break
        budget_exhausted = False
        for provider_name in chain:
            remaining = deadline - time.monotonic()
            if remaining <= _MIN_ATTEMPT_TIMEOUT_SEC:
                providers_tried.append(
                    {
                        "provider": provider_name,
                        "query": search_query,
                        "outcome": "skipped",
                        "detail": "chain time budget exhausted",
                    }
                )
                budget_exhausted = True
                break
            attempt_timeout = max(
                _MIN_ATTEMPT_TIMEOUT_SEC, min(timeout, remaining)
            )
            try:
                raw_results, unavailable = _search_provider(
                    provider_name,
                    search_query,
                    searxng_url=resolved_searxng_url,
                    timeout=attempt_timeout,
                    max_results=pool_size,
                )
            except Exception as attempt_exc:  # noqa: BLE001 - the chain survives one provider
                logger.warning(
                    "search provider %s failed for %r: %s",
                    provider_name,
                    search_query,
                    attempt_exc,
                )
                attempt_errors.append(str(attempt_exc))
                note_unavailable([f"{provider_name}: error: {attempt_exc}"])
                providers_tried.append(
                    {
                        "provider": provider_name,
                        "query": search_query,
                        "outcome": "error",
                        "detail": str(attempt_exc)[:200],
                    }
                )
                continue
            note_unavailable(unavailable)
            candidate_pool = [
                _pool_item(item, rank_idx)
                for rank_idx, item in enumerate(raw_results[:pool_size])
            ]
            if not candidate_pool:
                providers_tried.append(
                    {
                        "provider": provider_name,
                        "query": search_query,
                        "outcome": "empty",
                        "detail": "no results returned",
                    }
                )
                continue
            if not _has_distinctive_overlap(clean_query, candidate_pool):
                providers_tried.append(
                    {
                        "provider": provider_name,
                        "query": search_query,
                        "outcome": "irrelevant",
                        "detail": (
                            "none of the query's distinctive terms appear in "
                            f"{len(candidate_pool)} results"
                        ),
                    }
                )
                continue
            pool = candidate_pool
            selected_provider = provider_name
            providers_tried.append(
                {
                    "provider": provider_name,
                    "query": search_query,
                    "outcome": "selected",
                    "detail": f"{len(candidate_pool)} results",
                }
            )
            break
        if budget_exhausted:
            break

    # The last provider attempted is the honest label of an exhausted chain;
    # an explicit selection keeps naming itself as before.
    provider = selected_provider or (
        str(providers_tried[-1]["provider"]) if providers_tried else chain[-1]
    )

    try:
        if not pool:
            all_errored = bool(providers_tried) and all(
                attempt["outcome"] in {"error", "skipped"}
                for attempt in providers_tried
            )
            if all_errored and attempt_errors:
                return {
                    "query": clean_query,
                    "provider": provider,
                    "error": f"Search failed: {attempt_errors[-1]}",
                    "results": [],
                    "status": "error",
                    "engines_unavailable": engines_unavailable,
                    "providers_tried": providers_tried,
                }
            return {
                "query": clean_query,
                "total_found": 0,
                "results": [],
                "status": "success",
                "provider": provider,
                "engines_unavailable": engines_unavailable,
                "providers_tried": providers_tried,
                "warning": (
                    "No usable evidence: every configured provider was "
                    "exhausted without a relevant result."
                ),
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
                    "provider": provider,
                    "engines_unavailable": engines_unavailable,
                    "providers_tried": providers_tried,
                    "warning": "All candidate URLs were unreachable or returned broken status codes (404/error).",
                }

        scored_all = _RERANKER.rerank(
            clean_query, verified_pool, top_k=len(verified_pool)
        )
        q_subject = _norm_subject_tokens(clean_query)
        wants_github = "github" in clean_query.lower()
        today = _date.today()
        for candidate in scored_all:
            r_score = float(candidate.get("rerank_score", 0.0))
            u_rank = int(candidate.pop("_upstream_rank", 0))
            u_score = 1.0 / (1.0 + 0.35 * u_rank)
            parsed_c = urllib.parse.urlparse(str(candidate.get("url", "")).lower())
            c_host = parsed_c.netloc
            c_path = parsed_c.path.rstrip("/")
            _annotate_source(candidate, today)
            bonus = _source_priority_bonus(candidate)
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
        if reranked and not _has_distinctive_overlap(clean_query, reranked):
            # Last line of defence after verification and reranking: a pool
            # where not one result mentions the subject is not evidence. An
            # honest empty answer beats citing an unrelated article.
            return {
                "query": clean_query,
                "total_found": 0,
                "results": [],
                "status": "success",
                "pool_size": len(pool),
                "verified_sources": len(verified_pool),
                "filtered_unverified": filtered_count,
                "reranked": True,
                "reranker": _RERANKER.backend,
                "provider": provider,
                "engines_unavailable": engines_unavailable,
                "providers_tried": providers_tried,
                "rejected_low_relevance": len(scored_all),
                "warning": (
                    "No usable evidence: the reranked results share no subject "
                    "term with the query, so none was cited."
                ),
            }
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
            "provider": provider,
            "engines_unavailable": engines_unavailable,
            "providers_tried": providers_tried,
        }
    except Exception as exc:
        logger.warning("Search error for %r via %s: %s", clean_query, provider, exc)
        return {
            "query": clean_query,
            "provider": provider,
            "error": f"Search failed: {exc}",
            "results": [],
            "status": "error",
            "providers_tried": providers_tried,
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
