"""Universe routing and tool-name helpers for the gateway."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Final, Mapping, Sequence

DEFAULT_UNIVERSE: Final[str] = "univ-default"
EXTERNAL_UNIVERSE_PREFIX: Final[str] = "univ-hermes-"
MAX_UNIVERSE_SLUG_CHARS: Final[int] = 48


def _tool_names(schemas: Sequence[Mapping[str, Any]] | None) -> tuple[str, ...]:
    """Return the function names declared by a client in its tool schemas."""
    names: list[str] = []
    for schema in schemas or ():
        function = schema.get("function") if isinstance(schema, Mapping) else None
        if not isinstance(function, Mapping):
            continue
        name = str(function.get("name") or "").strip()
        if name and name not in names:
            names.append(name)
    return tuple(names)


def derive_universe(identifier: str | None) -> str:
    """Derive the universe of a turn from an external client identifier.

    External OpenAI-compatible clients (Hermes, or any other) identify their
    conversation with a session key: the ``X-Synap-Universe`` header (the
    session-affinity header Hermes sends) or the ``user`` field of the request.
    Each key gets its own sanitized, isolated universe so its subgraph in
    KùzuDB and its WAL in DuckDB never contaminate another conversation.

    An identifier that already names a universe (``univ-...``) is honoured
    verbatim; anything else is slugified and prefixed.
    """
    raw = (identifier or "").strip()
    if not raw:
        return DEFAULT_UNIVERSE
    if raw.startswith("univ-"):
        return raw
    slug = re.sub(r"[^A-Za-z0-9]+", "-", raw).strip("-").lower()
    slug = "-".join(part for part in slug.split("-") if part)
    if not slug:
        slug = "session"
    if len(slug) > MAX_UNIVERSE_SLUG_CHARS:
        digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=6).hexdigest()
        slug = f"{slug[: MAX_UNIVERSE_SLUG_CHARS - 13]}-{digest}"
    return f"{EXTERNAL_UNIVERSE_PREFIX}{slug}"
