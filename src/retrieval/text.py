"""Tokenization shared by the embedder and the retrieval reranking."""

from __future__ import annotations

import re
from typing import Final

__all__ = ["STOPWORDS", "TOKEN_PATTERN"]

TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_]+")

#: Common Spanish and English stop-words that produce spurious hash overlaps.
STOPWORDS: Final[frozenset[str]] = frozenset({
    "a", "an", "the", "in", "on", "at", "by", "for", "with", "about", "against",
    "between", "into", "through", "during", "before", "after", "above", "below",
    "to", "from", "up", "down", "of", "off", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "can",
    "will", "just", "don", "should", "now", "de", "la", "el", "en", "un", "una",
    "unos", "unas", "con", "por", "para", "como", "que", "los", "las", "y", "o",
    "pero", "si", "su", "sus", "al", "del", "lo", "me", "te", "se", "nos", "mi",
    "tu", "es", "son", "fue", "era", "das", "dame", "quiero",
})
