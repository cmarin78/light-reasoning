"""CPU cross-encoder reranking for Synap.

The bi-encoder retrieval (USearch HNSW) and the lexical web search both
return noisy candidates: semantically close but informationally weak
snippets. This module re-scores the candidates with a **cross-encoder** that
runs entirely on the CPU:

* **ONNX backend** — a quantised cross-encoder (``bge-reranker-base`` or
  ``ms-marco-MiniLM-L-6-v2``) executed with ``onnxruntime`` on the CPU
  execution provider with four intra-op threads. Nothing is ever placed on
  the GPU, so the VRAM budget of the 16 GB card stays untouched.
* **Lexical backend** — a deterministic hybrid score (BM25 token overlap plus
  the Jaccard similarity of character n-grams) used when the ONNX runtime,
  the tokenizer or the model file is unavailable. The system therefore never
  fails in a minimal environment and the ranking stays reproducible.
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Iterable, Mapping, Sequence, overload

logger = logging.getLogger("synap.retrieval.reranker")

__all__ = [
    "CognitiveReranker",
    "RerankCandidate",
    "DEFAULT_MODEL_CANDIDATES",
    "lexical_score",
]

#: Environment variable pointing at the cross-encoder weights.
MODEL_ENV_VAR: Final[str] = "SYNAP_RERANKER_MODEL"

#: Locations searched for a quantised ONNX cross-encoder.
DEFAULT_MODEL_CANDIDATES: Final[tuple[str, ...]] = (
    "./models/reranker/model_quantized.onnx",
    "./models/reranker/model.onnx",
    "./models/bge-reranker-base/onnx/model_quantized.onnx",
    "./models/bge-reranker-base/onnx/model.onnx",
    "./models/ms-marco-MiniLM-L-6-v2/onnx/model_quantized.onnx",
    "./models/ms-marco-MiniLM-L-6-v2/onnx/model.onnx",
    "~/.cache/synap/reranker/model_quantized.onnx",
    "~/.cache/synap/reranker/model.onnx",
)

#: Locations searched for the matching tokenizer.
DEFAULT_TOKENIZER_CANDIDATES: Final[tuple[str, ...]] = (
    "./models/reranker/tokenizer.json",
    "./models/bge-reranker-base/tokenizer.json",
    "./models/ms-marco-MiniLM-L-6-v2/tokenizer.json",
    "~/.cache/synap/reranker/tokenizer.json",
)

#: Maximum number of tokens fed to the cross-encoder.
DEFAULT_MAX_LENGTH: Final[int] = 256

#: Intra-op threads of the ONNX session (the gateway is not thread bound).
DEFAULT_NUM_THREADS: Final[int] = 4

#: BM25 parameters of the lexical fallback.
_BM25_K1: Final[float] = 1.5
_BM25_B: Final[float] = 0.75

#: Weight of the BM25 term in the hybrid lexical score.
_LEXICAL_BM25_WEIGHT: Final[float] = 0.55

#: Weight of the n-gram Jaccard term in the hybrid lexical score.
_LEXICAL_JACCARD_WEIGHT: Final[float] = 0.25

#: Weight of the query-term coverage term in the hybrid lexical score.
_LEXICAL_COVERAGE_WEIGHT: Final[float] = 0.20

#: Character n-gram size of the Jaccard similarity.
_NGRAM_SIZE: Final[int] = 3

_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"[0-9a-z]+")

#: Words that carry no discriminative signal.
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do",
        "does", "for", "from", "how", "in", "is", "it", "of", "on", "or",
        "that", "the", "this", "to", "was", "what", "when", "where", "which",
        "who", "why", "will", "with",
        "de", "la", "el", "en", "un", "una", "unos", "unas", "con", "por",
        "para", "como", "que", "los", "las", "y", "o", "pero", "si", "su",
        "sus", "al", "del", "lo", "me", "te", "se", "nos", "mi", "tu",
        "es", "son", "fue", "era", "muy", "ya", "mas",
    }
)


@dataclass(frozen=True)
class RerankCandidate:
    """A scored candidate of the reranker."""

    index: int
    score: float
    text: str


def _stem(token: str) -> str:
    """Strip the most common English suffixes (a light stemmer)."""
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokenize(text: str) -> list[str]:
    """Return the meaningful, stemmed lowercase tokens of a text."""
    norm = "".join(
        c
        for c in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(c)
    ).lower()
    return [
        _stem(token)
        for token in _TOKEN_PATTERN.findall(norm)
        if token not in _STOPWORDS and len(token) > 1
    ]


def _ngrams(text: str, size: int = _NGRAM_SIZE) -> set[str]:
    """Return the character n-grams of a text."""
    normalised = " ".join(_tokenize(text))
    if len(normalised) <= size:
        return {normalised} if normalised else set()
    return {normalised[index : index + size] for index in range(len(normalised) - size + 1)}


def _bm25(query_tokens: Sequence[str], documents: Sequence[Sequence[str]]) -> list[float]:
    """Score the documents with BM25 over the candidate pool."""
    if not query_tokens or not documents:
        return [0.0] * len(documents)
    total = sum(len(document) for document in documents)
    average = (total / len(documents)) if documents else 0.0
    scores: list[float] = []
    for document in documents:
        frequencies: dict[str, int] = {}
        for token in document:
            frequencies[token] = frequencies.get(token, 0) + 1
        score = 0.0
        for token in query_tokens:
            frequency = frequencies.get(token, 0)
            if not frequency:
                continue
            containing = sum(1 for other in documents if token in other)
            idf = math.log(1.0 + (len(documents) - containing + 0.5) / (containing + 0.5))
            denominator = frequency + _BM25_K1 * (
                1.0 - _BM25_B + _BM25_B * (len(document) / average if average else 1.0)
            )
            score += idf * (frequency * (_BM25_K1 + 1.0)) / (denominator or 1.0)
        scores.append(score)
    return scores


def _jaccard(query: str, document: str) -> float:
    """Return the Jaccard similarity of the character n-grams."""
    query_grams = _ngrams(query)
    document_grams = _ngrams(document)
    if not query_grams or not document_grams:
        return 0.0
    intersection = len(query_grams & document_grams)
    union = len(query_grams | document_grams)
    return intersection / union if union else 0.0


def lexical_score(query: str, documents: Sequence[str]) -> list[float]:
    """Score the documents with the deterministic hybrid lexical model.

    The score blends the BM25 relevance of the candidate pool, the Jaccard
    similarity of the character n-grams and the coverage of the distinct
    query terms.
    """
    if not documents:
        return []
    query_tokens = _tokenize(query)
    document_tokens = [_tokenize(document) for document in documents]
    bm25 = _bm25(query_tokens, document_tokens)
    maximum = max(bm25) if bm25 else 0.0
    query_terms = set(query_tokens)
    scores: list[float] = []
    for index, document in enumerate(documents):
        normalised_bm25 = (bm25[index] / maximum) if maximum > 0 else 0.0
        similarity = _jaccard(query, document)
        coverage = (
            len(query_terms & set(document_tokens[index])) / len(query_terms)
            if query_terms
            else 0.0
        )
        scores.append(
            _LEXICAL_BM25_WEIGHT * normalised_bm25
            + _LEXICAL_JACCARD_WEIGHT * similarity
            + _LEXICAL_COVERAGE_WEIGHT * coverage
        )
    return scores


def _document_text(document: Mapping[str, Any] | str) -> str:
    """Return the text used to score a document."""
    if isinstance(document, str):
        return document
    parts: list[str] = []
    for key in ("title", "snippet", "content", "text", "summary", "name"):
        value = document.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    if not parts:
        parts.append(str(document.get("id", "")))
    return " \n".join(parts)


DEFAULT_HF_RERANKER_REPO: Final[str] = "Xenova/ms-marco-MiniLM-L-6-v2"

_ONNX_RERANKER_CACHE: dict[tuple[str, str, int, int], tuple[Any, Any]] = {}


class CognitiveReranker:
    """Re-scores retrieval candidates with a CPU cross-encoder.

    The class degrades gracefully: when the ONNX runtime, the tokenizer or the
    model file are missing, the deterministic lexical backend is used instead,
    so the ranking never depends on an optional dependency.
    """

    def __init__(
        self,
        model_path: str | None = None,
        *,
        max_length: int = DEFAULT_MAX_LENGTH,
        num_threads: int = DEFAULT_NUM_THREADS,
    ) -> None:
        self.model_path = model_path
        self.max_length = max_length
        self.num_threads = num_threads
        self._session: Any = None
        self._tokenizer: Any = None
        self._backend = "lexical"
        self._load()

    # ------------------------------------------------------------------
    # Backend selection
    # ------------------------------------------------------------------
    def _load(self) -> None:
        """Try to load the ONNX cross-encoder; fall back to the lexical model."""
        try:
            import onnxruntime
            from tokenizers import Tokenizer
        except ImportError:
            logger.debug("onnxruntime/tokenizers unavailable, using the lexical reranker")
            return

        model_file = self._discover(self.model_path, DEFAULT_MODEL_CANDIDATES)
        tokenizer_file = self._discover(None, DEFAULT_TOKENIZER_CANDIDATES)
        if model_file is None or tokenizer_file is None:
            model_file, tokenizer_file = self._discover_hf_cache()
        if model_file is None or tokenizer_file is None:
            logger.debug("no local cross-encoder found, using the lexical reranker")
            return
        cache_key = (model_file, tokenizer_file, self.max_length, self.num_threads)
        cached = _ONNX_RERANKER_CACHE.get(cache_key)
        if cached is not None:
            self._session, self._tokenizer = cached
            self._backend = "onnx"
            return
        try:
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = self.num_threads
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = onnxruntime.InferenceSession(
                model_file,
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            tokenizer = Tokenizer.from_file(tokenizer_file)
            tokenizer.enable_truncation(max_length=self.max_length)
            tokenizer.enable_padding()
            _ONNX_RERANKER_CACHE[cache_key] = (session, tokenizer)
            self._session = session
            self._tokenizer = tokenizer
            self._backend = "onnx"
        except Exception as error:  # pragma: no cover - depends on the model file
            logger.warning("could not load the ONNX reranker (%s), using the lexical one", error)
            self._session = None
            self._tokenizer = None
            self._backend = "lexical"

    @staticmethod
    def _discover_hf_cache() -> tuple[str | None, str | None]:
        """Resolve a cached ONNX cross-encoder from the local HuggingFace hub cache."""
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            return None, None
        for filename in ("onnx/model_quantized.onnx", "onnx/model.onnx"):
            try:
                model_file = hf_hub_download(
                    DEFAULT_HF_RERANKER_REPO,
                    filename=filename,
                    local_files_only=True,
                )
                tok_file = hf_hub_download(
                    DEFAULT_HF_RERANKER_REPO,
                    filename="tokenizer.json",
                    local_files_only=True,
                )
                return model_file, tok_file
            except Exception:
                continue
        return None, None

    @staticmethod
    def _discover(explicit: str | None, candidates: Iterable[str]) -> str | None:
        """Return the first existing model or tokenizer file."""
        if explicit:
            path = Path(os.path.expanduser(explicit))
            return str(path) if path.is_file() else None
        for candidate in candidates:
            path = Path(os.path.expanduser(candidate))
            if path.is_file():
                return str(path)
        return None

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    @property
    def backend(self) -> str:
        """The active backend: ``"onnx"`` or ``"lexical"``."""
        return self._backend

    @property
    def is_cross_encoder(self) -> bool:
        """Whether the neural cross-encoder is active."""
        return self._backend == "onnx"

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return the relevance score of every document."""
        if not documents:
            return []
        if self._session is not None and self._tokenizer is not None:
            try:
                return self._onnx_scores(query, list(documents))
            except Exception as error:  # pragma: no cover - runtime dependent
                logger.warning("ONNX scoring failed (%s), using the lexical reranker", error)
                self._backend = "lexical"
        return lexical_score(query, list(documents))

    def _onnx_scores(self, query: str, documents: list[str]) -> list[float]:  # pragma: no cover
        """Score the documents with the ONNX cross-encoder."""
        import numpy as np

        encodings = self._tokenizer.encode_batch(
            [(query, document) for document in documents]
        )
        input_names = {model_input.name for model_input in self._session.get_inputs()}
        feed: dict[str, Any] = {}
        for name in ("input_ids", "attention_mask", "token_type_ids"):
            if name not in input_names:
                continue
            if name == "input_ids":
                feed[name] = np.array([encoding.ids for encoding in encodings], dtype=np.int64)
            elif name == "attention_mask":
                feed[name] = np.array(
                    [encoding.attention_mask for encoding in encodings], dtype=np.int64
                )
            else:
                feed[name] = np.array(
                    [encoding.type_ids for encoding in encodings], dtype=np.int64
                )
        outputs = self._session.run(None, feed)
        logits = np.asarray(outputs[0]).reshape(len(documents), -1)[:, 0]
        return [float(value) for value in logits]

    def rerank_indices(
        self,
        query: str,
        documents: Sequence[str],
        top_k: int = 3,
    ) -> list[int]:
        """Return the indices of the best documents, most relevant first."""
        if not documents:
            return []
        scores = self.score(query, list(documents))
        order = sorted(range(len(documents)), key=lambda index: (-scores[index], index))
        if top_k <= 0:
            return order
        return order[:top_k]

    @overload
    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_k: int = 3,
    ) -> list[str]: ...

    @overload
    def rerank(
        self,
        query: str,
        documents: Sequence[Mapping[str, Any]],
        top_k: int = 3,
    ) -> list[dict[str, Any]]: ...

    def rerank(
        self,
        query: str,
        documents: Sequence[str] | Sequence[Mapping[str, Any]],
        top_k: int = 3,
    ) -> list[str] | list[dict[str, Any]]:
        """Re-score the documents and return the best ones.

        Mapping documents are returned enriched with a ``rerank_score`` key;
        plain strings are returned unchanged.
        """
        if not documents:
            return []
        texts = [
            document if isinstance(document, str) else _document_text(document)
            for document in documents
        ]
        scores = self.score(query, texts)
        order = sorted(range(len(documents)), key=lambda index: (-scores[index], index))
        if top_k > 0:
            order = order[:top_k]
        if isinstance(documents[0], str):
            return [str(documents[index]) for index in order]
        ranked: list[dict[str, Any]] = []
        for index in order:
            document = dict(documents[index])  # type: ignore[arg-type]
            document["rerank_score"] = round(float(scores[index]), 6)
            ranked.append(document)
        return ranked

    def rerank_timed(
        self,
        query: str,
        documents: Sequence[str] | Sequence[Mapping[str, Any]],
        top_k: int = 3,
    ) -> tuple[list[str] | list[dict[str, Any]], float]:
        """Re-score the documents and report the elapsed time in milliseconds."""
        started = time.perf_counter()
        ranked = self.rerank(query, documents, top_k)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return ranked, elapsed_ms
