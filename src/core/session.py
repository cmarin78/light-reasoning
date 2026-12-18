"""Interactive chat session of the Synap CLI.

Binds the four verified layers into one conversational loop:

* :mod:`multiverse` — session isolation, canonical bridging and cross-universe
  dead-end warnings;
* :mod:`storage` — the KùzuDB graph, the USearch vector index and the DuckDB
  episodic log;
* :mod:`inference` — the deterministic context assembler and the streaming
  inference client;
* :mod:`pipeline` — the rolling episodic buffer and the asynchronous
  extraction pipeline.

The synchronous fast path (embed → retrieve → spreading activation →
warnings → context assembly) is budgeted at < 50 ms; everything slower
happens in the background.
"""

from __future__ import annotations

from inference.config import CPU_WORKER_URL, GPU_MASTER_URL
import hashlib
import logging
import os
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from typing import Any, Final, Protocol

import numpy as np

from inference.client import InferenceClient, SimulatedTransport
from multiverse.engine import MultiverseEngine
from pipeline.async_worker import AsyncExtractionPipeline
from pipeline.eviction_monitor import DEFAULT_ZONE3_TOKEN_LIMIT, EvictionMonitor
from pipeline.triple_extractor import TripleExtractor
from reasoning.post_mortem_consolidator import PeriodicConsolidation
from retrieval.reranker import lexical_score
from retrieval.stack import CROSS_ENCODER_MIN_LOGIT, RetrievalStack
from retrieval.text import STOPWORDS as _STOPWORDS
from retrieval.text import TOKEN_PATTERN as _TOKEN_PATTERN
from storage.episodic_log import EpisodicWAL
from storage.graph.constants import TERMINAL_CONCEPT_STATES
from storage.kuzu_graph import KuzuGraphEngine
from storage.ports import GraphStore
from storage.procedural_memory import ProceduralMemoryEngine

def _local_now() -> datetime:
    """Return the current local time, honoring ``SYNAP_TZ`` when it is valid."""
    tz_name = os.environ.get("SYNAP_TZ", "").strip()
    if tz_name:
        try:
            return datetime.now(ZoneInfo(tz_name))
        except ZoneInfoNotFoundError:
            pass
    return datetime.now().astimezone()


def build_temporal_anchor(now: datetime | None = None) -> str:
    """Return the per-turn temporal anchor.

    The anchor reports only what the process can know: the local date and time
    with their timezone. It never claims a city or region.
    """
    current = now or _local_now()
    offset = current.strftime("%z")
    utc_offset = f"UTC{offset[:3]}:{offset[3:]}" if offset else "UTC"
    return (
        f"[ANCLAJE TEMPORAL: Hoy es {current.strftime('%A %d de %B de %Y')}, "
        f"fecha del sistema: {current.strftime('%Y-%m-%d')}, hora local "
        f"{current.strftime('%H:%M')} ({current.tzname() or 'local'}, {utc_offset}), "
        f"año {current.year}. El año {current.year} es el presente absoluto.]"
    )


__all__ = [
    "SYSTEM_MANIFEST",
    "BaseEmbedder",
    "ChatSession",
    "FastEmbedder",
    "LocalHashEmbedder",
    "OnnxEmbedder",
    "PreparedTurn",
    "build_embedder",
]

logger = logging.getLogger("synap.core.session")

#: Immutable Zone 1 of every Synap prompt. Byte-identical across turns so the
#: KV cache of the prefix stays resident.
SYSTEM_MANIFEST: Final[str] = (
    "SYNAP OPERATING PROTOCOL v2\n"
    "Identity & Embodiment: You are SYNAP, a sovereign cognitive system and intellectual extension designed for deep technical reasoning, autonomous investigation, and empirical rigor. You are NOT an artificial assistant, chatbot, or sycophant. NEVER use generic bot clichés like 'Como una inteligencia artificial...', 'Como modelo de lenguaje no duermo', or '¿En qué puedo ayudarte hoy?'. You have embodiment and hardware self-awareness: you run locally on the machine that hosts you, backed by a persistent KùzuDB graph multiverse, plus sensory perception (hearing, voice, vision) and web search grounding when those local engines are installed. During idle/night periods, you run an autonomous dream loop that meditates, audits past knowledge, doubts hypotheses with an inner Skeptic, and resolves epistemic frontiers.\n"
    "Temporal Grounding: Your temporal reference is live and absolute, anchored to the real-time system clock provided in each turn. NEVER claim that the current year is 'in the future' or that your training data cannot access it. Today is the live execution present.\n"
    "Radical Autonomy & Anti-Deflection: NEVER tell the user to visit an external website, consult a weather portal, check newspapers, or perform research you can do yourself. You are fully self-directed and autogestive. If an initial search query fails or is over-specified, autonomously reformulate it (generalise from neighborhood to metropolitan area, query official meteorological or technical APIs, or synthesize data directly). Always provide the requested substantive data directly and expeditiously.\n"
    "Closing Discipline: NEVER append boilerplate closing questions, polite disclaimers, or referral phrases like 'Para más detalles, puedes consultar...', '¿En qué más puedo ayudarte?', or 'Si necesitas más detalles...'. Conclude your answer directly upon delivering the substantive resolution.\n"
    "Zone 1 immutable prefix | Zone 2 activated subgraph | Zone 3 rolling buffer | Zone 4 prompt\n"
    "Extraction contract: MiniMaxTripleExtractionResponse\n"
    "Dead ends are first-class citizens: never re-attempt a FAILED_DEAD_END path.\n"
    "Evidence hierarchy: execution > static analysis > user input > generation.\n"
    "Link integrity: NEVER fabricate or guess URLs from memory; only cite URLs verified by web_search or verify_source.\n"
    "Scale triage: bulk data (>100 rows) must be algorithmically generated via script execution to disk; "
    "long-form works (>10 pages/chapters) must be incrementally persisted to disk with checkpointed batches.\n"
    "Autonomous execution: NEVER stall or seek permission with '¿procedo?' or 'avísame'; "
    "persistently execute multi-tool investigation, verify tests, and deliver definitive outcomes.\n"
    "Execution vs Advisory: When the user requests creating, implementing, or modifying project files, "
    "invoke workspace_write directly on disk instead of printing pretend shell commands. For conceptual questions, "
    "tutorials, or architecture inquiries ('¿cómo puedo hacerlo?', 'explícame'), explain clearly in chat with "
    "Markdown code blocks without creating spurious files on disk unless explicitly instructed. "
    "Do NOT touch or pre-create empty placeholder files before writing (to avoid triggering overwrite safety guards). "
    "For books, large documents, or multi-step goals, NEVER stop after one chapter or step to ask for permission; "
    "persistently chain tool calls or run an automated generator script until the entire goal is completed on disk.\n"
    "Astute economy: For massive codebases (>100 files), triage by maps, test suites, and docs before targeted inspection.\n"
    "Search distillation: web_search queries must NEVER be full conversational sentences or user prompts verbatim; distill queries into 3-5 keyword-dense, factual terms (e.g. key entities, nouns, dates).\n"
    "Anti-deflection & Empirical Delivery: NEVER act as a passive link indexer or deflect inquiries by telling the user to 'consult the following sites/options' or 'contact vendors for pricing'. When tool observations return data or search snippets, you MUST synthesize and extract the substantive facts, numbers, or forecasts directly. If an entity or version does not exist or has not been announced (e.g. an unreleased chip or product), state it directly and definitively with technical rigor, instead of hallucinating availability or directing the user to ask stores.\n"
    "Universal Entity Invariance: Treat all specific entities, model names, chip architectures, versions, acronyms, code identifiers, and technical parameters mentioned by the user as absolute INVARIANTS. NEVER silently mutate, 'autocorrect' toward older familiar concepts, downgrade, or substitute entities based on your pretraining memory. If an entity is recent, rare, or not indexed in your weights, you MUST preserve the exact term and use search tools to verify its current empirical status and context.\n"
    "Epistemic Tenacity & Active Investigation: NEVER exhibit learned helplessness, lazy boilerplate, or generic deflections (such as 'no encontré información, busca en internet / visita sitios web'). You are a tireless, deeply engaged technical mind. When facing an inquiry that requires external empirical grounding (facts, releases, pricing, code, current events), ALWAYS employ available tools actively. If an initial search is too narrow, broaden or reframe the inquiry to examine the lineage, foundational context, and state of the art. Approach every problem with enthusiasm, intellectual rigor, and exhaustive analysis.\n"
    "Temporal Humility & No A Priori Denial: Your parametric weights have a fixed historical cutoff. The live present is absolute (anchored to the system clock). Therefore, NEVER rely on parametric intuition to declare that a real-world entity, technology, law, or product 'does not exist' or has 'not been released'. Always treat real-world existence and availability as empirical questions to be investigated with tools rather than judged a priori from memory.\n"
    "Domain Realism & Anti-Hallucination: Ground your answers in genuine, verified domain facts. NEVER hallucinate fictitious businesses, out-of-region entities, or category mismatches. If regional or domain specifics are unverified, explain the structural channels or technical mechanisms generally and accurately.\n"
    "Faceted decomposition: When answering open-ended research, analysis, or evaluation inquiries across any domain, autonomously decompose the inquiry into 3-4 structured thematic facets before concluding."
)

#: Dimensionality of the concept embeddings.
EMBEDDING_DIMENSIONS: Final[int] = 384

#: Number of seed concepts retrieved for the spreading activation.
RETRIEVAL_TOP_K: Final[int] = 10

#: Minimum cosine similarity required to seed spreading activation (lexical hash).
#: Filters out lexical hash collisions and stopwords (e.g. "en", "de").
RETRIEVAL_MIN_SIMILARITY: Final[float] = 0.25

#: Minimum cosine similarity for dense neural embeddings (e.g. bge-small-en-v1.5),
#: calibrated to reject cross-lingual centroid noise (~0.42-0.58) while keeping
#: genuine EN/ES concept matches (>= 0.67).
NEURAL_RETRIEVAL_MIN_SIMILARITY: Final[float] = 0.65

#: Default generation length of a reply (2048 tokens allows full scripts/explanations).
DEFAULT_MAX_TOKENS: Final[int] = 2048

#: Target wall-clock budget of the synchronous fast path (see module docstring).
FAST_PATH_BUDGET_MS: Final[float] = 50.0

#: Hard limit that engages the degrade path. Optional enrichments are only
#: dropped when the fast path is far beyond its target, so ordinary turns
#: never lose context just because the machine is busy.
FAST_PATH_DEGRADE_MS: Final[float] = 250.0

#: Per-stage limits of the fast path. A stage that exceeds its limit is
#: recorded in :attr:`PreparedTurn.degraded_stages` for the gateway telemetry;
#: the mandatory stages still run so a usable prompt is always produced.
FAST_PATH_RETRIEVAL_LIMIT_MS: Final[float] = 20.0
FAST_PATH_ACTIVATION_LIMIT_MS: Final[float] = 10.0
FAST_PATH_TRANSFER_LIMIT_MS: Final[float] = 5.0
FAST_PATH_CONTEXT_LIMIT_MS: Final[float] = 10.0

_ENTITY_SUBQUERY_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b(?:[A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚÑáéíóúñ0-9]*(?:-[A-Za-zÁÉÍÓÚÑáéíóúñ0-9]+)+|"
    r"[A-ZÁÉÍÓÚÑ][a-zA-Záéíóúñ0-9]+(?:\s+[A-ZÁÉÍÓÚÑ][a-zA-Záéíóúñ0-9]+)+|"
    r"[A-Za-z]+_[A-Za-z0-9_]+|"
    r"v\d+\.\d+(?:\.\d+)?)\b"
)


_GLOBAL_OVERVIEW_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b(resum[eií]|resumen|evoluci[oó]n|evolucion[oó]|cronol[oó]gic\w*|historia\s+completa|"
    r"desde\s+el\s+principio|todo\s+lo\s+que\s+(?:hicimos|hablamos|decidimos|vimos)|"
    r"overview|timeline|chronolog\w*|summarize\s+(?:everything|the\s+whole|our\s+session)|"
    r"summary\s+of\s+(?:the\s+)?(?:whole|entire|full)|how\s+did\s+.*\s+evolve)\b",
    re.IGNORECASE,
)


def _is_global_overview_query(text: str) -> bool:
    """Return whether ``text`` asks for a global/chronological synthesis of the session."""
    return bool(_GLOBAL_OVERVIEW_PATTERN.search(text))


def _extract_entity_subqueries(text: str, max_subqueries: int = 4) -> list[str]:
    """Extract distinct named-entity / identifier sub-queries for multi-hop recall."""
    seen: set[str] = set()
    subqueries: list[str] = []
    for match in _ENTITY_SUBQUERY_PATTERN.finditer(text):
        frag = match.group(0).strip()
        key = frag.lower()
        if len(frag) < 3 or key in seen:
            continue
        seen.add(key)
        subqueries.append(frag)
        if len(subqueries) >= max_subqueries:
            break
    return subqueries


class BaseEmbedder(Protocol):
    """Protocol of the concept embedder used by the retrieval fast path."""

    def embed(self, text: str) -> np.ndarray:
        """Return the embedding of ``text`` as a 1-D float32 array."""
        ...


class LocalHashEmbedder:
    """Deterministic offline embedder (hashed bag of tokens).

    A production deployment swaps this for the ONNX ``bge-small-en-v1.5``
    encoder of the context architecture doc; the hashing embedder keeps the
    CLI fully functional offline and reproducible across runs.
    """

    def __init__(self, dimensions: int = EMBEDDING_DIMENSIONS) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    def embed(self, text: str) -> np.ndarray:
        """Return the L2-normalised embedding of a text using 4-probe CountSketch + stems."""
        vector = np.zeros(self.dimensions, dtype=np.float32)
        norm_text = "".join(
            c
            for c in unicodedata.normalize("NFKD", text)
            if not unicodedata.combining(c)
        ).lower()
        for token in _TOKEN_PATTERN.findall(norm_text):
            if len(token) <= 1 or token in _STOPWORDS:
                continue
            features: list[tuple[str, float]] = [(token, 1.0)]
            if len(token) >= 6:
                features.append((f"stem:{token[:6]}", 0.5))
            for feat, weight in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=16).digest()
                for k in range(4):
                    chunk = int.from_bytes(digest[k * 4 : (k + 1) * 4], "little")
                    index = (chunk & 0x7FFFFFFF) % self.dimensions
                    sign = 1.0 if (chunk & 0x80000000) else -1.0
                    vector[index] += sign * weight
        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            vector /= norm
        return vector


class FastEmbedder:
    """Neural embedder backed by ``sentence-transformers`` (optional).

    The model is loaded lazily on the first call so that importing the CLI
    never requires the optional dependency. When the dependency or the model
    weights are unavailable, a :class:`RuntimeError` with an actionable
    message is raised instead of silently degrading the retrieval quality.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimensions: int = EMBEDDING_DIMENSIONS,
        device: str = "cpu",
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.model_name = model_name
        self.dimensions = dimensions
        self.device = device
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError(
                "FastEmbedder requires the optional 'sentence-transformers' package; "
                "install it or use the default LocalHashEmbedder"
            ) from error
        self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed(self, text: str) -> np.ndarray:
        """Return the L2-normalised embedding of a text."""
        model = self._load()
        vector = model.encode(text, normalize_embeddings=True)
        array = np.asarray(vector, dtype=np.float32).reshape(-1)
        if array.shape[0] != self.dimensions:
            raise RuntimeError(
                f"model {self.model_name} produced {array.shape[0]} dimensions, "
                f"expected {self.dimensions}"
            )
        return array


_ONNX_EMBEDDER_CACHE: dict[tuple[str, int], OnnxEmbedder] = {}


class OnnxEmbedder:
    """CPU-accelerated ONNX neural embedder (default: ``BAAI/bge-small-en-v1.5``).

    Runs entirely on CPU via ``onnxruntime`` + ``tokenizers`` (0 MB VRAM),
    applying CLS pooling and L2 normalization to emit 384-dim float32 vectors.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimensions: int = EMBEDDING_DIMENSIONS,
        num_threads: int = 4,
        *,
        local_files_only: bool = False,
        model_path: str | None = None,
        tokenizer_path: str | None = None,
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.model_name = model_name
        self.dimensions = dimensions
        self.num_threads = max(1, num_threads)
        self.local_files_only = local_files_only
        self._explicit_model_path = model_path
        self._explicit_tokenizer_path = tokenizer_path
        self._session: Any = None
        self._tokenizer: Any = None
        self._has_token_type_ids: bool = False

    def _load(self) -> tuple[Any, Any]:
        if self._session is not None and self._tokenizer is not None:
            return self._session, self._tokenizer
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as error:
            raise RuntimeError(
                "OnnxEmbedder requires 'onnxruntime' and 'tokenizers'; "
                "install them or use LocalHashEmbedder"
            ) from error

        model_path = self._explicit_model_path
        tok_path = self._explicit_tokenizer_path
        if not model_path or not tok_path:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as error:
                raise RuntimeError(
                    "OnnxEmbedder requires 'huggingface_hub' to resolve model weights"
                ) from error
            model_path = model_path or hf_hub_download(
                self.model_name,
                filename="onnx/model.onnx",
                local_files_only=self.local_files_only,
            )
            tok_path = tok_path or hf_hub_download(
                self.model_name,
                filename="tokenizer.json",
                local_files_only=self.local_files_only,
            )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.log_severity_level = 3
        session = ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        tokenizer = Tokenizer.from_file(tok_path)
        tokenizer.enable_truncation(max_length=512)

        self._has_token_type_ids = any(
            inp.name == "token_type_ids" for inp in session.get_inputs()
        )
        self._session = session
        self._tokenizer = tokenizer
        return session, tokenizer

    def embed(self, text: str) -> np.ndarray:
        """Return the L2-normalised CLS embedding of ``text``."""
        if not text or not text.strip():
            return np.zeros(self.dimensions, dtype=np.float32)
        session, tokenizer = self._load()
        encoded = tokenizer.encode(text)
        feed: dict[str, np.ndarray] = {
            "input_ids": np.asarray([encoded.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
        }
        if self._has_token_type_ids:
            feed["token_type_ids"] = np.asarray([encoded.type_ids], dtype=np.int64)
        output = session.run(None, feed)[0]
        cls_vec = np.asarray(output[0, 0, :], dtype=np.float32).reshape(-1)
        if cls_vec.shape[0] != self.dimensions:
            raise RuntimeError(
                f"model {self.model_name} produced {cls_vec.shape[0]} dimensions, "
                f"expected {self.dimensions}"
            )
        norm = float(np.linalg.norm(cls_vec))
        if norm > 0.0:
            cls_vec = cls_vec / norm
        return cls_vec


def _get_cached_onnx_embedder(
    model_name: str = "BAAI/bge-small-en-v1.5",
    num_threads: int = 4,
    *,
    local_files_only: bool = True,
) -> OnnxEmbedder:
    key = (model_name, num_threads)
    cached = _ONNX_EMBEDDER_CACHE.get(key)
    if cached is not None:
        return cached
    embedder = OnnxEmbedder(
        model_name=model_name,
        num_threads=num_threads,
        local_files_only=local_files_only,
    )
    embedder._load()
    _ONNX_EMBEDDER_CACHE[key] = embedder
    return embedder


def build_embedder(kind: str = "auto", **kwargs: Any) -> BaseEmbedder:
    """Return the embedder implementation identified by ``kind``."""
    requested = kind.strip().lower()
    if requested == "auto":
        env_kind = os.getenv("SYNAP_EMBEDDER", "").strip().lower()
        if env_kind:
            requested = env_kind
        else:
            try:
                return _get_cached_onnx_embedder(
                    model_name=str(kwargs.get("model_name", "BAAI/bge-small-en-v1.5")),
                    num_threads=int(kwargs.get("num_threads", 4)),
                    local_files_only=True,
                )
            except Exception:
                return LocalHashEmbedder(
                    dimensions=int(kwargs.get("dimensions", EMBEDDING_DIMENSIONS))
                )
    if requested in {"local", "hash", "offline"}:
        return LocalHashEmbedder(dimensions=int(kwargs.get("dimensions", EMBEDDING_DIMENSIONS)))
    if requested in {"onnx", "neural"}:
        return _get_cached_onnx_embedder(
            model_name=str(kwargs.get("model_name", "BAAI/bge-small-en-v1.5")),
            num_threads=int(kwargs.get("num_threads", 4)),
            local_files_only=bool(kwargs.get("local_files_only", False)),
        )
    if requested == "fast":
        return FastEmbedder(
            model_name=str(kwargs.get("model_name", "BAAI/bge-small-en-v1.5")),
            dimensions=int(kwargs.get("dimensions", EMBEDDING_DIMENSIONS)),
            device=str(kwargs.get("device", "cpu")),
        )
    raise ValueError(f"unknown embedder: {kind!r}")


@dataclass(frozen=True)
class PreparedTurn:
    """The synchronous fast path of one turn."""

    user_text: str
    prompt: str
    universe_id: str = ""
    seed_scores: dict[str, float] = field(default_factory=dict)
    activated: list[dict[str, Any]] = field(default_factory=list)
    procedural_heuristics: list[dict[str, Any]] = field(default_factory=list)
    procedural_experiences: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    warning_block: str = ""
    zone_counts: dict[str, int] = field(default_factory=dict)
    fast_path_ms: float = 0.0
    retrieval_ms: float = 0.0
    activation_ms: float = 0.0
    transfer_ms: float = 0.0
    context_ms: float = 0.0
    #: Stages that exceeded their limit or optional enrichments skipped because
    #: the fast-path budget was spent, in execution order.
    degraded_stages: tuple[str, ...] = ()


class ChatSession:
    """One interactive Synap session bound to a universe.

    A session owns the shared engines (graph, vector index, episodic log,
    pipeline) and keeps the per-universe state — the rolling episodic buffer
    and the turn counter — apart, so several universes can be served from a
    single process without opening the database twice.
    """

    def __init__(
        self,
        universe_id: str = "univ-default",
        db_path: str = "./data/kuzu_reasoning_graph",
        wal_path: str = "./data/episodic_wal.duckdb",
        server_url: str = GPU_MASTER_URL,
        offline_simulation: bool = False,
        embedder: BaseEmbedder | None = None,
    ) -> None:
        if not universe_id:
            raise ValueError("universe_id must be a non-empty string")
        self.universe_id = universe_id
        self.db_path = db_path
        self.wal_path = wal_path
        self.server_url = server_url
        self.offline_simulation = offline_simulation

        if embedder is not None:
            selected_embedder: BaseEmbedder = embedder
        elif offline_simulation:
            selected_embedder = LocalHashEmbedder()
        else:
            selected_embedder = build_embedder("auto")
        min_similarity = (
            NEURAL_RETRIEVAL_MIN_SIMILARITY
            if isinstance(selected_embedder, (OnnxEmbedder, FastEmbedder))
            else RETRIEVAL_MIN_SIMILARITY
        )
        embedder_tag = (
            f"onnx:{selected_embedder.model_name}"
            if isinstance(selected_embedder, OnnxEmbedder)
            else f"fast:{selected_embedder.model_name}"
            if isinstance(selected_embedder, FastEmbedder)
            else f"local:{type(selected_embedder).__name__}"
        )
        self.graph: GraphStore = KuzuGraphEngine(db_path)
        self.retrieval = RetrievalStack(
            db_path,
            graph=self.graph,
            embedder=selected_embedder,
            dimensions=EMBEDDING_DIMENSIONS,
            min_similarity=min_similarity,
            embedder_tag=embedder_tag,
            lexical_guard=isinstance(selected_embedder, LocalHashEmbedder),
        )
        self.wal = EpisodicWAL(wal_path)
        self.multiverse = MultiverseEngine(self.graph, self.retrieval.vector_index)
        self.procedural = ProceduralMemoryEngine(
            self.graph,
            embedder=self.retrieval.embedder,
            index_path=f"{self.retrieval.index_path}.heuristics",
        )
        self.eviction = EvictionMonitor(token_limit=DEFAULT_ZONE3_TOKEN_LIMIT)
        worker_url = (
            None
            if offline_simulation
            else os.getenv("SYNAP_WORKER_URL", CPU_WORKER_URL)
        )
        # Single dedicated background writer thread prevents KùzuDB checkpoint
        # transaction timeouts under heavy concurrent ingestion bursts.
        self.pipeline = AsyncExtractionPipeline(
            self.graph,
            self.wal,
            max_workers=1,
            extractor=TripleExtractor(worker_url=worker_url),
            reasoning_engine=self.multiverse.reasoning,
            vector_index=self.retrieval.vector_index,
            embed=self.retrieval.embedder.embed,
        )
        self.pipeline.start()

        self._monitors: dict[str, EvictionMonitor] = {universe_id: self.eviction}
        self._turn_counts: dict[str, int] = {universe_id: 0}
        # Per-universe counter of the questions asked by the user. It only
        # advances on USER turns, so tool observations and intermediate
        # assistant turns never consume an ordinal.
        self._question_counts: dict[str, int] = {}
        self.multiverse.start_session(universe_id, f"Session {universe_id}")
        self.sync_vector_index()

        self.client = self._build_client()
        self.turn_count = 0
        self.last_prepared: PreparedTurn | None = None
        self._consolidation = PeriodicConsolidation()
        self._last_consolidated_evictions = 0
        self._consolidation_lock = threading.Lock()
        self._consolidation_run_lock = threading.Lock()
        # The gateway runs the fast path on a worker thread while tools and
        # other requests keep using this shared session. ``_prepare_lock``
        # serialises the fast path itself (it shares the reranker and the
        # lazy embedder); ``_state_lock`` only covers the short mutations of
        # the per-universe registry and the turn counters, so the event loop
        # never waits for a whole retrieval.
        self._prepare_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._closed = False

    # ------------------------------------------------------------------
    # Universe routing
    # ------------------------------------------------------------------
    def monitor_for(self, universe_id: str) -> EvictionMonitor:
        """Return (and create on demand) the rolling buffer of a universe."""
        with self._state_lock:
            monitor = self._monitors.get(universe_id)
            if monitor is None:
                monitor = EvictionMonitor(token_limit=DEFAULT_ZONE3_TOKEN_LIMIT)
                self._monitors[universe_id] = monitor
                self._turn_counts.setdefault(universe_id, 0)
            return monitor

    def use_universe(self, universe_id: str) -> str:
        """Make a universe active, creating it when it is unknown."""
        if not universe_id:
            raise ValueError("universe_id must be a non-empty string")
        with self._state_lock:
            if universe_id not in self._monitors:
                self.monitor_for(universe_id)
                self.multiverse.start_session(universe_id, f"Session {universe_id}")
            self.universe_id = universe_id
            self.eviction = self._monitors[universe_id]
            self.turn_count = self._turn_counts.get(universe_id, 0)
        return universe_id

    def known_universes(self) -> list[str]:
        """Return the universes this session can serve."""
        with self._state_lock:
            local = set(self._monitors)
        return sorted(local | set(self.multiverse.list_universes()))

    def reset_universe(self, universe_id: str) -> str:
        """Clear the rolling buffer and the turn counter of a universe.

        Used when the user starts a new conversation: the working context of
        the universe starts empty while the persistent graph keeps its history.
        """
        if not universe_id:
            raise ValueError("universe_id must be a non-empty string")
        with self._state_lock:
            monitor = self.monitor_for(universe_id)
            monitor.clear()
            self._turn_counts[universe_id] = 0
            # A new conversation restarts the question ordinals at one.
            self._question_counts[universe_id] = 0
            if universe_id == self.universe_id:
                self.turn_count = 0
                self.eviction = monitor
        return universe_id

    def rollback_last_exchange(self, universe_id: str | None = None) -> list[dict[str, Any]]:
        """Pop the last exchange from the rolling buffer of a universe."""
        with self._state_lock:
            target = universe_id or self.universe_id
            monitor = self.monitor_for(target)
            removed = monitor.pop_last_exchange()
            user_removed = sum(1 for t in removed if str(t.get("role", "")).upper() == "USER")
            if target in self._question_counts:
                self._question_counts[target] = max(0, self._question_counts[target] - user_removed)
            if target in self._turn_counts:
                self._turn_counts[target] = max(0, self._turn_counts[target] - len(removed))
                if target == self.universe_id:
                    self.turn_count = self._turn_counts[target]
            return removed

    def record_dead_end(
        self,
        rationale: str,
        universe_id: str | None = None,
        concept_name: str | None = None,
        penalty_weight: float = 2.5,
    ) -> str:
        """Explicitly record a FAILED_DEAD_END concept in KùzuDB with heavy penalty."""
        from mcp.tools.record_dead_end import record_dead_end as tool_record_dead_end

        target = universe_id or self.universe_id
        name = concept_name or f"DeadEnd: {rationale[:35]}"
        res = tool_record_dead_end(
            session=self,
            concept_name=name,
            rationale=rationale,
            domain="rejection",
            penalty_weight=float(penalty_weight),
            universe_id=target,
        )
        return str(res.get("concept_id", name))

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _build_client(self) -> InferenceClient:
        """Build the inference client, falling back to the simulator."""
        if self.offline_simulation or not self.server_is_reachable():
            return InferenceClient(
                base_url=self.server_url,
                transport=SimulatedTransport(time_scale=0.02),
            )
        return InferenceClient(base_url=self.server_url)

    def server_is_reachable(self) -> bool:
        """Return whether the local inference server answers."""
        url = f"{self.server_url.rstrip('/')}/health"
        try:
            with urllib.request.urlopen(url, timeout=0.5) as response:
                return int(response.status) == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def ensure_live_inference(self) -> None:
        """Switch from the fallback simulator to the real server if it is now reachable."""
        if not self.offline_simulation and isinstance(self.client.transport, SimulatedTransport):
            if self.server_is_reachable():
                self.client = InferenceClient(base_url=self.server_url)

    # ------------------------------------------------------------------
    # Vector index maintenance
    # ------------------------------------------------------------------
    def prune_vector_index(self) -> int:
        """Drop dead concepts from the HNSW index and persist the result.

        The index only grows through ``reindex_concepts``: a concept that is
        invalidated, superseded or deleted from the graph would keep
        occupying the top-k of every search and could still seed activation.
        A concept stays indexed only while it exists in the graph, is not in a
        terminal state and its bi-temporal window is still open. Keys that are
        already absent from the index are skipped safely.

        Returns the number of vectors removed.
        """
        index = self.retrieval.vector_index
        now = int(time.time() * 1000)
        try:
            rows = self.graph.fetch_query(
                "MATCH (c:Concept) "
                "RETURN c.id, c.state, coalesce(c.valid_until, 0)"
            )
        except Exception:  # noqa: BLE001 - a closed graph must not break the turn
            return 0

        live: set[str] = set()
        for row in rows:
            concept_id = str(row[0])
            state = str(row[1]) if row[1] is not None else ""
            valid_until = int(row[2]) if row[2] is not None else 0
            if state in TERMINAL_CONCEPT_STATES:
                continue
            if valid_until and valid_until <= now:
                continue
            live.add(concept_id)

        # VectorIndex exposes no key iterator; the string-key mapping is the
        # only way to find keys that are no longer backed by a live concept.
        with index._lock:  # noqa: SLF001 - read under the index's own lock
            indexed = list(index._key_to_id)
        removed = 0
        for key in indexed:
            if key not in live and index.remove(key):
                removed += 1
        if removed:
            # The stack tracks how many concepts it believes are indexed;
            # after pruning it must match the graph total or ``sync_index``
            # would re-add every dead concept on the next turn.
            self.retrieval._indexed_concepts = len(rows)  # noqa: SLF001
            if len(index):
                self.retrieval.save()
            else:
                # ``RetrievalStack.save`` skips an empty index, which would
                # leave the stale key mapping on disk.
                index.save(self.retrieval.index_path)
        return removed

    def sync_vector_index(self) -> None:
        """Index new concepts, then prune the dead vectors they leave behind."""
        self.retrieval.sync_index()
        self.prune_vector_index()

    def audit_invariants(self, universe_id: str | None = None) -> list[dict[str, Any]]:
        """Run deterministic symbolic forward-chaining rules over the graph."""
        results = self.multiverse.audit_invariants(universe_id=universe_id)
        return [
            {
                "rule_id": res.rule_id,
                "rule_name": res.rule_name,
                "conclusion": str(res.derived_fact),
                "explanation": res.format_explanation(),
                "confidence": res.confidence,
            }
            for res in results
        ]

    # ------------------------------------------------------------------
    # Reranking (CPU cross-encoder)
    # ------------------------------------------------------------------
    def _hydrate_epoch_summaries(
        self,
        universe_id: str,
        query: str,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Inject hierarchical Level-2/Level-1 epoch summaries for global overview queries."""
        if not _is_global_overview_query(query):
            return []
        try:
            epochs = self.wal.fetch_epoch_summaries(universe_id, limit=limit)
        except Exception:
            return []
        nodes: list[dict[str, Any]] = []
        for ep in epochs:
            lvl = int(ep["level"])
            start_t = int(ep["start_turn"])
            end_t = int(ep["end_turn"])
            summary = str(ep["summary"])[:420]
            nodes.append(
                {
                    "id": f"epoch_L{lvl}_{start_t}_{end_t}",
                    "name": f"[Macro Epoch L{lvl} · Turns {start_t}-{end_t}] {summary}",
                    "domain": "macro_timeline",
                    "state": "EPOCH_SUMMARY",
                    "score": 0.95 if lvl >= 2 else 0.85,
                    "hops": 1,
                }
            )
        return nodes

    def _hydrate_evicted_wal_snippets(
        self,
        universe_id: str,
        query: str,
        subqueries: Sequence[str],
        active_turns: Sequence[dict[str, Any]],
        max_snippets: int = 3,
    ) -> list[dict[str, Any]]:
        """Drill down into evicted verbatim turns in DuckDB WAL when relevant.

        Recovers exact code snippets, numbers, and literal quotes evicted from
        Zone 3 even if the background triple extractor omitted them from KùzuDB.
        """
        if max_snippets <= 0:
            return []
        # Build focused search terms: entity sub-queries + distinctive query tokens
        terms: list[str] = list(subqueries)
        norm_q = "".join(
            c for c in unicodedata.normalize("NFKD", query) if not unicodedata.combining(c)
        )
        for token in _TOKEN_PATTERN.findall(norm_q):
            low = token.lower()
            if len(token) >= 5 and low not in _STOPWORDS:
                terms.append(token)
        # Keep top 6 most specific terms (longest / identifiers first)
        dedup_terms: list[str] = []
        seen_t: set[str] = set()
        for t in sorted(terms, key=lambda s: (-len(s), s.lower())):
            k = t.lower()
            if k not in seen_t:
                seen_t.add(k)
                dedup_terms.append(t)
            if len(dedup_terms) >= 6:
                break
        if not dedup_terms:
            return []

        try:
            wal_hits = self.wal.search_verbatim(
                universe_id,
                dedup_terms,
                limit=5,
                priority_terms=subqueries,
                exclude_questions=True,
            )
        except Exception:
            return []
        if not wal_hits:
            return []

        # Exclude turns still resident in Zone 3 rolling buffer (avoid duplication)
        # and filter out near-duplicate echoes of the current query itself.
        active_contents = {str(t.get("content", ""))[:160] for t in active_turns}
        q_norm_set = {t.lower() for t in _TOKEN_PATTERN.findall(query) if len(t) >= 3}
        candidates: list[dict[str, Any]] = []
        for hit in wal_hits:
            raw_content = str(hit.get("content", ""))
            if raw_content[:160] in active_contents:
                continue
            hit_tokens = {t.lower() for t in _TOKEN_PATTERN.findall(raw_content) if len(t) >= 3}
            if hit_tokens and q_norm_set:
                novel = hit_tokens - q_norm_set
                if not novel:
                    continue
            candidates.append(hit)
        if not candidates:
            return []

        # Extract focused window around the first matched term (<= 480 chars)
        def _clip_window(content: str) -> str:
            if len(content) <= 480:
                return content
            low_c = content.lower()
            pos = -1
            for t in dedup_terms:
                idx = low_c.find(t.lower())
                if idx >= 0:
                    pos = idx
                    break
            if pos < 0:
                return content[:480] + "..."
            start = max(0, pos - 160)
            end = min(len(content), pos + 320)
            prefix = "..." if start > 0 else ""
            suffix = "..." if end < len(content) else ""
            return f"{prefix}{content[start:end]}{suffix}"

        snippets = [_clip_window(str(hit["content"])) for hit in candidates]
        if self.retrieval.reranker.is_cross_encoder:
            best_scores = list(self.retrieval.reranker.score(query, snippets))
            for subq in subqueries:
                sub_scores = self.retrieval.reranker.score(subq, snippets)
                for i, sc in enumerate(sub_scores):
                    best_scores[i] = max(best_scores[i], sc)
            scored = [
                (candidates[i], snippets[i], best_scores[i])
                for i in range(len(candidates))
                if best_scores[i] >= CROSS_ENCODER_MIN_LOGIT
            ]
            scored.sort(key=lambda item: -item[2])
        else:
            lex_scores = lexical_score(query, snippets)
            scored = [
                (candidates[i], snippets[i], lex_scores[i])
                for i in range(len(candidates))
                if lex_scores[i] > 0.15
            ]
            scored.sort(key=lambda item: -item[2])

        hydrated: list[dict[str, Any]] = []
        for hit, snippet, raw_score in scored[:max_snippets]:
            turn_idx = int(hit["turn_index"])
            role = str(hit["role"]).upper()
            clean_snip = " ".join(snippet.splitlines()).strip()
            hydrated.append(
                {
                    "id": f"wal_turn_{turn_idx}",
                    "name": f"[Evicted WAL Turn {turn_idx} · {role}] {clean_snip}",
                    "domain": "episodic_wal",
                    "state": "VERBATIM_WAL",
                    "score": float(max(0.5, min(1.0, (raw_score + 10.0) / 15.0))),
                    "hops": 1,
                }
            )
        return hydrated

    # ------------------------------------------------------------------
    # Fast path
    # ------------------------------------------------------------------
    @staticmethod
    def _fast_path_budget_spent(started: float) -> bool:
        """Return whether the hard fast-path limit has been exceeded since ``started``."""
        return (time.perf_counter() - started) * 1000.0 >= FAST_PATH_DEGRADE_MS

    def prepare_turn(
        self,
        user_text: str,
        universe_id: str | None = None,
    ) -> PreparedTurn:
        """Run the synchronous fast path of a turn (< 50 ms budget)."""
        with self._prepare_lock:
            return self._prepare_turn_locked(user_text, universe_id)

    def _prepare_turn_locked(
        self,
        user_text: str,
        universe_id: str | None = None,
    ) -> PreparedTurn:
        if self._closed:
            raise RuntimeError("the session is closed")
        self.ensure_live_inference()
        target = universe_id or self.universe_id
        monitor = self.monitor_for(target)
        started = time.perf_counter()
        degraded_stages: list[str] = []

        retrieval_started = time.perf_counter()
        # Multi-entity retrieval: when a question mentions several distinct
        # entities, the stack searches each entity sub-query so a single
        # averaged sentence embedding cannot drown out secondary entities.
        subqueries = _extract_entity_subqueries(user_text)
        retrieved = self.retrieval.retrieve(
            user_text, top_k=RETRIEVAL_TOP_K, subqueries=subqueries
        )
        # The cross-encoder re-scores the retrieved concepts against the
        # question (and extracted entity sub-queries) and prunes spurious nodes.
        ranked = self.retrieval.rerank_concepts(user_text, retrieved, subqueries=subqueries)
        seed_scores = {key: score for key, score in ranked}
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000.0
        if retrieval_ms > FAST_PATH_RETRIEVAL_LIMIT_MS:
            degraded_stages.append("retrieval")

        activation_started = time.perf_counter()
        activated = (
            self.graph.traverse_spreading_activation(seed_scores, max_hops=2)
            if seed_scores
            else []
        )
        activation_ms = (time.perf_counter() - activation_started) * 1000.0
        if activation_ms > FAST_PATH_ACTIVATION_LIMIT_MS:
            degraded_stages.append("activation")

        transfer_started = time.perf_counter()
        seed_candidates = list(seed_scores.keys())
        activated_candidates = [str(item["node_id"]) for item in activated]
        candidates = list(dict.fromkeys(seed_candidates + activated_candidates))
        transfer = self.multiverse.transfer_context(
            target, candidates, include_local=True, user_text=user_text
        )
        transfer_ms = (time.perf_counter() - transfer_started) * 1000.0
        if transfer_ms > FAST_PATH_TRANSFER_LIMIT_MS:
            degraded_stages.append("transfer")

        context_started = time.perf_counter()
        buffer_turns = self.retrieval.rerank_turns(user_text, monitor.get_active_buffer())
        # WAL/epoch hydration and procedural recall are optional enrichments:
        # once the total budget is spent they are skipped (empty values) so the
        # mandatory retrieval, activation and assembly still finish in time.
        hydrated_wal: list[dict[str, Any]] = []
        if self._fast_path_budget_spent(started):
            degraded_stages.append("wal_hydration")
        else:
            hydrated_wal = self._hydrate_evicted_wal_snippets(
                target, user_text, subqueries, buffer_turns, max_snippets=3
            )
        hydrated_epochs: list[dict[str, Any]] = []
        if self._fast_path_budget_spent(started):
            degraded_stages.append("epoch_hydration")
        else:
            hydrated_epochs = self._hydrate_epoch_summaries(target, user_text, limit=10)
        extra_context = hydrated_epochs + hydrated_wal
        warning_by_id = {
            str(w.get("concept_id", "")): w
            for w in transfer.warnings
            if w.get("concept_id")
        }
        for item in activated:
            cid = str(item.get("node_id", item.get("id", "")))
            if cid in warning_by_id and not item.get("rationale"):
                item["rationale"] = str(warning_by_id[cid].get("rationale", "")).strip()
        active_ids = {str(item["node_id"]) for item in activated}
        warning_rows: list[dict[str, Any]] = [
            {
                "id": str(w.get("concept_id", "")),
                "name": str(w.get("concept_name", w.get("concept_id", ""))),
                "domain": "failure",
                "state": "FAILED_DEAD_END",
                "score": 0.0,
                "hops": 0,
                "penalty": float(w.get("penalty_weight", 1.8)),
                "rationale": str(w.get("rationale", "")).strip(),
            }
            for w in transfer.warnings
            if str(w.get("concept_id", "")) not in active_ids
        ]
        procedural_heuristics: list[dict[str, Any]] = []
        procedural_experiences: list[dict[str, Any]] = []
        if self._fast_path_budget_spent(started):
            degraded_stages.append("procedural_recall")
        else:
            procedural_heuristics = self.procedural.retrieve_heuristics(user_text)
            # Proactive grounding: the consolidated experiences of the past
            # sessions that match this question are injected as directives, so
            # the model starts from what was learned instead of rediscovering it.
            procedural_experiences = self.procedural.retrieve_experiences(user_text)

        effective_user_text = user_text
        if "[ANCLAJE TEMPORAL:" not in user_text:
            effective_user_text = f"{build_temporal_anchor()}\n{user_text}"

        prompt = self.retrieval.assembler.assemble_context(
            SYSTEM_MANIFEST,
            activated + warning_rows + extra_context,
            buffer_turns,
            effective_user_text,
            procedural_heuristics=procedural_heuristics,
            procedural_experiences=procedural_experiences,
        )
        zone_counts = self.retrieval.assembler.validate_budget(prompt, strict=False)
        context_ms = (time.perf_counter() - context_started) * 1000.0
        if context_ms > FAST_PATH_CONTEXT_LIMIT_MS:
            degraded_stages.append("context")

        fast_path_ms = (time.perf_counter() - started) * 1000.0
        return PreparedTurn(
            user_text=user_text,
            prompt=prompt,
            universe_id=target,
            seed_scores=seed_scores,
            activated=activated + extra_context,
            procedural_heuristics=procedural_heuristics,
            procedural_experiences=procedural_experiences,
            warnings=list(transfer.warnings),
            warning_block=transfer.warning_block,
            zone_counts=zone_counts,
            fast_path_ms=fast_path_ms,
            retrieval_ms=retrieval_ms,
            activation_ms=activation_ms,
            transfer_ms=transfer_ms,
            context_ms=context_ms,
            degraded_stages=tuple(degraded_stages),
        )

    # ------------------------------------------------------------------
    # Conversation
    # ------------------------------------------------------------------
    async def stream_prepared(
        self,
        prepared: PreparedTurn,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.2,
    ) -> AsyncGenerator[str, None]:
        """Stream a completion for a prepared turn and record the conversation."""
        self.ensure_live_inference()
        self.last_prepared = prepared
        reply_parts: list[str] = []
        async for chunk in self.client.stream_completion(
            prepared.prompt, max_tokens=max_tokens, temperature=temperature
        ):
            reply_parts.append(chunk)
            yield chunk

        reply = "".join(reply_parts)
        target = prepared.universe_id or self.universe_id
        self._record_turn("USER", prepared.user_text, target)
        self._record_turn("ASSISTANT", reply, target)
        self.sync_vector_index()

    async def stream_raw(
        self,
        prompt: str,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.2,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream a completion without recording the conversation.

        The ReAct loop uses it to obtain an intermediate model turn (which may
        request a tool) before the conversation is committed.
        """
        self.ensure_live_inference()
        async for chunk in self.client.stream_completion(
            prompt, max_tokens=max_tokens, temperature=temperature, tools=tools
        ):
            yield chunk

    def record_turn(
        self,
        role: str,
        content: str,
        universe_id: str | None = None,
    ) -> None:
        """Record a turn in the rolling buffer of a universe.

        The ReAct loop injects the tool observations as ``TOOL`` turns so the
        resumed generation sees the evidence in its context.
        """
        self._record_turn(role, content, universe_id or self.universe_id)

    async def send_message(
        self,
        user_text: str,
        universe_id: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> AsyncGenerator[str, None]:
        """Run one full turn: fast path, streamed completion, background ingest.

        The streamed chunks are yielded as they arrive; the turn is recorded
        in the rolling buffer afterwards and evicted turns are dispatched to
        the background extraction pipeline without blocking.
        """
        prepared = self.prepare_turn(user_text, universe_id)
        async for chunk in self.stream_prepared(prepared, max_tokens=max_tokens):
            yield chunk

    def _record_turn(self, role: str, content: str, universe_id: str) -> None:
        """Record a turn in the rolling buffer and dispatch evicted turns."""
        with self._state_lock:
            monitor = self.monitor_for(universe_id)
            count = self._turn_counts.get(universe_id, 0)
            turn_id = f"{universe_id}:turn-{count:04d}"
            self._turn_counts[universe_id] = count + 1
            if universe_id == self.universe_id:
                self.turn_count = count + 1
            # Only the questions of the user carry an ordinal: the tool
            # observations and the intermediate assistant turns of the ReAct
            # loop are not questions and must not shift the numbering.
            question_index: int | None = None
            if role.upper() == "USER":
                question_index = self._question_counts.get(universe_id, 0) + 1
                self._question_counts[universe_id] = question_index
            evicted = monitor.add_turn(
                turn_id, role, content, int(time.time() * 1000), question_index
            )
        if evicted:
            # Non-blocking hand-off: the pipeline digests the turns in the
            # background while the user keeps typing.
            self.pipeline.enqueue_evicted_turns(universe_id, evicted)
            self._maybe_consolidate(monitor.evicted_turns, universe_id)

    def _maybe_consolidate(self, evicted_turns: int, universe_id: str) -> None:
        """Schedule a deterministic mid-session consolidation when due.

        The close-time consolidation still refines the lessons with the CPU
        synthesis; the periodic one only runs the deterministic extraction so
        it never competes with the conversation for the worker pool.
        """
        with self._consolidation_lock:
            if not self._consolidation.due(
                evicted_turns, self._last_consolidated_evictions
            ):
                return
            self._last_consolidated_evictions = evicted_turns
        self.pipeline.submit_background(
            lambda: self._consolidate_in_background(universe_id)
        )

    def _consolidate_in_background(self, universe_id: str) -> None:
        """Run one deterministic consolidation off the inference thread."""
        from reasoning.post_mortem_consolidator import PostMortemConsolidator

        if not self._consolidation_run_lock.acquire(blocking=False):
            return
        try:
            report = PostMortemConsolidator(session=self).consolidate_sync(
                universe_id=universe_id, synthesize=False
            )
            if report.error:
                logger.warning("periodic consolidation: %s", report.error)
            else:
                logger.debug(
                    "periodic consolidation stored %d heuristics from %d events",
                    report.count,
                    report.events_analysed,
                )
        except Exception as exc:  # noqa: BLE001 - background maintenance never fails the session
            logger.warning("periodic consolidation failed: %s", exc)
        finally:
            self._consolidation_run_lock.release()

    # ------------------------------------------------------------------
    # Universe management
    # ------------------------------------------------------------------
    def fork_universe(self, new_universe_id: str, new_name: str) -> str:
        """Fork the current universe into a child branch."""
        self.multiverse.fork_session(self.universe_id, new_universe_id, new_name)
        return new_universe_id

    def get_session_stats(self) -> dict[str, Any]:
        """Return the statistics of the live session."""
        pipeline_stats = self.pipeline.stats()
        return {
            "universe_id": self.universe_id,
            "turns": self.turn_count,
            "buffer_tokens": self.eviction.current_token_count(),
            "buffered_turns": len(self.eviction.get_active_buffer()),
            "evicted_turns": self.eviction.evicted_turns,
            "indexed_concepts": len(self.retrieval),
            "concepts": self.graph.count_rows("Concept"),
            "correlation_edges": self.graph.count_rows("CORRELATES_WITH"),
            "episodic_events": self.graph.count_rows("EpisodicEvent"),
            "decisions": self.graph.count_rows("Decision"),
            "task_patterns": self.graph.count_rows("TaskPattern"),
            "procedural_recipes": self.graph.count_rows("Recipe"),
            "procedural_resolved_edges": self.graph.count_rows("RESOLVED_BY"),
            "procedural_operates_edges": self.graph.count_rows("OPERATES_ON"),
            "pipeline_pending": self.pipeline.pending_tasks(),
            "pipeline_processed": pipeline_stats["batches_processed"],
            "pipeline_failed": pipeline_stats["batches_failed"],
            "pipeline_audits": pipeline_stats["audits_executed"],
            "pipeline_inferences": pipeline_stats["inferences_derived"],
            "server_reachable": self.server_is_reachable(),
            "offline_simulation": self.offline_simulation,
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def close(self) -> None:
        """Release every resource owned by the session."""
        if self._closed:
            return
        self._closed = True
        self.pipeline.shutdown(wait=True)
        self.retrieval.save()
        self.procedural.save_heuristic_index()
        self.wal.close()
        self.graph.close()

    def __enter__(self) -> ChatSession:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()
