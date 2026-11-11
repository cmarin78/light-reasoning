"""Synap Phase 3 inference stack: deterministic context assembly and streaming."""

from .client import (
    CompletionTransport,
    InferenceClient,
    InferenceMetrics,
    LlamaServerTransport,
    SimulatedTransport,
)
from .context_assembler import (
    ContextAssembler,
    ContextBudgetError,
    ZoneBudget,
    extract_zone,
    prefix_digest,
)
from .llama_server_manager import LlamaServerError, LlamaServerManager

__all__ = [
    "CompletionTransport",
    "ContextAssembler",
    "ContextBudgetError",
    "InferenceClient",
    "InferenceMetrics",
    "LlamaServerError",
    "LlamaServerManager",
    "LlamaServerTransport",
    "SimulatedTransport",
    "ZoneBudget",
    "extract_zone",
    "prefix_digest",
]
