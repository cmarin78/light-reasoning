"""Synap OpenAI-compatible HTTP Gateway.

Exposes an OpenAI-compatible /v1/chat/completions and /v1/models interface
backed by Synap's dual-memory cognitive reasoning graph.
"""

from .server import create_app

__all__ = ["create_app"]
