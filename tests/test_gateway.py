#!/usr/bin/env python3
"""Unit tests for the Synap OpenAI-compatible HTTP Gateway.

Run with ``pytest tests/test_gateway.py``.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from typing import Generator

import pytest
from fastapi.testclient import TestClient

from gateway.server import create_app


@pytest.fixture
def temp_env() -> Generator[dict[str, str], None, None]:
    temp_dir = tempfile.mkdtemp()
    paths = {
        "db": os.path.join(temp_dir, "graph"),
        "wal": os.path.join(temp_dir, "wal.duckdb"),
    }
    yield paths
    shutil.rmtree(temp_dir, ignore_errors=True)


def test_gateway_health_and_models(temp_env: dict[str, str]) -> None:
    app = create_app(db_path=temp_env["db"], wal_path=temp_env["wal"])
    client = TestClient(app)

    # Health
    res_health = client.get("/health")
    assert res_health.status_code == 200
    data_health = res_health.json()
    assert data_health["status"] == "ok"
    assert data_health["service"] == "synap-gateway"

    # Models
    res_models = client.get("/v1/models")
    assert res_models.status_code == 200
    data_models = res_models.json()
    assert data_models["object"] == "list"
    ids = [m["id"] for m in data_models["data"]]
    assert "synap-reasoning-engine" in ids


def test_gateway_chat_completion_non_streaming(temp_env: dict[str, str]) -> None:
    app = create_app(db_path=temp_env["db"], wal_path=temp_env["wal"])
    client = TestClient(app)

    payload = {
        "model": "synap-reasoning-engine",
        "messages": [
            {"role": "user", "content": "Explain associative neural networks in two sentences."}
        ],
        "stream": False,
        "temperature": 0.2,
    }

    response = client.post(
        "/v1/chat/completions",
        json=payload,
        headers={"X-Synap-Universe": "univ-test"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "chat.completion"
    assert len(data["choices"]) == 1
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert len(data["choices"][0]["message"]["content"]) > 0


def test_gateway_chat_completion_streaming(temp_env: dict[str, str]) -> None:
    app = create_app(db_path=temp_env["db"], wal_path=temp_env["wal"])
    client = TestClient(app)

    payload = {
        "model": "synap-reasoning-engine",
        "messages": [
            {"role": "system", "content": "You are Synap."},
            {"role": "user", "content": "What is spreading activation?"},
        ],
        "stream": True,
        "temperature": 0.2,
    }

    response = client.post(
        "/v1/chat/completions",
        json=payload,
        headers={"X-Synap-Universe": "univ-streaming"},
    )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]

    lines = [line.strip() for line in response.text.split("\n") if line.strip()]
    data_lines = [line for line in lines if line.startswith("data:")]
    assert len(data_lines) >= 3
    assert data_lines[-1] == "data: [DONE]"

    # Verify first chunk schema
    first_chunk = json.loads(data_lines[0][len("data:"):].strip())
    assert first_chunk["object"] == "chat.completion.chunk"
    assert "choices" in first_chunk
