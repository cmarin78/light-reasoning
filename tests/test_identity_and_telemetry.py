"""Identity, honest telemetry, bilingual night detection and config labels.

Every test here pins a deployment-independent behavior:

* an anonymous request is anonymous (no recognition, no directives, no writes),
* telemetry is either measured or explicitly unavailable, never invented,
* the night/state detector understands Spanish and English,
* hardware/model strings come from configuration instead of baked code.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cli import display as cli_display
from gateway import server as gateway_server
from gateway.routes import chat as chat_routes
from gateway.server import create_app
from inference import config as inference_config


def _make_app(tmp_path: Path) -> Any:
    return create_app(
        db_path=str(tmp_path / "kuzu_identity"),
        wal_path=str(tmp_path / "wal_identity.duckdb"),
        offline_simulation=True,
    )


def _record_persist(calls: list[str]) -> Any:
    def persist(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        calls.append("persist")
        return []

    return persist


def _record_directives(calls: list[str]) -> Any:
    def directives(*args: Any, **kwargs: Any) -> str:
        calls.append("directives")
        return ""

    return directives


# ---------------------------------------------------------------------------
# T1 - identity: anonymous by default, explicit identity when requested.
# ---------------------------------------------------------------------------


def test_anonymous_identity_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """No request identity and no configured default means anonymous."""
    monkeypatch.setattr(inference_config, "DEFAULT_USER_NAME", "")

    assert chat_routes._resolve_user_identity(None) == ("", "anonymous", True)
    assert chat_routes._resolve_user_identity("   ") == ("", "anonymous", True)


def test_explicit_identity_resolution() -> None:
    """A request identity wins and is slugified into a stable user id."""
    assert chat_routes._resolve_user_identity("Ada Lovelace") == (
        "Ada Lovelace",
        "ada_lovelace",
        False,
    )


def test_configured_default_identity_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deployment may configure a default identity for unnamed requests."""
    monkeypatch.setattr(inference_config, "DEFAULT_USER_NAME", "Grace Hopper")

    assert chat_routes._resolve_user_identity(None) == (
        "Grace Hopper",
        "grace_hopper",
        False,
    )


def test_anonymous_chat_request_writes_no_user_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An anonymous turn must not persist corrections or load directives."""
    app = _make_app(tmp_path)
    calls: list[str] = []
    learning = gateway_server._USER_LEARNING
    monkeypatch.setattr(learning, "process_and_persist", _record_persist(calls))
    monkeypatch.setattr(learning, "get_user_directives_prompt", _record_directives(calls))

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "No, mejor respondé corto"}],
                "stream": False,
            },
        )
        assert resp.status_code == 200

    assert calls == []


def test_named_chat_request_uses_user_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit identity keeps the existing learning/directive behavior."""
    app = _make_app(tmp_path)
    calls: list[str] = []
    learning = gateway_server._USER_LEARNING
    monkeypatch.setattr(learning, "process_and_persist", _record_persist(calls))
    monkeypatch.setattr(learning, "get_user_directives_prompt", _record_directives(calls))

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"X-Synap-User-Name": "Cesar"},
            json={
                "messages": [{"role": "user", "content": "No, mejor respondé corto"}],
                "stream": False,
            },
        )
        assert resp.status_code == 200

    assert calls == ["persist", "directives"]


# ---------------------------------------------------------------------------
# T15 - honest telemetry in the presence briefing.
# ---------------------------------------------------------------------------


def test_briefing_without_identity_is_anonymous(tmp_path: Path) -> None:
    """No user query parameter means no greeting-by-name and no recognition."""
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        data = client.get("/api/presence/briefing?audio=false").json()

    assert data["anonymous"] is True
    assert data["user"] == ""
    assert data["directives_count"] == 0
    lowered = data["briefing"].lower()
    assert "reconozco" not in lowered
    assert "cesar" not in lowered


def test_briefing_names_an_explicit_user(tmp_path: Path) -> None:
    """An explicit identity is greeted and recognized as before."""
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        data = client.get("/api/presence/briefing?audio=false&user=Cesar").json()

    assert data["anonymous"] is False
    assert data["user"] == "Cesar"
    assert "Cesar" in data["briefing"]


def test_briefing_never_invents_weather_or_cluster_telemetry(tmp_path: Path) -> None:
    """Unmeasured telemetry is reported as unavailable, never as a made-up value."""
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        data = client.get("/api/presence/briefing?audio=false").json()

    assert data["weather"]["status"] == "unavailable"
    assert data["cluster"]["status"] == "unavailable"
    lowered = data["briefing"].lower()
    assert "despejado" not in lowered
    assert "100%" not in data["briefing"]


# ---------------------------------------------------------------------------
# T5 - bilingual night/state detection.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "phrase",
    [
        "¿Cómo estuvo tu noche?",
        "buenos días",
        "¿qué soñaste anoche?",
        "How was your night?",
        "Good morning!",
        "How are you doing?",
        "Did you dream last night?",
    ],
)
def test_night_or_state_detection_is_bilingual(phrase: str) -> None:
    assert gateway_server._NIGHT_OR_STATE_RE.search(phrase)


@pytest.mark.parametrize("phrase", ["arreglá este bug", "write a function", ""])
def test_night_or_state_detection_ignores_unrelated_text(phrase: str) -> None:
    assert not gateway_server._NIGHT_OR_STATE_RE.search(phrase)


# ---------------------------------------------------------------------------
# T4 - config-driven hardware/model labels.
# ---------------------------------------------------------------------------


def test_dream_block_uses_configured_hardware_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The nocturnal prompt must not bake a machine into the code."""
    monkeypatch.setattr(inference_config, "HARDWARE_GPU_LABEL", "Custom GPU")
    monkeypatch.setattr(inference_config, "HARDWARE_CPU_LABEL", "Custom CPU")
    state = SimpleNamespace(dream_loop=SimpleNamespace(cycles_completed=3))

    block = gateway_server._build_dream_awareness_block(state)

    assert "Custom GPU" in block
    assert "Custom CPU" in block
    assert "4060" not in block
    assert "Ryzen" not in block


def test_display_hardware_summary_is_config_driven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(inference_config, "HARDWARE_GPU_LABEL", "Custom GPU")
    monkeypatch.setattr(inference_config, "HARDWARE_CPU_LABEL", "Custom CPU")
    monkeypatch.setattr(inference_config, "HARDWARE_RAM_LABEL", "Custom RAM")

    summary = dict(cli_display.hardware_summary())

    assert "Custom GPU" in summary["GPU"]
    assert "Custom CPU" in summary["CPU"]
    assert summary["RAM"] == "Custom RAM"


def test_cluster_status_reports_probed_models_and_configured_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probed model is marked measured; labels stay configured."""
    monkeypatch.setattr(inference_config, "HARDWARE_GPU_LABEL", "Custom GPU")
    monkeypatch.setattr(inference_config, "HARDWARE_CPU_LABEL", "Custom CPU")
    monkeypatch.setattr(
        gateway_server, "_probe_llama_health", lambda url, timeout=1.5: True
    )
    monkeypatch.setattr(
        gateway_server,
        "_probe_llama_slots",
        lambda url, timeout=1.5: [{"id": 0, "is_processing": False, "n_ctx": 4096}],
    )

    def fake_model(url: str, timeout: float = 1.5) -> str | None:
        return "probed-main" if "8081" in url else None

    monkeypatch.setattr(gateway_server, "_probe_llama_model", fake_model)

    app = _make_app(tmp_path)
    with TestClient(app) as client:
        data = client.get("/api/cluster/status").json()

    assert data["gpu_master"]["endpoint"] == inference_config.GPU_MASTER_URL
    assert data["gpu_master"]["model"] == "probed-main"
    assert data["gpu_master"]["model_source"] == "measured"
    assert data["gpu_master"]["device"] == "Custom GPU"
    assert data["cpu_pool"]["model_source"] == "configured"
    assert data["cpu_pool"]["device"] == "Custom CPU"

    body = json.dumps(data)
    assert "RTX 4060 Ti" not in body
    assert "Ryzen" not in body


def test_cluster_status_marks_offline_models_as_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An offline server must not lend its configured name a measured status."""
    monkeypatch.setattr(
        gateway_server, "_probe_llama_health", lambda url, timeout=1.5: False
    )
    monkeypatch.setattr(gateway_server, "_probe_llama_slots", lambda url, timeout=1.5: [])

    app = _make_app(tmp_path)
    with TestClient(app) as client:
        data = client.get("/api/cluster/status").json()

    assert data["gpu_master"]["model_source"] == "configured"
    assert data["cpu_pool"]["model_source"] == "configured"
