"""Identity, honest telemetry, bilingual night detection and config labels.

Every test here pins a deployment-independent behavior:

* an anonymous request is anonymous (no recognition, no directives, no writes),
* telemetry is either measured or explicitly unavailable, never invented,
* the night/state detector understands Spanish and English,
* hardware/model strings come from configuration instead of baked code.
"""

from __future__ import annotations

import io
import json
import subprocess
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from rich.console import Console

from cli import display as cli_display
from cli import prompt as cli_prompt
from cli.commands import status as status_commands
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


# ---------------------------------------------------------------------------
# T2 - the served web assets bake no person and no machine.
# ---------------------------------------------------------------------------


def _static_asset(tmp_path: Path, asset: str) -> str:
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        resp = client.get(f"/static/{asset}")
    assert resp.status_code == 200, f"GET /static/{asset} returned {resp.status_code}"
    return resp.text


@pytest.mark.parametrize(
    "asset",
    [
        "voice.js",
        "modules/presence-briefing.js",
        "modules/command-cards.js",
        "modules/shell.js",
    ],
)
def test_served_assets_do_not_bake_a_person_or_a_machine(
    tmp_path: Path, asset: str
) -> None:
    """No default person name or specific GPU/CPU may ship in the assets."""
    body = _static_asset(tmp_path, asset)

    for forbidden in ("Cesar", "RTX", "Ryzen", "4060", "9950X", "DDR5"):
        assert forbidden not in body, f"{asset} must not bake {forbidden!r}"


def test_presence_briefing_omits_an_unknown_user(tmp_path: Path) -> None:
    """The briefing request only carries a user when one is actually known."""
    body = _static_asset(tmp_path, "modules/presence-briefing.js")

    assert '"Cesar"' not in body
    assert "userParam" in body
    assert "encodeURIComponent(targetUser)" in body


def test_command_cards_use_neutral_device_labels(tmp_path: Path) -> None:
    body = _static_asset(tmp_path, "modules/command-cards.js")

    assert "dispositivo desconocido" in body
    assert "modelo desconocido" in body


def test_web_identity_is_local_opt_in_and_clearable(tmp_path: Path) -> None:
    """The web identity lives in localStorage and exposes an explicit clear."""
    body = _static_asset(tmp_path, "modules/shell.js")

    assert "synap.user.name" in body
    assert "localStorage" in body
    assert "askForUserName" in body
    assert "clearStoredUserName" in body
    # An empty/skipped answer must store nothing.
    assert "if (!clean) return" in body


# ---------------------------------------------------------------------------
# T3 - the CLI identity is opt-in, local and clearable.
# ---------------------------------------------------------------------------


def test_cli_identity_ask_is_skippable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skipping the question keeps the CLI anonymous and writes nothing."""
    monkeypatch.setattr(inference_config, "DEFAULT_USER_NAME", "")
    identity_path = tmp_path / "synap_cli_identity.json"

    assert cli_prompt.ask_for_user_name(lambda _prompt: "   ", identity_path) == ""
    assert not identity_path.exists()
    assert cli_prompt.load_stored_user_name(identity_path) == ""


def test_cli_identity_stored_name_is_used_and_clearable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(inference_config, "DEFAULT_USER_NAME", "")
    identity_path = tmp_path / "synap_cli_identity.json"

    assert (
        cli_prompt.save_stored_user_name("Ada Lovelace", identity_path)
        == "Ada Lovelace"
    )
    assert json.loads(identity_path.read_text(encoding="utf-8"))["name"] == (
        "Ada Lovelace"
    )
    assert cli_prompt.resolve_user_name(identity_path) == "Ada Lovelace"
    # A stored name is reused instead of asking again.
    assert cli_prompt.ask_for_user_name(lambda _prompt: "ignored", identity_path) == (
        "Ada Lovelace"
    )

    assert cli_prompt.clear_stored_user_name(identity_path) is True
    assert cli_prompt.load_stored_user_name(identity_path) == ""
    assert cli_prompt.clear_stored_user_name(identity_path) is False


def test_cli_identity_uses_configured_default_without_asking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(inference_config, "DEFAULT_USER_NAME", "Grace Hopper")
    asked: list[str] = []

    def record_question(question: str) -> str:
        asked.append(question)
        return "Ada"

    result = cli_prompt.ask_for_user_name(
        record_question, tmp_path / "identity.json"
    )

    assert result == "Grace Hopper"
    assert asked == []


def test_identity_command_sets_and_clears_the_local_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity_path = tmp_path / "synap_cli_identity.json"
    monkeypatch.setattr(cli_prompt, "DEFAULT_IDENTITY_PATH", str(identity_path))

    status_commands.identity(name="Ada", clear=False)
    assert cli_prompt.load_stored_user_name() == "Ada"

    status_commands.identity(name="", clear=True)
    assert cli_prompt.load_stored_user_name() == ""


# ---------------------------------------------------------------------------
# T4 - the CLI status table reports configured labels, not a machine.
# ---------------------------------------------------------------------------


def test_status_table_uses_configured_hardware_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(inference_config, "HARDWARE_GPU_LABEL", "Custom GPU")
    monkeypatch.setattr(inference_config, "HARDWARE_RAM_LABEL", "Custom RAM")
    monkeypatch.setattr(
        status_commands,
        "_probe_llama_server",
        lambda url, timeout=0.5: {
            "model_alias": "probed-model",
            "model_ftype": "Q4",
            "total_slots": 2,
        },
    )
    monkeypatch.setattr(status_commands, "_gateway_json", lambda *a, **k: {})
    monkeypatch.setattr(status_commands, "_read_gateway_state", lambda: {})

    def offline(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=1),
    )

    output = io.StringIO()
    status_commands._render_status(console=Console(file=output))
    text = output.getvalue()

    assert "Custom GPU" in text
    assert "Custom RAM" in text
    for forbidden in ("RTX", "Ryzen", "4060", "DDR5"):
        assert forbidden not in text, f"the status table must not bake {forbidden!r}"
