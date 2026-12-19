"""Launch helpers for external agent TUIs (Hermes and OMP)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import typer
from rich.panel import Panel
from rich.text import Text

from cli.display import get_console
from cli.runtime import DEFAULT_GATEWAY_URL, _check_gateway_alive


def ensure_hermes_synap_profile(
    gateway_url: str = DEFAULT_GATEWAY_URL,
    profile: str = "synap",
) -> Path:
    """Ensure the Hermes profile for Synap is configured and aligned."""
    profile_dir = Path.home() / ".hermes" / "profiles" / profile
    profile_dir.mkdir(parents=True, exist_ok=True)
    config_file = profile_dir / "config.yaml"

    api_base = f"{gateway_url.rstrip('/')}/v1"
    yaml_content = (
        f"model:\n"
        f"  default: synap-reasoning-engine\n"
        f"  provider: custom\n"
        f"  base_url: {api_base}\n"
        f"  api_key: synap-local\n"
        f"  streaming: true\n"
        f"  context_length: 32768\n"
        f"  max_tokens: 4096\n"
        f"_config_version: 52\n"
    )

    if not config_file.exists():
        if shutil.which("hermes") and not (profile_dir / "skills").exists():
            try:
                subprocess.run(
                    [
                        "hermes",
                        "profile",
                        "create",
                        profile,
                        "--no-alias",
                        "--description",
                        "Synap Cognitive Reasoning Engine",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            except Exception:
                pass
        config_file.write_text(yaml_content, encoding="utf-8")
    else:
        content = config_file.read_text(encoding="utf-8", errors="replace")
        if "synap-reasoning-engine" not in content or api_base not in content:
            config_file.write_text(yaml_content, encoding="utf-8")

    return config_file

def launch_hermes_tui(
    gateway_url: str = DEFAULT_GATEWAY_URL,
    profile: str = "synap",
    yolo: bool = False,
) -> None:
    """Launch the Hermes interactive TUI integrated with Synap Gateway."""
    console = get_console()

    hermes_bin = shutil.which("hermes")
    if not hermes_bin:
        console.print(
            Panel(
                Text(
                    "Hermes Agent is not installed on this system.\n\n"
                    "Install it via:\n"
                    "  curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash",
                    style="bold red",
                ),
                title="Hermes Not Found",
                border_style="red",
            )
        )
        raise typer.Exit(1)

    alive = _check_gateway_alive(gateway_url)
    if not alive:
        console.print(
            Text(
                f"⚠ Warning: Synap Gateway is not responding at {gateway_url}.\n"
                f"Make sure to start it in another terminal: synap api\n",
                style="bold yellow",
            )
        )

    ensure_hermes_synap_profile(gateway_url, profile)
    console.print(
        Text(
            f"Launching Hermes TUI (Profile: '{profile}', Gateway: {gateway_url}/v1)...",
            style="bold cyan",
        )
    )

    cmd = [hermes_bin, "-p", profile, "--tui"]
    if yolo:
        cmd.append("--yolo")

    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        pass

def ensure_omp_synap_profile(
    gateway_url: str = DEFAULT_GATEWAY_URL,
    profile: str = "synap",
) -> Path:
    """Ensure the Oh My Pi (omp) profile and models catalog are configured for Synap."""
    omp_home = Path.home() / ".omp"
    profile_agent_dir = omp_home / "profiles" / profile / "agent"
    profile_agent_dir.mkdir(parents=True, exist_ok=True)

    api_base = f"{gateway_url.rstrip('/')}/v1"
    models_payload = {
        "providers": {
            "synap": {
                "baseUrl": api_base,
                "apiKey": "synap-local",
                "api": "openai-completions",
                "models": [
                    {
                        "id": "synap-reasoning-engine",
                        "name": "Synap Cognitive Reasoning Engine",
                        "contextWindow": 131072,
                        "maxTokens": 8192,
                    }
                ],
            }
        }
    }
    models_json_str = json.dumps(models_payload, indent=2)

    # 1. Profile models.json
    profile_models_file = profile_agent_dir / "models.json"
    profile_models_file.write_text(models_json_str, encoding="utf-8")

    # 2. Global agent models.json (so omp models find synap works everywhere)
    global_agent_dir = omp_home / "agent"
    global_agent_dir.mkdir(parents=True, exist_ok=True)
    global_models_file = global_agent_dir / "models.json"
    if not global_models_file.exists():
        global_models_file.write_text(models_json_str, encoding="utf-8")
    else:
        try:
            current_raw = global_models_file.read_text(encoding="utf-8")
            current_data = json.loads(current_raw)
            if isinstance(current_data, dict) and "providers" in current_data:
                current_data["providers"]["synap"] = models_payload["providers"]["synap"]
                global_models_file.write_text(json.dumps(current_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    # 3. Profile config.yml setting default modelRole and disabling client-side compaction
    profile_config_file = profile_agent_dir / "config.yml"
    config_yaml_content = (
        "modelRoles:\n"
        "  default: synap/synap-reasoning-engine\n"
        "symbolPreset: unicode\n"
        "composer:\n"
        "  shape: band\n"
        "theme:\n"
        "  dark: titanium\n"
        "compaction:\n"
        "  enabled: false\n"
    )
    profile_config_file.write_text(config_yaml_content, encoding="utf-8")

    return profile_models_file

def launch_omp(
    gateway_url: str = DEFAULT_GATEWAY_URL,
    profile: str = "synap",
    extra_args: list[str] | None = None,
) -> None:
    """Launch the Oh My Pi (omp) interactive CLI integrated with Synap Gateway."""
    console = get_console()

    omp_bin = shutil.which("omp")
    if not omp_bin:
        console.print(
            Panel(
                Text(
                    "Oh My Pi (omp) is not installed on this system.\n\n"
                    "Make sure omp is installed and available in PATH.",
                    style="bold red",
                ),
                title="omp Not Found",
                border_style="red",
            )
        )
        raise typer.Exit(1)

    alive = _check_gateway_alive(gateway_url)
    if not alive:
        console.print(
            Text(
                f"⚠ Warning: Synap Gateway is not responding at {gateway_url}.\n"
                f"Make sure to start it in another terminal: synap api\n",
                style="bold yellow",
            )
        )

    ensure_omp_synap_profile(gateway_url, profile)
    console.print(
        Text(
            f"Launching Oh My Pi (Profile: '{profile}', Model: synap/synap-reasoning-engine, Gateway: {gateway_url}/v1)...",
            style="bold cyan",
        )
    )

    cmd = [omp_bin, "--profile", profile, *(extra_args or [])]
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        pass
