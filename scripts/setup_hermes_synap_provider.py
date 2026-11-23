#!/usr/bin/env python3
"""Idempotent setup of Synap as the cognitive provider of Hermes Agent.

Registers the ``synap-reasoning-engine`` model in the Hermes model catalog,
wires the Synap profile (OpenAI-compatible endpoint plus the session-affinity
header that isolates every Hermes conversation in its own universe) and
verifies that the gateway really serves the model.

Running it twice leaves the same files: every write is preceded by a backup
and the payloads are compared before they are written.

Usage:
    python3 scripts/setup_hermes_synap_provider.py [options]

Options:
    --gateway URL      Gateway base URL (default: http://127.0.0.1:8000)
    --hermes-home DIR  Hermes home (default: ~/.hermes)
    --profile NAME     Hermes profile to wire (default: synap)
    --dry-run          Report the changes without writing anything
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

#: Model identifier published by the Synap gateway.
SYNAP_MODEL = "synap-reasoning-engine"

#: Header Hermes uses to carry the conversation affinity key. The gateway
#: turns it into an isolated ``univ-hermes-<slug>`` universe.
SESSION_AFFINITY_HEADER = "X-Synap-Universe"

#: API key expected by the local gateway (it does not authenticate).
SYNAP_API_KEY = "synap-local"

#: Model served by the CPU worker pool (the judge runs there).
WORKER_MODEL = "qwen2.5-3b-instruct-q8_0"

#: Base URL of the CPU worker pool.
WORKER_URL = "http://127.0.0.1:8082"


def _fetch_models(gateway: str, timeout: float = 10.0) -> dict[str, Any]:
    """Return the payload of ``GET {gateway}/v1/models``."""
    request = urllib.request.Request(f"{gateway}/v1/models", method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def validate_gateway(gateway: str) -> tuple[bool, str]:
    """Check that the gateway serves the Synap model."""
    try:
        payload = _fetch_models(gateway)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return False, f"the gateway at {gateway} is not reachable: {exc}"
    ids = [str(item.get("id", "")) for item in payload.get("data", [])]
    if SYNAP_MODEL not in ids:
        return False, (
            f"the gateway does not publish {SYNAP_MODEL!r} (it serves: {ids})"
        )
    return True, f"the gateway serves {SYNAP_MODEL!r}"


def register_model(hermes_home: Path, gateway: str, dry_run: bool) -> tuple[bool, str]:
    """Register the Synap model in the Hermes model catalog (idempotently)."""
    catalog_path = hermes_home / "models.json"
    entries: list[dict[str, Any]] = []
    if catalog_path.is_file():
        try:
            loaded = json.loads(catalog_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return False, f"{catalog_path} is not valid JSON: {exc}"
        if isinstance(loaded, list):
            entries = [item for item in loaded if isinstance(item, dict)]
        else:
            return False, f"{catalog_path} does not hold a list of models"

    base_url = f"{gateway.rstrip('/')}/v1"
    target: dict[str, Any] | None = None
    for entry in entries:
        if entry.get("model") == SYNAP_MODEL and entry.get("provider") == "custom":
            target = entry
            break

    if target is None:
        target = {
            "id": "synap-reasoning-engine",
            "name": "Synap Reasoning Engine",
            "provider": "custom",
            "model": SYNAP_MODEL,
            "baseUrl": base_url,
            "createdAt": int(time.time() * 1000),
        }
        entries.append(target)
        action = "added"
    else:
        action = "updated"

    target["name"] = "Synap Reasoning Engine"
    target["provider"] = "custom"
    target["model"] = SYNAP_MODEL
    target["baseUrl"] = base_url
    target.setdefault("id", "synap-reasoning-engine")
    target.setdefault("createdAt", int(time.time() * 1000))

    payload = json.dumps(entries, indent=2, ensure_ascii=False) + "\n"
    if catalog_path.is_file() and catalog_path.read_text(encoding="utf-8") == payload:
        return True, f"{catalog_path.name} already up to date ({action}: no change)"
    if dry_run:
        return True, f"{catalog_path.name} would be written ({action})"
    if catalog_path.is_file():
        shutil.copy2(catalog_path, catalog_path.with_suffix(".json.bak-setup"))
    catalog_path.write_text(payload, encoding="utf-8")
    return True, f"{catalog_path.name} written ({action})"


def _provider_entry(gateway: str) -> dict[str, Any]:
    """Return the Hermes custom provider entry for Synap."""
    return {
        "name": "synap",
        "base_url": f"{gateway.rstrip('/')}/v1",
        "api_key": SYNAP_API_KEY,
        "model": SYNAP_MODEL,
        "models": [SYNAP_MODEL],
        # Opt-in: Hermes ships the conversation affinity key in this header
        # and the gateway derives one isolated universe per conversation.
        # No ``extra_headers`` entry is declared on purpose: it would win
        # over the affinity key and freeze every session in one universe.
        "session_affinity_header": SESSION_AFFINITY_HEADER,
    }


def wire_profile(hermes_home: Path, profile: str, gateway: str, dry_run: bool) -> tuple[bool, str]:
    """Wire the Synap profile of Hermes (idempotently)."""
    profile_dir = hermes_home / "profiles" / profile
    config_path = profile_dir / "config.yaml"
    config: dict[str, Any] = {}
    if config_path.is_file():
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            return False, f"{config_path} is not valid YAML: {exc}"
        if isinstance(loaded, dict):
            config = loaded

    model_block = config.get("model")
    model_block = dict(model_block) if isinstance(model_block, dict) else {}
    model_block.update(
        {
            "default": SYNAP_MODEL,
            "provider": "custom",
            "base_url": f"{gateway.rstrip('/')}/v1",
            "api_key": SYNAP_API_KEY,
            "streaming": True,
            "context_length": 65536,
            "max_tokens": 8192,
        }
    )
    config["model"] = model_block

    auxiliary_block = config.get("auxiliary")
    auxiliary_block = dict(auxiliary_block) if isinstance(auxiliary_block, dict) else {}
    goal_judge = auxiliary_block.get("goal_judge")
    goal_judge = dict(goal_judge) if isinstance(goal_judge, dict) else {}
    goal_judge.setdefault("timeout", 180)
    auxiliary_block["goal_judge"] = goal_judge
    title_gen = auxiliary_block.get("title_generation")
    title_gen = dict(title_gen) if isinstance(title_gen, dict) else {}
    title_gen.setdefault("model_upgrade_enabled", False)
    title_gen.setdefault("timeout", 90)
    auxiliary_block["title_generation"] = title_gen
    config["auxiliary"] = auxiliary_block

    providers = config.get("custom_providers")
    providers = [p for p in providers if isinstance(p, dict)] if isinstance(providers, list) else []
    entry = _provider_entry(gateway)
    replaced = False
    for index, existing in enumerate(providers):
        if str(existing.get("name", "")).lower() == "synap":
            providers[index] = {**existing, **entry}
            replaced = True
            break
    if not replaced:
        providers.append(entry)
    config["custom_providers"] = providers

    payload = yaml.safe_dump(config, sort_keys=False, allow_unicode=True, default_flow_style=False)
    if config_path.is_file() and config_path.read_text(encoding="utf-8") == payload:
        return True, f"profile {profile!r} already up to date"
    if dry_run:
        return True, f"profile {profile!r} would be written"
    profile_dir.mkdir(parents=True, exist_ok=True)
    if config_path.is_file():
        shutil.copy2(config_path, config_path.with_suffix(".yaml.bak-setup"))
    config_path.write_text(payload, encoding="utf-8")
    return True, f"profile {profile!r} written"


def wire_goal_judge(
    hermes_home: Path,
    profile: str,
    gateway: str,
    dry_run: bool,
    judge_url: str = "http://127.0.0.1:8082",
) -> tuple[bool, str]:
    """Route the /goal judge to the local CPU worker pool.

    The judge decides whether a goal is satisfied. With no external provider
    credential reachable, the goal loop would auto-pause after a few
    consecutive judge failures. The judge runs on the CPU worker (four slots,
    zero VRAM) so it never queues behind a long turn on the GPU master, which
    serves a single slot at a time.
    """
    profile_dir = hermes_home / "profiles" / profile
    config_path = profile_dir / "config.yaml"
    config: dict[str, Any] = {}
    if config_path.is_file():
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            return False, f"{config_path} is not valid YAML: {exc}"
        if isinstance(loaded, dict):
            config = loaded

    auxiliary = config.get("auxiliary")
    auxiliary = dict(auxiliary) if isinstance(auxiliary, dict) else {}
    judge = auxiliary.get("goal_judge")
    judge = dict(judge) if isinstance(judge, dict) else {}
    judge.update(
        {
            "provider": "custom",
            "model": WORKER_MODEL,
            "base_url": judge_url.rstrip("/") + "/v1",
            "api_key": SYNAP_API_KEY,
            "timeout": int(judge.get("timeout", 180) or 180),
            "max_tokens": int(judge.get("max_tokens", 800) or 800),
        }
    )
    auxiliary["goal_judge"] = judge
    config["auxiliary"] = auxiliary

    payload = yaml.safe_dump(config, sort_keys=False, allow_unicode=True, default_flow_style=False)
    if config_path.is_file() and config_path.read_text(encoding="utf-8") == payload:
        return True, "goal judge already routed to Synap"
    if dry_run:
        return True, "goal judge would be routed to Synap"
    profile_dir.mkdir(parents=True, exist_ok=True)
    if config_path.is_file():
        shutil.copy2(config_path, config_path.with_suffix(".yaml.bak-setup"))
    config_path.write_text(payload, encoding="utf-8")
    return True, "goal judge routed to Synap"


def main() -> int:
    parser = argparse.ArgumentParser(description="Wire Synap as the Hermes provider")
    parser.add_argument("--gateway", default="http://127.0.0.1:8000")
    parser.add_argument("--hermes-home", default=str(Path.home() / ".hermes"))
    parser.add_argument("--profile", default="synap")
    parser.add_argument(
        "--worker-url",
        default=WORKER_URL,
        help="CPU worker pool that hosts the /goal judge (zero VRAM).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    hermes_home = Path(args.hermes_home).expanduser()
    print(f"Hermes home : {hermes_home}")
    print(f"Gateway      : {args.gateway}")
    print(f"Profile      : {args.profile}")
    print(f"Dry run      : {args.dry_run}")
    print()

    ok, message = validate_gateway(args.gateway)
    print(f"[{'ok' if ok else 'ERROR'}] gateway: {message}")
    if not ok:
        return 1

    ok, message = register_model(hermes_home, args.gateway, args.dry_run)
    print(f"[{'ok' if ok else 'ERROR'}] models.json: {message}")
    if not ok:
        return 1

    ok, message = wire_profile(hermes_home, args.profile, args.gateway, args.dry_run)
    print(f"[{'ok' if ok else 'ERROR'}] profile: {message}")
    if not ok:
        return 1

    ok, message = wire_goal_judge(
        hermes_home, args.profile, args.gateway, args.dry_run, args.worker_url
    )
    print(f"[{'ok' if ok else 'ERROR'}] goal judge: {message}")
    if not ok:
        return 1

    print("\nEffective provider snippet:")
    print(
        yaml.safe_dump(
            {
                "model": {
                    "default": SYNAP_MODEL,
                    "provider": "custom",
                    "base_url": f"{args.gateway.rstrip('/')}/v1",
                    "api_key": SYNAP_API_KEY,
                    "streaming": True,
                    "context_length": 65536,
                    "max_tokens": 8192,
                },
                "custom_providers": [_provider_entry(args.gateway)],
            },
            sort_keys=False,
            allow_unicode=True,
        )
    )
    print(
        "Every Hermes conversation now lands in its own universe "
        "(univ-hermes-<slug>) through the session-affinity header."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
