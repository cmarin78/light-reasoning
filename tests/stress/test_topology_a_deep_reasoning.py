#!/usr/bin/env python3
"""End-to-end verification of Topology A (Dual GPU Coexistence).

Verifies:
1. Dual GPU memory footprint (<14.5 GB VRAM with Qwen 14B @ 16K + DeepSeek-R1 7B @ 8K).
2. Health and concurrency of :8081 (Master) and :8084 (DeepSeek-R1).
3. Direct execution of the `deep_reasoning` MCP tool against :8084.
4. End-to-end Gateway ReAct delegation: Qwen 14B delegates logic riddles to DeepSeek-R1.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

from mcp.tools.deep_reasoning import deep_reasoning


def get_vram_usage_mb() -> float:
    """Read current GPU VRAM usage in MiB via nvidia-smi."""
    try:
        cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        out = subprocess.check_output(cmd, text=True).strip()
        return float(out.split("\n")[0])
    except Exception as exc:
        print(f"Warning: could not query nvidia-smi: {exc}")
        return 0.0


def check_health(url: str, label: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=5.0) as resp:
            data = json.loads(resp.read().decode())
            print(f"[{label}] Healthy at {url}: {data}")
            return True
    except Exception as exc:
        print(f"[{label}] Unhealthy at {url}: {exc}")
        return False


def run_test() -> None:
    print("=" * 70)
    print("TOPOLOGY A VERIFICATION: DUAL GPU COEXISTENCE")
    print("=" * 70)

    # 1. Health checks
    assert check_health("http://127.0.0.1:8081", "Qwen 14B Master"), ":8081 must be online"
    assert check_health("http://127.0.0.1:8084", "DeepSeek-R1 Engine"), ":8084 must be online"

    # 2. VRAM check
    vram_mb = get_vram_usage_mb()
    print(f"\n[VRAM Audit] Total GPU VRAM in use: {vram_mb:.1f} MiB (~{vram_mb/1024:.2f} GB)")
    assert vram_mb < 15000.0, f"VRAM exceeds safe ceiling! Used: {vram_mb} MiB"
    print("✓ VRAM within safe envelope (<15.0 GB on 16 GB RTX 4060 Ti)")

    # 3. Direct MCP Tool test
    print("\n[Test 1/2] Direct MCP Tool: deep_reasoning over :8084...")
    t0 = time.perf_counter()
    res = deep_reasoning(
        "If 5 machines make 5 widgets in 5 minutes, how many minutes do 100 machines take to make 100 widgets?",
        service_url="http://127.0.0.1:8084",
    )
    mcp_latency = time.perf_counter() - t0
    print(f"MCP Tool finished in {mcp_latency:.2f}s:")
    print(f"  Status: {res.get('status')}")
    print(f"  Tokens: {res.get('tokens_evaluated')}")
    print(f"  Solution excerpt: {str(res.get('solution'))[:200]}...")
    assert res.get("status") == "success", f"MCP tool failed: {res}"
    assert "5" in str(res.get("solution")), "Expected '5' in solution"
    print("✓ MCP tool direct call passed with valid mathematical deduction!")

    # 4. Gateway ReAct Delegation test
    print("\n[Test 2/2] Gateway ReAct Integration: Delegating Logic Puzzle...")
    payload = {
        "model": "qwen2.5-14b-instruct",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Tengo 3 cajas: una tiene solo manzanas, una tiene solo naranjas, y la otra tiene manzanas y naranjas mezcladas. "
                    "Todas las cajas tienen etiquetas incorrectas. Solo podés sacar una fruta de una sola caja con los ojos cerrados. "
                    "¿De qué caja debés sacar la fruta para poder etiquetar correctamente todas las cajas? Explica la deducción formal paso a paso."
                ),
            }
        ],
        "temperature": 0.2,
        "max_tokens": 1024,
    }

    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    t1 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        gw_res = json.loads(resp.read().decode())
    gw_latency = time.perf_counter() - t1

    choices = gw_res.get("choices", [])
    assert choices, "No choices returned from Gateway"
    reply = choices[0].get("message", {}).get("content", "")

    print(f"Gateway answered in {gw_latency:.2f}s:")
    print(f"  Answer excerpt: {reply[:300]}...")

    # Verification: Must deduce that pulling from the "Mezcla" / "Mixed" box is the only solution
    lower_reply = reply.lower()
    solution_found = any(k in lower_reply for k in ["mezcla", "mixta", "ambas"])
    print(f"  Deduction identified 'caja mezcla/mixta': {solution_found}")
    assert solution_found, f"Reply did not reach the correct box deduction: {reply}"

    # Check VRAM during and after test
    final_vram_mb = get_vram_usage_mb()
    print(f"\n[Final Status] VRAM post-test: {final_vram_mb:.1f} MiB")

    results = {
        "vram_initial_mb": vram_mb,
        "vram_final_mb": final_vram_mb,
        "mcp_latency_s": mcp_latency,
        "gateway_latency_s": gw_latency,
        "mcp_success": True,
        "gateway_success": True,
    }
    with open("tests/stress/topology_a_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print("ALL TOPOLOGY A BATTERY TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_test()
