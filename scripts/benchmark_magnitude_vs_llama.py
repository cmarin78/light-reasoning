#!/usr/bin/env python3
"""Comparative Benchmark Suite: llama.cpp (Synap Baseline) vs. Magnitude Inference Engine.

Evaluates performance across 4 architectural axes:
1. Decode Throughput (tokens/second)
2. Time to First Token (TTFT in milliseconds)
3. GPU VRAM & System RAM Footprint (Peak vs. Post-Turn Idle / Paged Attention release)
4. Prefill Processing Speed on Extended Prompt Contexts

Targets:
- Baseline: llama-server on http://127.0.0.1:8081 (or :8082)
- Challenger: Magnitude Engine on http://127.0.0.1:8085 (or configured port)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

DEFAULT_LLAMA_URL = "http://127.0.0.1:8081"
DEFAULT_MAGNITUDE_URL = "http://127.0.0.1:10100/inference"
DEFAULT_MAGNITUDE_MODEL = "local:qwen-qwen3.5-9b-q4_k_m:2da3c046cbed"

WORKLOADS = [
    {
        "id": "code_generation",
        "title": "Algorithmic Code Generation (Decode Stress)",
        "prompt": (
            "Write a production-grade, highly optimized LRU Cache in Python with O(1) get and put, "
            "thread-safe locking, TTL expiration per item, and full type annotations. "
            "Include comprehensive docstrings and unit tests with pytest."
        ),
        "max_tokens": 1024,
    },
    {
        "id": "mathematical_deduction",
        "title": "Rigorous Mathematical Proof & Reasoning",
        "prompt": (
            "Sea f: R^n -> R una funcion diferenciable y convexa. "
            "Demuestra formalmente que para todo x, y en R^n se cumple que "
            "f(y) >= f(x) + grad(f(x)) . (y - x). "
            "Detalla cada paso axioma por axioma con rigor matematico y analiza sus consecuencias en optimizacion convexa."
        ),
        "max_tokens": 1024,
    },
    {
        "id": "heavy_prefill",
        "title": "Large Context Ingestion (Prefill Stress)",
        "prompt": (
            "Analiza el siguiente bloque de codigo y especificaciones tecnicas:\n"
            + ("# System Architecture Specification Model v2.4\n" * 120)
            + "\nResume en 3 puntos clave la invariante fundamental del sistema."
        ),
        "max_tokens": 256,
    },
]


def get_vram_mb() -> float:
    """Read current VRAM consumption from nvidia-smi in MiB."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            encoding="utf-8",
        ).strip()
        return float(out.split("\n")[0])
    except Exception:
        return 0.0


def query_streaming(
    base_url: str,
    prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    model: str = "default",
) -> dict[str, Any]:
    """Execute a streaming chat completion turn and record TTFT, tok/s, and token counts."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    t0 = time.perf_counter()
    ttft_ms = 0.0
    tokens = 0
    collected_text: list[str] = []
    vram_peak = get_vram_mb()

    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[len("data: ") :].strip()
                if data_str == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                choices = chunk.get("choices") or []
                for choice in choices:
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or delta.get("reasoning_content")
                    if content:
                        if tokens == 0:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        tokens += 1
                        collected_text.append(content)

                cur_vram = get_vram_mb()
                if cur_vram > vram_peak:
                    vram_peak = cur_vram

        elapsed_sec = time.perf_counter() - t0
        decode_time_sec = max(0.001, elapsed_sec - (ttft_ms / 1000.0))
        tps = tokens / decode_time_sec if tokens > 0 else 0.0

        return {
            "status": "success",
            "tokens": tokens,
            "elapsed_s": round(elapsed_sec, 2),
            "ttft_ms": round(ttft_ms, 1),
            "tps": round(tps, 1),
            "vram_peak_mb": round(vram_peak, 1),
            "char_count": sum(len(c) for c in collected_text),
        }
    except Exception as exc:
        return {
            "status": "error",
            "error": str(exc),
            "tokens": 0,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "ttft_ms": 0.0,
            "tps": 0.0,
            "vram_peak_mb": round(vram_peak, 1),
        }


def check_health(url: str) -> bool:
    """Verify endpoint is responsive."""
    try:
        req = urllib.request.Request(
            f"{url.rstrip('/')}/v1/models",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        pass
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def run_benchmarks(
    llama_url: str,
    magnitude_url: str,
    output_file: str,
    magnitude_model: str = DEFAULT_MAGNITUDE_MODEL,
    llama_model: str = "default",
) -> None:
    console.print()
    console.print(
        Panel(
            "[bold cyan]SYNAP INFERENCE ENGINE BENCHMARK[/bold cyan]\n"
            f"[dim]Comparing Baseline ([bold white]{llama_url}[/bold white]) vs. "
            f"Magnitude ([bold white]{magnitude_url}[/bold white])[/dim]\n"
            f"[dim]Magnitude Model: [bold green]{magnitude_model}[/bold green][/dim]",
            border_style="cyan",
        )
    )

    llama_online = check_health(llama_url)
    mag_online = check_health(magnitude_url)

    console.print(f"• Baseline (llama-server): {'[bold green]ONLINE[/bold green]' if llama_online else '[bold red]OFFLINE[/bold red]'}")
    console.print(f"• Challenger (Magnitude): {'[bold green]ONLINE[/bold green]' if mag_online else '[bold red]OFFLINE[/bold red]'}")
    console.print()

    if not llama_online and not mag_online:
        console.print("[bold red]Error: Neither inference engine is accessible.[/bold red]")
        return

    # Load existing results if present to allow separate benchmark runs
    existing_results: dict[str, Any] = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as fp:
                existing_results = json.load(fp)
        except Exception:
            existing_results = {}

    results: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "llama_url": llama_url,
        "magnitude_url": magnitude_url,
        "magnitude_model": magnitude_model,
        "llama_model": llama_model,
        "workloads": existing_results.get("workloads", {}),
    }

    vram_start = get_vram_mb()
    console.print(f"Initial VRAM Baseline: [bold yellow]{vram_start:.1f} MiB[/bold yellow]\n")

    for w in WORKLOADS:
        wid = w["id"]
        title = w["title"]
        console.print(f"[bold white]Evaluating Workload: {title}[/bold white]")

        w_result: dict[str, Any] = results["workloads"].get(wid, {"title": title})
        w_result["title"] = title

        # 1. Evaluate llama-server
        if llama_online:
            console.print("  → Running on llama-server...")
            res_llama = query_streaming(
                llama_url, w["prompt"], max_tokens=w["max_tokens"], model=llama_model
            )
            w_result["llama"] = res_llama
            console.print(
                f"    [dim]Tokens: {res_llama.get('tokens')} | "
                f"TTFT: {res_llama.get('ttft_ms')}ms | "
                f"TPS: {res_llama.get('tps')} tok/s | "
                f"Peak VRAM: {res_llama.get('vram_peak_mb')} MiB[/dim]"
            )
        elif "llama" not in w_result:
            w_result["llama"] = {"status": "offline"}

        time.sleep(1)

        # 2. Evaluate Magnitude
        if mag_online:
            console.print("  → Running on Magnitude...")
            res_mag = query_streaming(
                magnitude_url, w["prompt"], max_tokens=w["max_tokens"], model=magnitude_model
            )
            w_result["magnitude"] = res_mag
            console.print(
                f"    [dim]Tokens: {res_mag.get('tokens')} | "
                f"TTFT: {res_mag.get('ttft_ms')}ms | "
                f"TPS: {res_mag.get('tps')} tok/s | "
                f"Peak VRAM: {res_mag.get('vram_peak_mb')} MiB[/dim]"
            )
        elif "magnitude" not in w_result:
            w_result["magnitude"] = {"status": "offline"}

        results["workloads"][wid] = w_result
        console.print()

    # Summary Comparison Table
    table = Table(title="Inference Engine Benchmark Results", border_style="cyan")
    table.add_column("Workload", style="bold white")
    table.add_column("Metric", style="dim")
    table.add_column("llama-server (Baseline)", justify="right", style="cyan")
    table.add_column("Magnitude (Challenger)", justify="right", style="green")
    table.add_column("Delta / Speedup", justify="right", style="bold yellow")

    for wid, w_data in results["workloads"].items():
        title = w_data["title"]
        l_res = w_data.get("llama", {})
        m_res = w_data.get("magnitude", {})

        l_tps = l_res.get("tps", 0.0)
        m_tps = m_res.get("tps", 0.0)
        tps_delta = f"{m_tps / l_tps:.2f}x" if l_tps > 0 and m_tps > 0 else "N/A"

        l_ttft = l_res.get("ttft_ms", 0.0)
        m_ttft = m_res.get("ttft_ms", 0.0)
        ttft_delta = f"{((m_ttft - l_ttft) / l_ttft) * 100:+.1f}%" if l_ttft > 0 and m_ttft > 0 else "N/A"

        table.add_row(title, "Throughput (tok/s)", f"{l_tps:.1f}", f"{m_tps:.1f}", tps_delta)
        table.add_row("", "TTFT (ms)", f"{l_ttft:.0f} ms", f"{m_ttft:.0f} ms", ttft_delta)
        table.add_row(
            "",
            "Peak VRAM (MiB)",
            f"{l_res.get('vram_peak_mb', 0):.0f} MiB",
            f"{m_res.get('vram_peak_mb', 0):.0f} MiB",
            "-",
        )
        table.add_section()

    console.print(table)

    with open(output_file, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2, ensure_ascii=False)
    console.print(f"[dim]Results saved to {output_file}[/dim]\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark llama-server vs. Magnitude")
    parser.add_argument("--llama-url", default=DEFAULT_LLAMA_URL, help="llama-server endpoint URL")
    parser.add_argument("--magnitude-url", default=DEFAULT_MAGNITUDE_URL, help="Magnitude endpoint URL")
    parser.add_argument("--magnitude-model", default=DEFAULT_MAGNITUDE_MODEL, help="Magnitude model ID")
    parser.add_argument("--llama-model", default="default", help="llama-server model name")
    parser.add_argument(
        "--output",
        default="benchmark_magnitude_results.json",
        help="Path to output JSON results",
    )
    args = parser.parse_args()

    run_benchmarks(
        args.llama_url,
        args.magnitude_url,
        args.output,
        magnitude_model=args.magnitude_model,
        llama_model=args.llama_model,
    )


if __name__ == "__main__":
    main()
