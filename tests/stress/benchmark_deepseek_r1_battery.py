"""Automated benchmark battery for DeepSeek-R1-Distill-Qwen-7B on isolated port 8083.

Evaluates:
1. Architecture & Memory footprint (VRAM, context, slots).
2. Latency & Throughput across context tiers (1K, 4K, 16K, 28K).
3. Chain-of-Thought (CoT) reasoning depth and logic accuracy.
4. Tool Calling compatibility (function calling schema).
5. Algorithmic code synthesis.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from typing import Any, cast


SERVER_URL = os.environ.get("DEEPSEEK_SERVER_URL", "http://127.0.0.1:8083")


def get_vram_usage_mb() -> float:
    """Read current VRAM used by GPU 0 via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return float(out.strip().split("\n")[0])
    except Exception:
        return 0.0


def query_server(
    messages: list[dict[str, Any]],
    max_tokens: int = 1024,
    temperature: float = 0.6,
    tools: list[dict[str, Any]] | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    """Execute chat completion against isolated DeepSeek-R1 server."""
    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools

    req = urllib.request.Request(
        f"{SERVER_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = cast(dict[str, Any], json.loads(resp.read().decode("utf-8")))
    wall_time = time.perf_counter() - t0
    body["wall_time_s"] = wall_time
    return body


def run_test_1_architecture_and_memory() -> dict[str, Any]:
    """Verify props, model metadata, and baseline VRAM footprint."""
    print("\n--- Test 1: Architecture & Memory Allocation ---")
    req = urllib.request.Request(f"{SERVER_URL}/props")
    with urllib.request.urlopen(req, timeout=10) as resp:
        props = json.loads(resp.read().decode("utf-8"))

    vram_mb = get_vram_usage_mb()
    model_ftype = props.get("model_ftype", "unknown")
    total_slots = props.get("total_slots", 0)
    n_ctx = props.get("default_generation_settings", {}).get("n_ctx", 0)

    print(f"Model ftype: {model_ftype}")
    print(f"Total slots: {total_slots}")
    print(f"Context size: {n_ctx}")
    print(f"Total VRAM used: {vram_mb:.1f} MB (~{vram_mb / 1024:.2f} GB)")

    return {
        "name": "architecture_and_memory",
        "model_ftype": model_ftype,
        "total_slots": total_slots,
        "n_ctx": n_ctx,
        "vram_mb": vram_mb,
        "success": total_slots >= 1 and n_ctx >= 32768,
    }


def run_test_2_scaling_tiers() -> list[dict[str, Any]]:
    """Test throughput and latency at different prompt context lengths."""
    print("\n--- Test 2: Latency & Throughput Scaling ---")
    tiers = [
        ("1K context", 300),
        ("4K context", 1500),
        ("16K context", 6500),
        ("28K context", 12000),
    ]

    results: list[dict[str, Any]] = []
    filler_unit = "The quick brown fox jumps over the lazy dog in a recursive networked architecture. "

    for label, word_count in tiers:
        prompt_text = (
            f"Here is some background context:\n"
            + (filler_unit * (word_count // len(filler_unit.split()) + 1))[:word_count * 7]
            + "\n\nQuestion: Summarize what this context is about in exactly two sentences. Be concise, no chain of thought."
        )

        messages = [{"role": "user", "content": prompt_text}]
        print(f"Running {label} (~{word_count} words)...")

        t_start = time.perf_counter()
        res = query_server(messages, max_tokens=150, temperature=0.1, timeout=180)
        t_elapsed = time.perf_counter() - t_start

        timings = res.get("timings", {})
        prompt_tps = timings.get("prompt_per_second", 0.0)
        predict_tps = timings.get("predicted_per_second", 0.0)
        prompt_tokens = res.get("usage", {}).get("prompt_tokens", 0)
        completion_tokens = res.get("usage", {}).get("completion_tokens", 0)

        print(f"  Prompt tokens: {prompt_tokens} | Prompt TPS: {prompt_tps:.2f} tok/s")
        print(f"  Completion tokens: {completion_tokens} | Gen TPS: {predict_tps:.2f} tok/s")
        print(f"  Wall time: {t_elapsed:.2f}s")

        results.append({
            "tier": label,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_tps": prompt_tps,
            "predict_tps": predict_tps,
            "wall_time_s": t_elapsed,
        })

    return results


def run_test_3_complex_reasoning() -> dict[str, Any]:
    """Evaluate deep multi-step mathematical/logical reasoning."""
    print("\n--- Test 3: Complex Chain-of-Thought Reasoning (Marbles Logic) ---")
    prompt = (
        "Solve this step-by-step:\n"
        "Three friends (Alice, Bob, Charlie) have a total of 150 marbles.\n"
        "Alice has 10 more marbles than Bob.\n"
        "Charlie has twice as many marbles as Alice and Bob combined.\n"
        "How many marbles does each person have? Show your full chain of thought."
    )
    res = query_server([{"role": "user", "content": prompt}], max_tokens=1024, temperature=0.6)
    choice = res.get("choices", [{}])[0].get("message", {})
    reasoning = choice.get("reasoning_content", "")
    content = choice.get("content", "")
    timings = res.get("timings", {})

    print(f"Reasoning length: {len(reasoning)} chars")
    print(f"Content length: {len(content)} chars")
    print(f"Gen speed: {timings.get('predicted_per_second', 0):.2f} tok/s")

    is_correct = (
        ("30" in content and "20" in content and "100" in content)
        or ("Alice" in reasoning and "30" in reasoning)
        or ("Alice has 30" in content)
    )

    print(f"Is math correct (A=30, B=20, C=100)? {is_correct}")
    print(f"Answer snippet:\n{content[:300]}\n")

    return {
        "name": "complex_reasoning",
        "math_correct": is_correct,
        "has_reasoning_content": len(reasoning) > 0,
        "gen_tps": timings.get("predicted_per_second", 0),
        "reasoning_preview": reasoning[:300],
        "content_preview": content[:300],
    }


def run_test_4_tool_calling() -> dict[str, Any]:
    """Evaluate native structured tool calling."""
    print("\n--- Test 4: Structured Tool Calling ---")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculate_compound_interest",
                "description": "Calculates compound interest for an investment.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "principal": {"type": "number", "description": "The initial amount"},
                        "annual_rate": {"type": "number", "description": "Annual interest rate in percent"},
                        "years": {"type": "integer", "description": "Number of years"},
                    },
                    "required": ["principal", "annual_rate", "years"],
                },
            },
        },
    ]

    prompt = "I want to calculate how much $10,000 will grow to in 5 years with an annual interest rate of 7.5%. Please use the appropriate tool."

    res = query_server(
        [{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.1,
        tools=tools,
    )

    choice = res.get("choices", [{}])[0].get("message", {})
    tool_calls = choice.get("tool_calls", [])
    raw_content = choice.get("content", "")

    tool_name = ""
    tool_args: dict[str, Any] = {}
    valid_call = False

    if tool_calls:
        tc = tool_calls[0]
        tool_name = tc.get("function", {}).get("name", "")
        args_raw = tc.get("function", {}).get("arguments", "{}")
        try:
            tool_args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            valid_call = (
                tool_name == "calculate_compound_interest"
                and float(tool_args.get("principal", 0)) == 10000
                and float(tool_args.get("years", 0)) == 5
            )
        except Exception:
            pass

    print(f"Tool calls returned: {len(tool_calls)}")
    print(f"Tool: {tool_name} with args: {tool_args}")
    print(f"Valid call: {valid_call}")

    return {
        "name": "tool_calling",
        "has_tool_calls": len(tool_calls) > 0,
        "tool_name": tool_name,
        "tool_args": tool_args,
        "valid_call": valid_call,
        "raw_content": raw_content,
    }


def run_test_5_code_generation() -> dict[str, Any]:
    """Evaluate algorithmic code synthesis."""
    print("\n--- Test 5: Algorithmic Code Synthesis ---")
    prompt = (
        "Write a Python function find_longest_palindromic_substring(s: str) -> str using the center-expansion "
        "approach with O(n^2) time and O(1) extra space. Include type hints, a docstring with edge cases, and clean logic."
    )
    res = query_server([{"role": "user", "content": prompt}], max_tokens=1024, temperature=0.6)
    choice = res.get("choices", [{}])[0].get("message", {})
    content = choice.get("content", "")
    timings = res.get("timings", {})

    has_fn_def = "def find_longest_palindromic_substring" in content
    has_type_hints = "str) -> str" in content
    has_center_expansion = "expand" in content or ("left" in content and "right" in content)
    gen_tps = timings.get("predicted_per_second", 0)

    print(f"Has function definition: {has_fn_def}")
    print(f"Has type hints: {has_type_hints}")
    print(f"Has expansion logic: {has_center_expansion}")
    print(f"Gen speed: {gen_tps:.2f} tok/s")

    return {
        "name": "code_generation",
        "has_fn_def": has_fn_def,
        "has_type_hints": has_type_hints,
        "has_center_expansion": has_center_expansion,
        "gen_tps": gen_tps,
        "code_snippet": content[:300],
    }


def main() -> None:
    print("=================================================================")
    print(" DEEPSEEK-R1-DISTILL-QWEN-7B BATTERY BENCHMARK")
    print("=================================================================")

    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        "quantization": "Q4_K_M (4.36 GB)",
        "server_url": SERVER_URL,
    }

    t0 = time.perf_counter()
    report["test_1_memory"] = run_test_1_architecture_and_memory()
    report["test_2_scaling"] = run_test_2_scaling_tiers()
    report["test_3_reasoning"] = run_test_3_complex_reasoning()
    report["test_4_tools"] = run_test_4_tool_calling()
    report["test_5_code"] = run_test_5_code_generation()
    report["total_benchmark_time_s"] = time.perf_counter() - t0

    out_file = "benchmark_deepseek_r1_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=================================================================")
    print(f" BENCHMARK COMPLETE in {report['total_benchmark_time_s']:.1f}s")
    print(f" Results saved to {out_file}")
    print("=================================================================")


if __name__ == "__main__":
    main()
