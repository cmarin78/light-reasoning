"""Head-to-head comparison benchmark: Qwen 2.5 14B vs Inkling-2-Mini.

Runs identical evaluation tasks against Qwen 2.5 14B on port 8081:
1. Complex Reasoning (Marbles logic puzzle).
2. Algorithmic Code Synthesis (Longest palindromic substring O(1) space).
3. Structured Tool Calling (calculate_compound_interest).
4. Context Scaling Throughput (1K, 4K, 16K, 28K tokens).

Compares with benchmark_inkling_results.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from typing import Any, cast


QWEN_SERVER_URL = os.environ.get("QWEN_SERVER_URL", "http://127.0.0.1:8081")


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


def query_qwen(
    messages: list[dict[str, Any]],
    max_tokens: int = 800,
    temperature: float = 0.2,
    tools: list[dict[str, Any]] | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    """Execute chat completion against Qwen 2.5 14B server."""
    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools

    req = urllib.request.Request(
        f"{QWEN_SERVER_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = cast(dict[str, Any], json.loads(resp.read().decode("utf-8")))
    wall_time = time.perf_counter() - t0
    body["wall_time_s"] = wall_time
    return body


def evaluate_reasoning() -> dict[str, Any]:
    """Test 1: Marbles logic puzzle."""
    print("\n--- Running Test 1: Complex Reasoning (Marbles Logic) on Qwen 14B ---")
    prompt = (
        "Solve this step-by-step:\n"
        "Three friends (Alice, Bob, Charlie) have a total of 150 marbles.\n"
        "Alice has 10 more marbles than Bob.\n"
        "Charlie has twice as many marbles as Alice and Bob combined.\n"
        "How many marbles does each person have? Show your full chain of thought."
    )
    res = query_qwen([{"role": "user", "content": prompt}], max_tokens=800, temperature=0.2)
    choice = res.get("choices", [{}])[0].get("message", {})
    content = choice.get("content", "")
    timings = res.get("timings", {})
    predict_tps = timings.get("predicted_per_second", 0.0)

    # Correct math check: A=30, B=20, C=100
    is_correct = (
        ("30" in content and "20" in content and "100" in content)
        or ("Alice" in content and "30" in content)
    )

    print(f"Gen speed: {predict_tps:.2f} tok/s")
    print(f"Math correct: {is_correct}")
    print(f"Answer:\n{content}\n")

    return {
        "math_correct": is_correct,
        "gen_tps": predict_tps,
        "prompt_tps": timings.get("prompt_per_second", 0.0),
        "content": content,
    }


def evaluate_code() -> dict[str, Any]:
    """Test 2: Algorithmic Code Synthesis."""
    print("\n--- Running Test 2: Algorithmic Code Synthesis on Qwen 14B ---")
    prompt = (
        "Write a Python function find_longest_palindromic_substring(s: str) -> str using the center-expansion "
        "approach with O(n^2) time and O(1) extra space. Include type hints, a docstring with edge cases, and clean logic."
    )
    res = query_qwen([{"role": "user", "content": prompt}], max_tokens=800, temperature=0.1)
    choice = res.get("choices", [{}])[0].get("message", {})
    content = choice.get("content", "")
    timings = res.get("timings", {})

    has_fn_def = "def find_longest_palindromic_substring" in content
    has_type_hints = "str) -> str" in content
    has_center_expansion = "expand" in content or ("left" in content and "right" in content)
    gen_tps = timings.get("predicted_per_second", 0.0)

    print(f"Has function definition: {has_fn_def}")
    print(f"Has type hints: {has_type_hints}")
    print(f"Has center expansion: {has_center_expansion}")
    print(f"Gen speed: {gen_tps:.2f} tok/s")
    print(f"Code snippet preview:\n{content[:400]}...\n")

    return {
        "has_fn_def": has_fn_def,
        "has_type_hints": has_type_hints,
        "has_center_expansion": has_center_expansion,
        "gen_tps": gen_tps,
        "content": content,
    }


def evaluate_tool_calling() -> dict[str, Any]:
    """Test 3: Structured Tool Calling."""
    print("\n--- Running Test 3: Structured Tool Calling on Qwen 14B ---")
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
    res = query_qwen([{"role": "user", "content": prompt}], max_tokens=256, temperature=0.1, tools=tools)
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
        "has_tool_calls": len(tool_calls) > 0,
        "tool_name": tool_name,
        "tool_args": tool_args,
        "valid_call": valid_call,
        "raw_content": raw_content,
    }


def evaluate_scaling_tiers() -> list[dict[str, Any]]:
    """Test 4: Latency & Throughput Scaling across tiers."""
    print("\n--- Running Test 4: Latency & Throughput Scaling on Qwen 14B ---")
    tiers = [
        ("1K context", 300),
        ("4K context", 1500),
        ("16K context", 6500),
        ("28K context", 12000),
    ]

    results: list[dict[str, Any]] = []
    filler_unit = "The quick brown fox jumps over the lazy dog in a recursive looped network architecture. "

    for label, word_count in tiers:
        prompt_text = (
            f"Here is some background context:\n"
            + (filler_unit * (word_count // len(filler_unit.split()) + 1))[:word_count * 7]
            + "\n\nQuestion: Summarize what this context is about in exactly two sentences."
        )

        messages = [{"role": "user", "content": prompt_text}]
        print(f"Running {label} (~{word_count} words)...")

        t_start = time.perf_counter()
        res = query_qwen(messages, max_tokens=100, temperature=0.1, timeout=180)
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


def main() -> None:
    print("=================================================================")
    print(" QWEN 2.5 14B vs INKLING-2-MINI HEAD-TO-HEAD BENCHMARK")
    print("=================================================================")

    vram_mb = get_vram_usage_mb()
    print(f"Current VRAM with Qwen 14B loaded: {vram_mb:.1f} MB (~{vram_mb / 1024:.2f} GB)")

    qwen_results: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "vram_mb": vram_mb,
    }

    qwen_results["test_1_reasoning"] = evaluate_reasoning()
    qwen_results["test_2_code"] = evaluate_code()
    qwen_results["test_3_tools"] = evaluate_tool_calling()
    qwen_results["test_4_scaling"] = evaluate_scaling_tiers()

    with open("benchmark_qwen_comparison_results.json", "w", encoding="utf-8") as f:
        json.dump(qwen_results, f, indent=2)

    print("\nBenchmark finished. Saved to benchmark_qwen_comparison_results.json")


if __name__ == "__main__":
    main()
