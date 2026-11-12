"""Live capabilities verification for Synap: long contexts, unbounded responses, web search, host CLI, and Docker sandboxing."""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any, cast


GATEWAY_URL = "http://127.0.0.1:8000/v1/chat/completions"


def send_completion(
    messages: list[dict[str, Any]],
    max_tokens: int = -1,
    temperature: float = 0.2,
    universe_id: str = "univ-test-caps",
) -> dict[str, Any]:
    """Send a non-streaming completion to the Synap Gateway."""
    payload = {
        "model": "qwen2.5-14b-instruct",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    headers = {
        "Content-Type": "application/json",
        "X-Synap-Universe": universe_id,
    }
    req = urllib.request.Request(
        GATEWAY_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = cast(dict[str, Any], json.loads(resp.read().decode("utf-8")))
    elapsed = time.perf_counter() - started
    body["wall_time_s"] = elapsed
    return body


def test_1_host_cli_operation() -> dict[str, Any]:
    """Test the model using host_cli to inspect local system information."""
    print("=== TEST 1: Host CLI Operation ===")
    prompt = "Usa la herramienta host_cli para ejecutar 'uname -a' y explicame qué kernel y arquitectura tiene este sistema."
    res = send_completion([{"role": "user", "content": prompt}], max_tokens=1024, universe_id="univ-test-host")
    choice = res["choices"][0]["message"]
    tool_events = res.get("synap", {}).get("tool_events", [])
    print(f"Wall time: {res['wall_time_s']:.2f}s")
    print(f"Tool events: {len(tool_events)}")
    for ev in tool_events:
        print(f"  Tool: {ev.get('tool')} | Status: {ev.get('status')} | Duration: {ev.get('duration_ms')}ms")
    print(f"Assistant Content Preview:\n{choice['content'][:300]}...\n")
    return {
        "name": "host_cli",
        "success": len(tool_events) > 0 and tool_events[0].get("tool") == "host_cli",
        "duration_s": res["wall_time_s"],
        "tool_events": tool_events,
        "reply": choice["content"],
    }


def test_2_docker_sandbox_execution() -> dict[str, Any]:
    """Test the model executing code inside an isolated Docker sandbox."""
    print("=== TEST 2: Docker Sandbox Execution ===")
    prompt = "Calcula el número de Fibonacci número 25 usando la herramienta docker_sandbox con Python y mostrame el resultado."
    res = send_completion([{"role": "user", "content": prompt}], max_tokens=1024, universe_id="univ-test-docker")
    choice = res["choices"][0]["message"]
    tool_events = res.get("synap", {}).get("tool_events", [])
    print(f"Wall time: {res['wall_time_s']:.2f}s")
    print(f"Tool events: {len(tool_events)}")
    for ev in tool_events:
        print(f"  Tool: {ev.get('tool')} | Status: {ev.get('status')} | Duration: {ev.get('duration_ms')}ms")
    print(f"Assistant Content Preview:\n{choice['content'][:300]}...\n")
    return {
        "name": "docker_sandbox",
        "success": len(tool_events) > 0 and tool_events[0].get("tool") == "docker_sandbox",
        "duration_s": res["wall_time_s"],
        "tool_events": tool_events,
        "reply": choice["content"],
    }


def test_3_web_search_with_reranker() -> dict[str, Any]:
    """Test the model searching the live web and synthesizing reranked evidence."""
    print("=== TEST 3: Web Search with Cognitive Reranker ===")
    prompt = "Usa web_search para buscar qué novedades trajo Python 3.13 y resumí los 3 puntos principales."
    res = send_completion([{"role": "user", "content": prompt}], max_tokens=1024, universe_id="univ-test-web-search")
    choice = res["choices"][0]["message"]
    tool_events = res.get("synap", {}).get("tool_events", [])
    print(f"Wall time: {res['wall_time_s']:.2f}s")
    print(f"Tool events: {len(tool_events)}")
    for ev in tool_events:
        print(f"  Tool: {ev.get('tool')} | Status: {ev.get('status')} | Duration: {ev.get('duration_ms')}ms")
    print(f"Assistant Content Preview:\n{choice['content'][:300]}...\n")
    return {
        "name": "web_search",
        "success": len(tool_events) > 0 and tool_events[0].get("tool") == "web_search",
        "duration_s": res["wall_time_s"],
        "tool_events": tool_events,
        "reply": choice["content"],
    }


def test_4_long_context_and_long_response() -> dict[str, Any]:
    """Test ingestion of large context and unbounded long output generation."""
    print("=== TEST 4: Long Context & Unbounded Generation ===")
    # Construct a substantial context of ~4000 words (~5500 tokens)
    section_template = (
        "Módulo Arquitectónico {i}:\n"
        "Este módulo gestiona la capa de persistencia híbrida combinando grafos dirigidos Kùzu "
        "y un log transaccional de eventos episódicos en DuckDB. El mecanismo de spreading activation "
        "opera con decaimiento determinista d=0.85 y penalizaciones cuadráticas para dead ends. "
        "Las consultas vectoriales alimentan HNSW mientras que el cross-encoder reordena los candidatos.\n"
    )
    long_doc = "\n".join(section_template.format(i=i) for i in range(1, 35))
    user_prompt = (
        f"A continuación tenés la especificación de varios módulos de persistencia:\n\n"
        f"{long_doc}\n\n"
        "Efectuá un análisis exhaustivo y detallado comparando la arquitectura de estos módulos. "
        "Desarrollá una respuesta profunda, estructurada con introducción, análisis de componentes, "
        "estrategia de spreading activation y recomendaciones de escalabilidad."
    )
    res = send_completion(
        [{"role": "user", "content": user_prompt}],
        max_tokens=-1, # Unbounded
        temperature=0.3,
        universe_id="univ-test-long-ctx",
    )
    choice = res["choices"][0]["message"]
    synap_meta = res.get("synap", {})
    output_text = choice.get("content", "")
    print(f"Wall time: {res['wall_time_s']:.2f}s")
    print(f"Generated text length: {len(output_text)} chars (~{len(output_text.split())} words)")
    print(f"Total tokens processed: {synap_meta.get('total_tokens')}")
    print(f"Tokens per sec: {synap_meta.get('tokens_per_sec')}")
    print(f"TTFT: {synap_meta.get('ttft_ms')}ms")
    print(f"Zone counts: {synap_meta.get('zone_counts')}")
    print(f"Assistant Content Preview:\n{output_text[:400]}...\n")
    return {
        "name": "long_context_unbounded",
        "output_chars": len(output_text),
        "word_count": len(output_text.split()),
        "duration_s": res["wall_time_s"],
        "total_tokens": synap_meta.get("total_tokens"),
        "tokens_per_sec": synap_meta.get("tokens_per_sec"),
        "ttft_ms": synap_meta.get("ttft_ms"),
        "zone_counts": synap_meta.get("zone_counts"),
    }


def main() -> None:
    results = {}
    results["test_1_host_cli"] = test_1_host_cli_operation()
    results["test_2_docker"] = test_2_docker_sandbox_execution()
    results["test_3_web_search"] = test_3_web_search_with_reranker()
    results["test_4_long_context"] = test_4_long_context_and_long_response()

    print("=== SUMMARY OF CAPABILITIES ===")
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
