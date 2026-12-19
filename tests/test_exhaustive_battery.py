"""Exhaustive live integration, stress, and edge-case battery for Synap Gateway & Engine."""

import json
import pytest
import statistics
import time
import urllib.request
import urllib.error
import concurrent.futures
from typing import Any

import pytest

pytestmark = pytest.mark.live

GATEWAY_URL = "http://127.0.0.1:8000"


def make_request(path: str, method: str = "GET", data: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict[str, Any], float]:
    url = f"{GATEWAY_URL}{path}"
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    body = None
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            content = resp.read().decode("utf-8")
            return resp.status, json.loads(content) if content else {}, elapsed_ms
    except urllib.error.HTTPError as err:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        content = err.read().decode("utf-8")
        try:
            payload = json.loads(content)
        except Exception:
            payload = {"detail": content}
        return err.code, payload, elapsed_ms


class TestGatewayHealthAndDiscovery:
    @pytest.mark.load_sensitive
    def test_health_endpoint(self) -> None:
        samples = []
        for _ in range(5):
            status, data, latency = make_request("/health")
            assert status == 200
            assert data.get("status") == "ok"
            samples.append(latency)
        # The median, not one sample: a single scheduler hiccup on a loaded
        # machine must not fail the whole marked run.  Observed baseline on an
        # idle machine is 40-62 ms, so 200 ms still catches a pathological
        # regression without asserting a budget the endpoint never met.
        median = statistics.median(samples)
        assert median < 200.0, f"median health latency {median:.1f} ms; samples={samples}"

    def test_models_endpoint(self) -> None:
        status, data, _ = make_request("/v1/models")
        assert status == 200
        assert "data" in data
        ids = [m["id"] for m in data["data"]]
        assert "synap-reasoning-engine" in ids

    def test_graph_stats_endpoint(self) -> None:
        status, data, _ = make_request("/api/graph/stats")
        assert status == 200
        assert "concepts" in data
        assert "episodic_events" in data
        assert "decisions" in data

    def test_static_index_serves_html(self) -> None:
        req = urllib.request.Request(f"{GATEWAY_URL}/")
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            content = resp.read().decode("utf-8")
            assert "<!DOCTYPE html>" in content
            assert "Synap" in content
            assert "katex" in content


class TestMultiverseAndSessionReset:
    def test_universes_list_and_creation(self) -> None:
        test_univ = f"univ-battery-{int(time.time())}"
        status, data, _ = make_request("/api/universes", method="POST", data={"universe_id": test_univ})
        assert status == 200
        assert test_univ in data.get("universes", [])

    def test_universe_reset_endpoint(self) -> None:
        status, data, _ = make_request("/api/universes/univ-default/reset", method="POST")
        assert status == 200
        assert data.get("status") == "ok"
        assert data.get("universe_id") == "univ-default"


class TestValidationAndEdgeCases:
    def test_empty_messages_returns_400(self) -> None:
        status, data, _ = make_request("/v1/chat/completions", method="POST", data={"messages": []})
        assert status == 400

    def test_invalid_universe_creation_rejects_empty_id(self) -> None:
        status, data, _ = make_request("/api/universes", method="POST", data={"universe_id": ""})
        assert status == 400


class TestCognitiveNegativeTransferAndSemanticRetrieval:
    def test_unrelated_query_has_no_false_dead_ends(self) -> None:
        payload = {
            "model": "synap-reasoning-engine",
            "messages": [{"role": "user", "content": "Explicame el teorema fundamental del calculo y derivadas parciales"}],
            "stream": False,
            "max_tokens": 64
        }
        status, data, _ = make_request("/v1/chat/completions", method="POST", data=payload, headers={"X-Synap-Universe": "univ-default"})
        assert status == 200
        synap = data.get("synap", {})
        assert synap.get("warnings") == [], f"Unexpected warnings: {synap.get('warnings')}"

    def test_dead_end_query_triggers_warning_with_penalty(self) -> None:
        payload = {
            "model": "synap-reasoning-engine",
            "messages": [{"role": "user", "content": "Quiero implementar sincronizacion con lock global en la base de datos"}],
            "stream": False,
            "max_tokens": 64
        }
        status, data, _ = make_request("/v1/chat/completions", method="POST", data=payload, headers={"X-Synap-Universe": "univ-default"})
        assert status == 200
        synap = data.get("synap", {})
        warnings = synap.get("warnings", [])
        assert len(warnings) > 0
        assert any(w.get("concept_id") == "global_database_lock" for w in warnings)
        assert any(w.get("penalty_weight") >= 1.8 for w in warnings)


class TestUnboundedAndBoundedGeneration:
    def test_unbounded_flag_propagation(self) -> None:
        payload = {
            "model": "synap-reasoning-engine",
            "messages": [{"role": "user", "content": "Di exactamente la palabra 'CONFIRMADO' y nada mas"}],
            "stream": False,
            "max_tokens": -1
        }
        status, data, _ = make_request("/v1/chat/completions", method="POST", data=payload)
        assert status == 200
        synap = data.get("synap", {})
        assert synap.get("unbounded") is True
        assert synap.get("finish_reason") == "stop"

    def test_capped_generation_finish_reason_length(self) -> None:
        payload = {
            "model": "synap-reasoning-engine",
            "messages": [{"role": "user", "content": "Escribe un poema muy largo de 500 palabras sobre la arquitectura hexagonal"}],
            "stream": False,
            "max_tokens": 16
        }
        status, data, _ = make_request("/v1/chat/completions", method="POST", data=payload)
        assert status == 200
        synap = data.get("synap", {})
        assert synap.get("finish_reason") == "length"


class TestStreamingSSEProtocol:
    def test_streaming_event_stream_frames(self) -> None:
        url = f"{GATEWAY_URL}/v1/chat/completions"
        body = json.dumps({
            "model": "synap-reasoning-engine",
            "messages": [{"role": "user", "content": "Cuenta del 1 al 3"}],
            "stream": True,
            "max_tokens": 32
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            raw = resp.read().decode("utf-8")
            assert "data: " in raw
            assert "data: [DONE]" in raw


class TestConcurrencyAndThreadSafety:
    def test_concurrent_requests_no_kuzu_locks(self) -> None:
        def worker(idx: int) -> tuple[int, dict[str, Any], float]:
            p = {
                "model": "synap-reasoning-engine",
                "messages": [{"role": "user", "content": f"Responde solo con el numero {idx}"}],
                "stream": False,
                "max_tokens": 10
            }
            return make_request("/v1/chat/completions", method="POST", data=p)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(worker, i) for i in range(4)]
            results = [f.result() for f in futures]

        for status, data, latency in results:
            assert status == 200, f"Concurrent request failed: {data}"
            assert "choices" in data


class TestServerSideThreadPersistence:
    def test_thread_crud_lifecycle(self) -> None:
        thread_id = f"test-thread-{int(time.time())}"
        payload = {
            "id": thread_id,
            "universe_id": "univ-default",
            "title": "Persistent Test Conversation",
            "messages": [
                {"role": "user", "content": "Hola mundo"},
                {"role": "assistant", "content": "Hola! En que te puedo ayudar?"}
            ],
            "created_at": int(time.time() * 1000),
            "updated_at": int(time.time() * 1000),
        }
        # 1. Create thread
        status, data, _ = make_request("/api/threads", method="POST", data=payload)
        assert status == 200
        saved = data.get("thread", data)
        assert saved.get("id") == thread_id

        # 2. List threads and verify presence
        status, threads_resp, _ = make_request("/api/threads", method="GET")
        assert status == 200
        threads = threads_resp.get("threads", threads_resp)
        assert isinstance(threads, list)
        matching = [t for t in threads if t.get("id") == thread_id]
        assert len(matching) == 1
        assert matching[0].get("message_count") == 2

        # 3. Retrieve full thread
        status, full, _ = make_request(f"/api/threads/{thread_id}", method="GET")
        assert status == 200
        assert len(full.get("messages", [])) == 2

        # 4. Delete thread
        status, deleted, _ = make_request(f"/api/threads/{thread_id}", method="DELETE")
        assert status == 200
        assert deleted.get("thread_id") == thread_id or deleted.get("deleted") == thread_id

        # 5. Verify thread no longer exists (404)
        status, _, _ = make_request(f"/api/threads/{thread_id}", method="GET")
        assert status == 404


class TestDeadEndsEndpoint:
    def test_get_dead_ends_api(self) -> None:
        status, data, _ = make_request("/api/graph/dead-ends", method="GET")
        assert status == 200
        assert "dead_ends" in data
        dead_ends = data.get("dead_ends", [])
        assert len(dead_ends) > 0
        assert any(d.get("concept_id") == "global_database_lock" for d in dead_ends)
