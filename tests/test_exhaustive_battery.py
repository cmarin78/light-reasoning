"""Exhaustive live integration, stress, and edge-case battery for Synap Gateway & Engine."""

import json
import time
import urllib.request
import urllib.error
import concurrent.futures

GATEWAY_URL = "http://127.0.0.1:8000"


def make_request(path: str, method: str = "GET", data: dict | None = None, headers: dict | None = None) -> tuple[int, dict, float]:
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
    def test_health_endpoint(self):
        status, data, latency = make_request("/health")
        assert status == 200
        assert data.get("status") == "ok"
        assert latency < 50.0  # sub-50ms health check

    def test_models_endpoint(self):
        status, data, _ = make_request("/v1/models")
        assert status == 200
        assert "data" in data
        ids = [m["id"] for m in data["data"]]
        assert "synap-reasoning-engine" in ids

    def test_graph_stats_endpoint(self):
        status, data, _ = make_request("/api/graph/stats")
        assert status == 200
        assert "concepts" in data
        assert "episodic_events" in data
        assert "decisions" in data

    def test_static_index_serves_html(self):
        req = urllib.request.Request(f"{GATEWAY_URL}/")
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            content = resp.read().decode("utf-8")
            assert "<!DOCTYPE html>" in content
            assert "Synap" in content
            assert "katex" in content


class TestMultiverseAndSessionReset:
    def test_universes_list_and_creation(self):
        test_univ = f"univ-battery-{int(time.time())}"
        status, data, _ = make_request("/api/universes", method="POST", data={"universe_id": test_univ})
        assert status == 200
        assert test_univ in data.get("universes", [])

    def test_universe_reset_endpoint(self):
        status, data, _ = make_request("/api/universes/univ-default/reset", method="POST")
        assert status == 200
        assert data.get("status") == "ok"
        assert data.get("universe_id") == "univ-default"


class TestValidationAndEdgeCases:
    def test_empty_messages_returns_400(self):
        status, data, _ = make_request("/v1/chat/completions", method="POST", data={"messages": []})
        assert status == 400

    def test_invalid_universe_creation_rejects_empty_id(self):
        status, data, _ = make_request("/api/universes", method="POST", data={"universe_id": ""})
        assert status == 400


class TestCognitiveNegativeTransferAndSemanticRetrieval:
    def test_unrelated_query_has_no_false_dead_ends(self):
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

    def test_dead_end_query_triggers_warning_with_penalty(self):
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
    def test_unbounded_flag_propagation(self):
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

    def test_capped_generation_finish_reason_length(self):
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
    def test_streaming_event_stream_frames(self):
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
    def test_concurrent_requests_no_kuzu_locks(self):
        def worker(idx: int):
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
