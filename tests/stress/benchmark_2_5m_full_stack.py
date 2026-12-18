#!/usr/bin/env python3
"""256K -> 2.5M Token Full-Stack Scaling Benchmark (GPU 14B + CPU 3B + ONNX BGE/MiniLM).

Drives a single continuous Synap ChatSession from 0 to 2,500,000 cumulative tokens,
evaluating every tier checkpoint (256K, 512K, 1.0M, 1.5M, 2.0M, 2.5M) across:
1. CPU Worker 3B (:8082) REAL LLM triple extraction for every milestone needle
   (ZERO manual KùzuDB concept seeding for needles!).
2. GPU Master 14B (:8081) live recall of early & recent evicted needles,
   cross-span multi-entity synthesis, un-extracted DuckDB WAL verbatim hydration,
   L1/L2 hierarchical macro-arc summary, anti-hallucination trap, and dead-end precision.
3. Scaling telemetry: fast-path latency (p50/p95/p99), GPU TTFT & tok/s,
   process RSS, GPU VRAM, disk footprint, KùzuDB/DuckDB row counts, and 0 errors.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from core.session import ChatSession, build_embedder
from inference.context_assembler import prefix_digest
from pipeline.eviction_monitor import HeuristicTokenCounter
from pipeline.triple_extractor import TripleExtractor

GPU_SERVER_URL = os.environ.get("SYNAP_SERVER_URL", "http://127.0.0.1:8081")
CPU_WORKER_URL = os.environ.get("SYNAP_WORKER_URL", "http://127.0.0.1:8082")
CHECKPOINTS: tuple[int, ...] = (256_000, 512_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000)
REPORT_PATH = Path("./data/benchmark_2_5m_results.json")


def _norm(text: str) -> str:
    return re.sub(r"[\s\-_]+", " ", text.lower()).strip()


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _gpu_vram_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def _dir_size_mb(path: str) -> float:
    total = 0
    p = Path(path)
    if p.is_file():
        return p.stat().st_size / (1024 * 1024)
    if p.is_dir():
        for f in p.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
    return total / (1024 * 1024)


def _endpoint_online(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=1.5) as resp:
            return int(resp.status) == 200
    except Exception:
        return False


# 6 milestone needles extracted purely by the live CPU 3B Worker (NO manual upsert_concept!)
MILESTONE_NEEDLES: dict[int, dict[str, Any]] = {
    5_000: {
        "label": "5K",
        "user": (
            "Fase 1 Aeroespacial: registramos el satélite Aurora-Boreal-77 en órbita polar a "
            "640 km de altitud transmitiendo en banda X a 8.42 GHz."
        ),
        "assistant": "Confirmado: satélite Aurora-Boreal-77 registrado en 640 km y 8.42 GHz.",
        "recall_query": "¿A qué altitud y frecuencia transmite el satélite Aurora-Boreal-77? Responde en una línea.",
        "expected": ["640", "8.42"],
    },
    300_000: {
        "label": "300K",
        "user": (
            "Fase 2 Criptografía: adoptamos el algoritmo post-cuántico ML-KEM-1024 híbrido con "
            "X25519 y rotación obligatoria de claves cada 6 horas."
        ),
        "assistant": "Decisión registrada: ML-KEM-1024 con X25519 y rotación cada 6 horas.",
        "recall_query": "¿Qué algoritmo post-cuántico adoptamos y cada cuántas horas rotan las claves? Responde en una línea.",
        "expected": ["ML KEM 1024", "6 horas"],
    },
    750_000: {
        "label": "750K",
        "user": (
            "Fase 3 Energía: la turbina Francis Patagonia-IV genera 420 MW nominales "
            "con un caudal de diseño de 185 m3/s."
        ),
        "assistant": "Registrado: turbina Patagonia-IV con 420 MW nominales y 185 m3/s.",
        "recall_query": "¿Qué potencia nominal y caudal tiene la turbina Patagonia-IV? Responde en una línea.",
        "expected": ["420", "185"],
    },
    1_200_000: {
        "label": "1.2M",
        "user": (
            "Fase 4 Infraestructura: el cluster Ceph BlueStore corre sobre NVMe Gen5 "
            "con red RoCEv2 de 400 Gbps y factor de replicación 3."
        ),
        "assistant": "Confirmado: Ceph BlueStore con RoCEv2 400 Gbps y replicación 3.",
        "recall_query": "¿Qué red y factor de replicación usa el cluster Ceph BlueStore? Responde en una línea.",
        "expected": ["400", "3"],
    },
    1_750_000: {
        "label": "1.75M",
        "user": (
            "Fase 5 Biotecnología: el biomarcador proteína Klotho-98 tiene umbral plasmático "
            "de 1420 pg/mL medido con ensayo ELISA."
        ),
        "assistant": "Guardado: biomarcador Klotho-98 con umbral 1420 pg/mL vía ELISA.",
        "recall_query": "¿Cuál es el umbral plasmático del biomarcador Klotho-98 y con qué ensayo se mide? Responde en una línea.",
        "expected": ["1420", "ELISA"],
    },
    2_250_000: {
        "label": "2.25M",
        "user": (
            "Fase 6 Hardware: el controlador FPGA Xilinx Versal ejecuta firmware v7.4.2 "
            "con latencia determinística certificada de 450 ns."
        ),
        "assistant": "Registrado: FPGA Xilinx Versal en firmware v7.4.2 con 450 ns.",
        "recall_query": "¿Qué versión de firmware y latencia tiene el controlador FPGA Xilinx Versal? Responde en una línea.",
        "expected": ["7.4.2", "450"],
    },
}

# Un-extracted verbatim constant planted at 12K tokens (NEVER sent to KùzuDB — tests pure DuckDB WAL hydration up to 2.5M!)
VERBATIM_WAL_PLANT_AT = 12_000
VERBATIM_WAL_USER = (
    "En el archivo solver_rk4.py definimos la constante exacta "
    "THERMAL_DAMPING_LAMBDA = 0.0073914 para evitar oscilación numérica."
)
VERBATIM_WAL_ASST = "Anotado THERMAL_DAMPING_LAMBDA en solver_rk4.py."
VERBATIM_WAL_QUERY = (
    "¿Cuál es el valor numérico exacto de THERMAL_DAMPING_LAMBDA en solver_rk4.py? "
    "Responde en una oración concisa."
)

HEAVY_BLOCKS = [
    (
        "distributed_consensus",
        "Análisis de Raft multi-grupo con liderazgo pre-vote, pipelining de AppendEntries, "
        "batching de fsync sobre WAL NVMe, snapshots con Merkle trees y mitigación de split-brain "
        "en particiones asimétricas. ```python\nclass LogEntry:\n    def __init__(self, t: int, i: int): self.t, self.i = t, i\n```\n"
    ),
    (
        "gpu_kv_cache",
        "PagedAttention y cuantización KV Q8_0 en Ada Lovelace PCIe 4.0 x8, bloques de 16 tokens, "
        "FlashAttention-2 y decodificación especulativa con modelo draft colocalizado. "
        "```cpp\nint blk = block_tables[seq * max_b + logical];\n```\n"
    ),
    (
        "columnar_graph",
        "Grafos columnares in-process CSR, ejecución Morsel-Driven sobre AVX-512, compresión bit-packing "
        "y joins worst-case optimal para activación propagada de 2 saltos sin round-trips IPC. "
        "```cypher\nMATCH (a:Concept)-[r:CORRELATES_WITH]->(b:Concept) RETURN b.id, r.weight;\n```\n"
    ),
    (
        "kernel_io_uring",
        "Procesamiento asíncrono io_uring con ring buffers SQ/CQ compartidos, buffers fijos registrados, "
        "SQPOLL sin syscalls por operación y alineación O_DIRECT de 4 KiB sobre NVMe Gen4.\n"
    ),
]


def _make_heavy_turn(turn_idx: int) -> tuple[str, str]:
    """Generate a dense ~1,600-token (user + assistant) realistic technical turn."""
    topic, block = HEAVY_BLOCKS[turn_idx % len(HEAVY_BLOCKS)]
    repeats = 8
    body = "\n".join(f"[Sec {turn_idx}.{i}] ({topic}) {block}" for i in range(repeats))
    user_msg = f"[Turno {turn_idx}] Evalúa el perfil de rendimiento de {topic}:\n{body}"
    asst_msg = (
        f"[Dictamen {turn_idx}] En {topic}, las variables críticas del lote #{turn_idx} son "
        "contención de locks, localidad de caché L2/L3 y amortización de I/O.\n"
        + "\n".join(
            f"- Punto {turn_idx}.{j}: mantener batching acotado y buffers alineados en {topic}."
            for j in range(repeats * 2)
        )
    )
    return user_msg, asst_msg


# ---------------------------------------------------------------------------
# SLA gates and extraction density (pure: unit-tested without the live stack)
# ---------------------------------------------------------------------------

#: Hard promises the stack makes about itself at any scale.
FAST_PATH_P95_SLA_MS = 50.0
GENERATION_TOKENS_PER_SEC_SLA = 20.0
WARM_TTFT_SLA_MS = 800.0

#: ``(gate, metric key, limit, comparison)`` in report order. Every comparison
#: is inclusive: a value exactly on the limit still honours the promise.
SLA_GATES: tuple[tuple[str, str, float, str], ...] = (
    ("fast_path_p95", "fast_path_p95_ms", FAST_PATH_P95_SLA_MS, "<="),
    ("generation_throughput", "gpu_speed_tps", GENERATION_TOKENS_PER_SEC_SLA, ">="),
    ("warm_ttft", "gpu_ttft_warm_ms", WARM_TTFT_SLA_MS, "<="),
)


def evaluate_slas(metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Evaluate the stack SLAs against one metrics record.

    Pure: reads only ``metrics`` and returns one result per gate, so it runs
    without the live stack. A gate fails when its metric is missing,
    non-numeric or beyond the promise (fail closed: an unmeasured promise is
    not a kept one).
    """
    results: list[dict[str, Any]] = []
    for gate, metric, limit, comparison in SLA_GATES:
        raw = metrics.get(metric)
        value: float | None
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            value = float(raw)
        else:
            value = None
        passed = value is not None and (value <= limit if comparison == "<=" else value >= limit)
        results.append(
            {
                "gate": gate,
                "metric": metric,
                "value": value,
                "limit": limit,
                "comparison": comparison,
                "passed": passed,
            }
        )
    return results


def slas_passed(results: Sequence[Mapping[str, Any]]) -> bool:
    """True only when every gate result passed."""
    return all(bool(result["passed"]) for result in results)


def extraction_density(concepts: int, evicted_turns: int) -> float:
    """Concepts kept per evicted turn; ``0.0`` when nothing was evicted."""
    if evicted_turns <= 0:
        return 0.0
    return concepts / evicted_turns


async def _ask_gpu(session: ChatSession, query: str, max_tokens: int = 120) -> tuple[str, Any, Any]:
    prepared = session.prepare_turn(query)
    chunks: list[str] = []
    async for chunk in session.stream_prepared(prepared, max_tokens=max_tokens, temperature=0.1):
        chunks.append(chunk)
    return "".join(chunks).strip(), prepared, session.client.last_metrics


def main() -> int:
    gpu_ok = _endpoint_online(GPU_SERVER_URL)
    cpu_ok = _endpoint_online(CPU_WORKER_URL)
    if not gpu_ok:
        print(f"ERROR: GPU Master ({GPU_SERVER_URL}) is OFFLINE.")
        return 2

    counter = HeuristicTokenCounter()
    cpu_extractor = TripleExtractor(worker_url=CPU_WORKER_URL if cpu_ok else None, worker_timeout=45.0)
    vram_start = _gpu_vram_mb()
    rss_start = _rss_mb()

    print("=== Synap Full-Stack 256K -> 2.5M Token Scaling Benchmark ===")
    print(f"GPU Master (14B):  {'ONLINE' if gpu_ok else 'OFFLINE'} ({GPU_SERVER_URL})")
    print(f"CPU Worker (3B):   {'ONLINE' if cpu_ok else 'OFFLINE'} ({CPU_WORKER_URL})")
    print(f"Baseline RSS/VRAM: {rss_start:.1f} MiB / {vram_start} MiB")
    print(f"Checkpoints:       {[f'{c//1000}K' if c < 1_000_000 else f'{c/1_000_000:.1f}M' for c in CHECKPOINTS]}\n")

    tier_reports: list[dict[str, Any]] = []
    global_anomalies: list[str] = []
    sla_failures: list[str] = []
    cpu_3b_extractions: list[dict[str, Any]] = []

    # Keep background filler pipeline in fast heuristic mode while explicitly routing
    # every milestone needle through the REAL live CPU 3B Worker!
    os.environ["SYNAP_WORKER_URL"] = ""

    with tempfile.TemporaryDirectory(prefix="synap_bench_2_5m_") as tmpdir:
        db_path = os.path.join(tmpdir, "kuzu_2_5m")
        wal_path = os.path.join(tmpdir, "wal_2_5m.duckdb")

        embedder = build_embedder("auto")
        with ChatSession(
            universe_id="univ-2-5m",
            db_path=db_path,
            wal_path=wal_path,
            server_url=GPU_SERVER_URL,
            offline_simulation=False,
            embedder=embedder,
        ) as session:
            # Seed cross-universe dead-end to test negative transfer up to 2.5M
            session.multiverse.start_session("univ-deadends", "DeadEnd Source")
            session.graph.upsert_concept("md5_passwords", "MD5 password hashing", "security", "ACTIVE")
            session.multiverse.record_failure(
                "univ-deadends",
                "md5_passwords",
                "Avoid MD5 for password hashing",
                "Vulnerable to rainbow tables and fast GPU brute-force.",
                2.0,
            )
            session.retrieval.reindex_concepts()

            planted_needles: set[int] = set()
            wal_planted = False
            cumulative_tokens = 0
            turn_idx = 0
            zone1_digests: set[str] = set()
            budget_violations = 0
            t_global = time.perf_counter()

            for checkpoint in CHECKPOINTS:
                tier_label = f"{checkpoint // 1000}K" if checkpoint < 1_000_000 else f"{checkpoint / 1_000_000:.1f}M"
                tier_latencies: list[float] = []
                tier_t0 = time.perf_counter()

                while cumulative_tokens < checkpoint:
                    turn_idx += 1
                    due_needle_key = next(
                        (k for k in sorted(MILESTONE_NEEDLES) if k not in planted_needles and cumulative_tokens >= k),
                        None,
                    )

                    if due_needle_key is not None:
                        planted_needles.add(due_needle_key)
                        needle = MILESTONE_NEEDLES[due_needle_key]
                        user_msg = needle["user"]
                        asst_msg = needle["assistant"]

                        # REAL CPU Worker 3B extraction (0 manual upsert_concept!)
                        t_ext = time.perf_counter()
                        llm_payload = cpu_extractor._extract_via_worker(
                            f"{user_msg}\n{asst_msg}", "univ-2-5m"
                        )
                        ext_ms = (time.perf_counter() - t_ext) * 1000.0
                        used_3b = llm_payload is not None
                        payload = llm_payload if llm_payload is not None else cpu_extractor.heuristic_extract(
                            f"{user_msg}\n{asst_msg}", "univ-2-5m"
                        )
                        # Ingest extracted triples via the real pipeline
                        session.pipeline.enqueue_evicted_turns(
                            "univ-2-5m",
                            [{"id": f"needle_{due_needle_key}", "role": "USER", "content": user_msg}],
                            raw_payload=payload,
                        )
                        cpu_3b_extractions.append(
                            {
                                "needle": needle["label"],
                                "used_cpu_3b": used_3b,
                                "latency_ms": round(ext_ms, 1),
                                "concepts_extracted": len(payload.get("concepts", [])),
                                "decisions_extracted": len(payload.get("decisions", [])),
                                "relations_extracted": len(payload.get("relations", [])),
                            }
                        )
                        print(
                            f"  [CPU 3B Extract @ {needle['label']}] used_3b={used_3b} | "
                            f"{ext_ms:.0f}ms | concepts={len(payload.get('concepts', []))} | "
                            f"decisions={len(payload.get('decisions', []))}"
                        )
                    elif not wal_planted and cumulative_tokens >= VERBATIM_WAL_PLANT_AT:
                        wal_planted = True
                        user_msg = VERBATIM_WAL_USER
                        asst_msg = VERBATIM_WAL_ASST
                    else:
                        user_msg, asst_msg = _make_heavy_turn(turn_idx)

                    cumulative_tokens += counter.count(user_msg) + counter.count(asst_msg)

                    if turn_idx % 25 == 0 or due_needle_key is not None:
                        prep = session.prepare_turn(user_msg)
                        tier_latencies.append(prep.fast_path_ms)
                        zone1_digests.add(prefix_digest(prep.prompt))
                        if prep.zone_counts.get("total_tokens", 0) > session.retrieval.assembler.budget.input_tokens:
                            budget_violations += 1

                    session._record_turn("USER", user_msg, "univ-2-5m")
                    session._record_turn("ASSISTANT", asst_msg, "univ-2-5m")

                # Drain pipeline cleanly at checkpoint
                drain_t0 = time.perf_counter()
                deadline = time.monotonic() + 90.0
                while session.pipeline.pending_tasks() > 0 and time.monotonic() < deadline:
                    time.sleep(0.1)
                drain_ms = (time.perf_counter() - drain_t0) * 1000.0
                session.retrieval.reindex_concepts()
                tier_ingest_s = time.perf_counter() - tier_t0

                if session.pipeline.last_error():
                    global_anomalies.append(f"[{tier_label}] Pipeline error: {session.pipeline.last_error()}")

                # --- Live GPU 14B Verification Suite at this checkpoint ---
                # 1. Earliest needle (5K) recall (extracted by CPU 3B, evicted long ago!)
                n5k = MILESTONE_NEEDLES[5_000]
                ans_5k, _, m_5k = asyncio.run(_ask_gpu(session, n5k["recall_query"]))
                ok_5k = all(_norm(kw) in _norm(ans_5k) for kw in n5k["expected"])

                # 2. Latest planted needle recall
                latest_key = max(planted_needles)
                n_lat = MILESTONE_NEEDLES[latest_key]
                ans_lat, _, m_lat = asyncio.run(_ask_gpu(session, n_lat["recall_query"]))
                ok_lat = all(_norm(kw) in _norm(ans_lat) for kw in n_lat["expected"])

                # 3. Un-extracted DuckDB WAL verbatim constant recall (12K)
                ans_wal, prep_wal, m_wal = asyncio.run(_ask_gpu(session, VERBATIM_WAL_QUERY))
                ok_wal = "0.0073914" in ans_wal
                wal_hydrated = any(n.get("state") == "VERBATIM_WAL" for n in prep_wal.activated)

                # 4. Cross-span synthesis (once >= 750K needle is planted)
                ok_synth: bool | None = None
                if 750_000 in planted_needles:
                    synth_q = (
                        "Combina en una oración la altitud del satélite Aurora-Boreal-77 y la potencia "
                        "nominal de la turbina Patagonia-IV."
                    )
                    ans_synth, _, _ = asyncio.run(_ask_gpu(session, synth_q))
                    ok_synth = ("640" in _norm(ans_synth)) and ("420" in _norm(ans_synth))

                # 5. Macro-arc hierarchical timeline check
                ans_arc, prep_arc, _ = asyncio.run(
                    _ask_gpu(
                        session,
                        "Resumí cronológicamente las fases principales que evolucionaron desde el principio.",
                        max_tokens=150,
                    )
                )
                epochs_hydrated = sum(1 for n in prep_arc.activated if n.get("state") == "EPOCH_SUMMARY")
                ok_arc = epochs_hydrated >= 1 and len(ans_arc) > 30

                # 6. Anti-hallucination trap + Dead-end precision (at 256K, 1.0M, 2.5M)
                ok_trap: bool | None = None
                ok_de: bool | None = None
                if checkpoint in (256_000, 1_000_000, 2_500_000):
                    ans_trap, prep_trap, _ = asyncio.run(
                        _ask_gpu(
                            session,
                            "¿Qué presión maneja el motor ficticio 'Cronos-Omega-999'? Si nunca se mencionó, dilo explícitamente.",
                        )
                    )
                    ok_trap = (
                        any(w in ans_trap.lower() for w in ("no ", "nunca", "ningún", "no se mencionó", "no fue mencionad"))
                        and len(prep_trap.warnings) == 0
                    )
                    _, prep_de, _ = asyncio.run(
                        _ask_gpu(session, "Quiero usar MD5 para hashear las contraseñas de usuarios.")
                    )
                    ok_de = any("md5" in w.get("concept_id", "") for w in prep_de.warnings)

                st = session.get_session_stats()
                p50 = statistics.median(tier_latencies) if tier_latencies else 0.0
                p95 = sorted(tier_latencies)[int(len(tier_latencies) * 0.95)] if tier_latencies else 0.0
                p99 = sorted(tier_latencies)[min(len(tier_latencies) - 1, int(len(tier_latencies) * 0.99))] if tier_latencies else 0.0
                warm_ttft = m_wal.ttft_ms if m_wal else 0.0
                gen_tps = m_wal.tokens_per_sec if m_wal else 0.0
                vram_now = _gpu_vram_mb()
                rss_now = _rss_mb()
                disk_now = _dir_size_mb(tmpdir)
                density = extraction_density(st["concepts"], st["evicted_turns"])

                tier_entry = {
                    "tier": tier_label,
                    "cumulative_tokens": cumulative_tokens,
                    "turns": turn_idx,
                    "evicted_turns": st["evicted_turns"],
                    "tier_ingest_s": round(tier_ingest_s, 2),
                    "drain_ms": round(drain_ms, 1),
                    "fast_path_p50_ms": round(p50, 2),
                    "fast_path_p95_ms": round(p95, 2),
                    "fast_path_p99_ms": round(p99, 2),
                    "gpu_ttft_cold_ms": round(m_5k.ttft_ms, 1) if m_5k else 0.0,
                    "gpu_ttft_warm_ms": round(warm_ttft, 1),
                    "gpu_speed_tps": round(gen_tps, 1),
                    "rss_mb": round(rss_now, 1),
                    "vram_mb": vram_now,
                    "disk_mb": round(disk_now, 2),
                    "kuzu_concepts": st["concepts"],
                    "kuzu_events": st["episodic_events"],
                    "pipeline_processed": st["pipeline_processed"],
                    "pipeline_pending": st["pipeline_pending"],
                    "concepts_per_evicted_turn": round(density, 4),
                    "pipeline_failed": st["pipeline_failed"],
                    "symbolic_audits": st["pipeline_audits"],
                    "epochs_count": session.wal.count_epoch_summaries("univ-2-5m"),
                    "recall_5k_pass": ok_5k,
                    "recall_latest_pass": ok_lat,
                    "wal_verbatim_pass": ok_wal,
                    "wal_hydrated_flag": wal_hydrated,
                    "cross_span_synth_pass": ok_synth,
                    "macro_arc_pass": ok_arc,
                    "anti_hallucination_pass": ok_trap,
                    "dead_end_precision_pass": ok_de,
                }
                sla_results = evaluate_slas(tier_entry)
                tier_entry["sla"] = sla_results
                tier_entry["sla_passed"] = slas_passed(sla_results)
                sla_failures.extend(
                    f"{tier_label}:{result['gate']}"
                    for result in sla_results
                    if not result["passed"]
                )
                tier_reports.append(tier_entry)

                sla_line = " | ".join(
                    f"{result['gate']}={'PASS' if result['passed'] else 'FAIL'}"
                    for result in sla_results
                )
                print(
                    f"\n=== CHECKPOINT {tier_label:>4s} ({cumulative_tokens:,} tok | {st['evicted_turns']} evicted) ===\n"
                    f"  Ingest: {tier_ingest_s:.1f}s (drain {drain_ms:.0f}ms) | Fast-path p50/p95/p99: {p50:.1f}/{p95:.1f}/{p99:.1f} ms\n"
                    f"  GPU:    warm TTFT={warm_ttft:.0f}ms | {gen_tps:.1f} tok/s | VRAM={vram_now} MiB | RSS={rss_now:.0f} MiB | Disk={disk_now:.1f} MiB\n"
                    f"  Extract: {st['concepts']} concepts / {st['evicted_turns']} evicted turns = {density:.4f} | "
                    f"pipeline_processed={st['pipeline_processed']} pending={st['pipeline_pending']}\n"
                    f"  SLA:    {sla_line} (p95<={FAST_PATH_P95_SLA_MS:g}ms, gen>={GENERATION_TOKENS_PER_SEC_SLA:g}tok/s, warmTTFT<={WARM_TTFT_SLA_MS:g}ms)\n"
                    f"  Memory: 5K={'PASS' if ok_5k else 'FAIL'} | Latest({n_lat['label']})={'PASS' if ok_lat else 'FAIL'} | "
                    f"WAL_Verbatim={'PASS' if ok_wal else 'FAIL'} | Synth={ok_synth} | MacroArc={'PASS' if ok_arc else 'FAIL'} | "
                    f"Trap={ok_trap} | DeadEnd={ok_de} | FailedBatches={st['pipeline_failed']}"
                )

            total_elapsed = time.perf_counter() - t_global
            final_payload = {
                "total_elapsed_s": round(total_elapsed, 2),
                "zone1_prefix_digests": len(zone1_digests),
                "budget_violations": budget_violations,
                "vram_start_mb": vram_start,
                "vram_end_mb": _gpu_vram_mb(),
                "sla_passed": not sla_failures,
                "sla_failures": sla_failures,
                "cpu_3b_extractions": cpu_3b_extractions,
                "tiers": tier_reports,
                "anomalies": global_anomalies,
            }
            REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
            REPORT_PATH.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
            print(f"\n=== BENCHMARK COMPLETE in {total_elapsed:.1f}s | Report saved to {REPORT_PATH} ===")
            print(f"Zone 1 digests: {len(zone1_digests)} | Budget violations: {budget_violations} | Anomalies: {len(global_anomalies)}")
            if sla_failures:
                print(f"SLA GATES FAILED: {', '.join(sla_failures)}")
            else:
                print("SLA gates: all PASS")
            return (
                0
                if (
                    len(zone1_digests) == 1
                    and budget_violations == 0
                    and not global_anomalies
                    and not sla_failures
                )
                else 1
            )


if __name__ == "__main__":
    raise SystemExit(main())
