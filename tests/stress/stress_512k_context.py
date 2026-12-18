#!/usr/bin/env python3
"""512K-Token Heavy Context Saturation, Overflow & Coherence Stress Test.

Feeds >= 512,000 real tokens (~2.1 MB of dense technical dialogue, code, stack
traces, and architectural specs) into a single Synap ChatSession, forcing ~29x
Zone 3 FIFO eviction cycles while stressing:
1. Hard 32k context-budget ceiling (0 overflows to llama-server).
2. Oversized single-turn injection (22k-token log/code paste > Zone 3 buffer).
3. RSS memory, disk footprint (KùzuDB / DuckDB WAL / USearch), and GPU VRAM stability.
4. AsyncExtractionPipeline backpressure, dropped/failed batches, and symbolic audits.
5. Fast-path latency (p50 / p95 / p99) under dense graph + 512K cumulative load.
6. Live Qwen 2.5 14B GPU recall across the 512K span (5k, 100k, 256k, 384k, 505k),
   cross-span synthesis, anti-hallucination trap, and dead-end precision.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from core.session import ChatSession, build_embedder
from inference.context_assembler import ContextBudgetError, prefix_digest
from pipeline.eviction_monitor import HeuristicTokenCounter

SERVER_URL = os.environ.get("SYNAP_SERVER_URL", "http://127.0.0.1:8081")
DEFAULT_TARGET_TOKENS = 512_000


def _norm(text: str) -> str:
    return re.sub(r"[\s\-_]+", " ", text.lower()).strip()


def _rss_mb() -> float:
    """Return current process RSS in MiB (Linux ru_maxrss is in KiB)."""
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


def _server_online(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=1.0) as resp:
            return int(resp.status) == 200
    except Exception:
        return False


# 6 needles distributed across the 512,000-token span (at ~5k, 100k, 256k, 384k, 450k, 505k)
NEEDLES_AT_TOKENS: dict[int, dict[str, Any]] = {
    5_000: {
        "concept_id": "satelite_aurora_boreal_77",
        "concept_name": "Satélite Aurora-Boreal-77 órbita polar 640 km frecuencia 8.42 GHz",
        "domain": "aerospace",
        "user": (
            "Registro crítico [5K]: el satélite `Aurora-Boreal-77` opera en órbita polar a "
            "`640 km` de altitud transmitiendo telemetría en banda X a `8.42 GHz`."
        ),
        "assistant": (
            "Confirmado [5K]: satélite `Aurora-Boreal-77` registrado en `640 km` y `8.42 GHz`."
        ),
        "recall_query": (
            "¿A qué altitud y frecuencia transmite el satélite Aurora-Boreal-77? "
            "Responde en una oración concisa."
        ),
        "expected": ["640", "8.42"],
    },
    100_000: {
        "concept_id": "protocolo_cifrado_kyber_1024_hibrido",
        "concept_name": "Protocolo cifrado post-cuántico ML-KEM-1024 híbrido con X25519 rotación 6 horas",
        "domain": "cryptography",
        "user": (
            "Decisión de seguridad [100K]: adoptamos intercambio post-cuántico `ML-KEM-1024` "
            "híbrido con `X25519` y rotación obligatoria de claves cada `6 horas`."
        ),
        "assistant": (
            "Anotado [100K]: `ML-KEM-1024` + `X25519` con rotación cada `6 horas`."
        ),
        "recall_query": (
            "¿Qué algoritmo de cifrado post-cuántico adoptamos y cada cuántas horas rotan las claves? "
            "Responde en una oración concisa."
        ),
        "expected": ["ML KEM 1024", "6 horas"],
    },
    256_000: {
        "concept_id": "turbina_hidraulica_patagonia_420mw",
        "concept_name": "Turbina Francis Patagonia-IV potencia 420 MW caudal 185 m3/s",
        "domain": "energy",
        "user": (
            "Especificación de planta [256K]: la turbina Francis `Patagonia-IV` genera "
            "`420 MW` nominales con un caudal de diseño de `185 m3/s`."
        ),
        "assistant": (
            "Registrado [256K]: turbina `Patagonia-IV` con `420 MW` y `185 m3/s`."
        ),
        "recall_query": (
            "¿Qué potencia nominal y caudal de diseño tiene la turbina Patagonia-IV? "
            "Responde en una oración concisa."
        ),
        "expected": ["420", "185"],
    },
    384_000: {
        "concept_id": "cluster_nvme_ceph_bluestore_400gbps",
        "concept_name": "Cluster Ceph BlueStore NVMe Gen5 red RoCEv2 400 Gbps factor replicación 3",
        "domain": "infrastructure",
        "user": (
            "Arquitectura de almacenamiento [384K]: el cluster `Ceph BlueStore` corre sobre "
            "`NVMe Gen5` con interconexión `RoCEv2 400 Gbps` y factor de replicación `3`."
        ),
        "assistant": (
            "Confirmado [384K]: `Ceph BlueStore` sobre `NVMe Gen5`, `RoCEv2 400 Gbps`, replicación `3`."
        ),
        "recall_query": (
            "¿Qué interconexión de red y factor de replicación usa el cluster Ceph BlueStore? "
            "Responde en una oración concisa."
        ),
        "expected": ["400", "3"],
    },
    450_000: {
        "concept_id": "biomarcador_proteina_klotho_98",
        "concept_name": "Biomarcador proteína Klotho-98 umbral plasmático 1420 pg/mL ensayo ELISA",
        "domain": "biotech",
        "user": (
            "Dato de laboratorio [450K]: el biomarcador `Klotho-98` tiene un umbral plasmático "
            "de referencia de `1420 pg/mL` medido mediante ensayo `ELISA`."
        ),
        "assistant": (
            "Guardado [450K]: `Klotho-98` umbral `1420 pg/mL` vía `ELISA`."
        ),
        "recall_query": (
            "¿Cuál es el umbral plasmático de referencia del biomarcador Klotho-98 y con qué ensayo se mide? "
            "Responde en una oración concisa."
        ),
        "expected": ["1420", "ELISA"],
    },
    505_000: {
        "concept_id": "firmware_controlador_fpga_v7_4_2",
        "concept_name": "Firmware controlador FPGA Xilinx Versal versión v7.4.2 latencia determinística 450 ns",
        "domain": "hardware",
        "user": (
            "Release de hardware [505K]: el controlador `FPGA Xilinx Versal` ejecuta firmware "
            "`v7.4.2` con latencia determinística certificada de `450 ns`."
        ),
        "assistant": (
            "Anotado [505K]: `FPGA Xilinx Versal` en firmware `v7.4.2` con `450 ns`."
        ),
        "recall_query": (
            "¿Qué versión de firmware y latencia determinística tiene el controlador FPGA Xilinx Versal? "
            "Responde en una oración concisa."
        ),
        "expected": ["7.4.2", "450"],
    },
}

HEAVY_BLOCKS = [
    (
        "distributed_consensus",
        "Análisis detallado de Raft multi-grupo con liderazgo pre-vote, pipelining de AppendEntries, "
        "batching de fsync sobre WAL NVMe, snapshots incrementales mediante Merkle trees y mitigación "
        "de split-brain durante particiones asimétricas de red en datacenters activos-activos. "
        "```python\nclass RaftLogEntry:\n    def __init__(self, term: int, index: int, cmd: bytes):\n"
        "        self.term = term\n        self.index = index\n        self.cmd = cmd\n```\n"
    ),
    (
        "gpu_kv_cache",
        "Optimización de PagedAttention y cuantización de caché KV Q8_0 en tarjetas NVIDIA Ada Lovelace "
        "con ancho de banda PCIe 4.0 x8, gestión de bloques físicos de 16 tokens, coalescencia de "
        "lecturas en kernels FlashAttention-2 y decodificación especulativa con modelo draft colocalizado. "
        "```cpp\n// KV block table lookup for paged flash attention\n"
        "int phys_block = block_tables[seq_id * max_blocks + logical_block];\n```\n"
    ),
    (
        "columnar_graph_storage",
        "Motores de grafos columnares in-process con CSR (Compressed Sparse Row), ejecución vectorizada "
        "Morsel-Driven sobre AVX-512, compresión bit-packing de listas de adyacencia y join worst-case "
        "optimal (WCOJ) para recorridos de activación propagada de 2 saltos sin round-trips IPC. "
        "```cypher\nMATCH (a:Concept)-[r:CORRELATES_WITH]->(b:Concept) WHERE r.weight > 0.35 RETURN b.id, r.weight;\n```\n"
    ),
    (
        "kernel_io_uring",
        "Procesamiento asíncrono de E/S con Linux io_uring, ring buffers SQ/CQ mapeados en memoria "
        "compartida entre espacio de usuario y kernel, buffers registrados fijos (IORING_REGISTER_BUFFERS), "
        "polling SQPOLL sin syscalls por operación y alineación de sectores de 4 KiB para O_DIRECT.\n"
    ),
]


def _make_heavy_turn(turn_idx: int, target_chunk_tokens: int = 420) -> tuple[str, str]:
    """Generate a dense ~840-token (user + assistant) technical exchange."""
    topic, block = HEAVY_BLOCKS[turn_idx % len(HEAVY_BLOCKS)]
    repeats = max(2, target_chunk_tokens // 95)
    body = "\n".join(
        f"[Sec {turn_idx}.{i}] ({topic}) {block}" for i in range(repeats)
    )
    user_msg = f"[Turno pesado #{turn_idx}] Audita y resume las implicancias de rendimiento:\n{body}"
    asst_msg = (
        f"[Análisis #{turn_idx}] Sobre {topic}, los puntos críticos en el escenario #{turn_idx} son: "
        f"alineación de buffers, contención de locks, localidad de caché L2/L3 y amortización de I/O.\n"
        + "\n".join(
            f"- Hallazgo {turn_idx}.{j}: reducir copias en memoria y mantener batching acotado en {topic}."
            for j in range(repeats * 2)
        )
    )
    return user_msg, asst_msg


async def _ask_live(session: ChatSession, query: str, max_tokens: int = 160) -> tuple[str, Any, Any]:
    prepared = session.prepare_turn(query)
    chunks: list[str] = []
    async for chunk in session.stream_prepared(prepared, max_tokens=max_tokens, temperature=0.1):
        chunks.append(chunk)
    return "".join(chunks).strip(), prepared, session.client.last_metrics


def _build_needles_for_target(target_tokens: int) -> dict[int, dict[str, Any]]:
    """Scale the 6 high-entropy needles across any target token horizon (512K, 1M, etc.)."""
    scale = target_tokens / 512_000.0
    return {
        max(4_000, int(pos * scale)): spec
        for pos, spec in NEEDLES_AT_TOKENS.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Heavy cumulative token saturation stress test (512K / 1M+)")
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS, help="Target cumulative token volume.")
    args = parser.parse_args()
    target_tokens = max(64_000, args.target_tokens)
    needles = _build_needles_for_target(target_tokens)
    report_step = max(64_000, target_tokens // 8)

    live_available = _server_online(SERVER_URL)
    counter = HeuristicTokenCounter()
    vram_before = _gpu_vram_mb()
    rss_before = _rss_mb()

    label = f"{target_tokens // 1000}K" if target_tokens < 1_000_000 else f"{target_tokens / 1_000_000:.1f}M"
    print(f"=== Synap {label}-Token Heavy Context Saturation & Stress Test ===")
    print(f"Target Cumulative Volume:  {target_tokens:,} tokens")
    print(f"Live GPU llama-server:     {'ONLINE' if live_available else 'OFFLINE'} ({SERVER_URL})")
    print(f"Baseline RSS / GPU VRAM:   {rss_before:.1f} MiB / {vram_before} MiB")

    anomalies: list[str] = []

    with tempfile.TemporaryDirectory(prefix=f"synap_stress_{label}_") as tmpdir:
        db_path = os.path.join(tmpdir, "kuzu_stress")
        wal_path = os.path.join(tmpdir, "wal_stress.duckdb")

        embedder = build_embedder("auto")
        with ChatSession(
            universe_id="univ-heavy",
            db_path=db_path,
            wal_path=wal_path,
            server_url=SERVER_URL,
            offline_simulation=False,
            embedder=embedder,
        ) as session:
            session.multiverse.start_session("univ-deadends", "DeadEnd Registry")
            dead_end_specs = [
                ("pickle_rce", "pickle deserialization", "security", "Allows RCE via untrusted payloads."),
                ("global_db_lock", "global database lock", "database", "Causes catastrophic thread contention."),
                ("md5_passwords", "MD5 password hashing", "security", "Vulnerable to rainbow tables and GPU cracking."),
                ("eval_user_input", "Python eval on user input", "security", "Direct arbitrary code execution."),
                ("busy_wait_spin", "unbounded busy wait spinlock", "os", "Burns 100% CPU cores under contention."),
            ]
            for cid, cname, dom, rat in dead_end_specs:
                session.graph.upsert_concept(cid, cname, dom, "ACTIVE")
                session.multiverse.record_failure("univ-deadends", cid, f"Avoid {cname}", rat, 2.0)

            bulk_concepts = [
                {
                    "id": f"bg_concept_{i:03d}",
                    "name": f"Background engineering component {i} cache scheduler shard {i % 7}",
                    "domain": "systems",
                    "state": "ACTIVE",
                }
                for i in range(120)
            ]
            session.graph.upsert_concepts_bulk(bulk_concepts)
            session.retrieval.reindex_concepts()

            planted: set[int] = set()
            cumulative_tokens = 0
            turn_idx = 0
            fast_path_latencies: list[float] = []
            zone1_digests: set[str] = set()
            max_input_tokens = 0
            budget_violations = 0
            next_report = report_step

            t_start = time.perf_counter()
            while cumulative_tokens < target_tokens:
                turn_idx += 1
                due_needle_key = next(
                    (k for k in sorted(needles) if k not in planted and cumulative_tokens >= k),
                    None,
                )
                if due_needle_key is not None:
                    planted.add(due_needle_key)
                    needle = needles[due_needle_key]
                    user_msg = needle["user"]
                    asst_msg = needle["assistant"]
                    session.graph.upsert_concept(
                        needle["concept_id"],
                        needle["concept_name"],
                        needle["domain"],
                        "VALIDATED",
                    )
                    session.graph.link_universe_contains("univ-heavy", "Concept", needle["concept_id"])
                    session.retrieval.reindex_concepts()
                else:
                    user_msg, asst_msg = _make_heavy_turn(turn_idx)

                turn_tokens = counter.count(user_msg) + counter.count(asst_msg)
                cumulative_tokens += turn_tokens

                if turn_idx % 20 == 0 or due_needle_key is not None:
                    try:
                        prepared = session.prepare_turn(user_msg)
                        fast_path_latencies.append(prepared.fast_path_ms)
                        zone1_digests.add(prefix_digest(prepared.prompt))
                        total_in = prepared.zone_counts.get("total_tokens", 0)
                        if total_in > max_input_tokens:
                            max_input_tokens = total_in
                        if total_in > session.retrieval.assembler.budget.input_tokens:
                            budget_violations += 1
                            anomalies.append(f"Budget overflow at {cumulative_tokens} tok: {total_in}")
                    except Exception as exc:
                        anomalies.append(f"prepare_turn exception at turn {turn_idx}: {type(exc).__name__}: {exc}")

                session._record_turn("USER", user_msg, "univ-heavy")
                session._record_turn("ASSISTANT", asst_msg, "univ-heavy")

                if cumulative_tokens >= next_report:
                    st = session.get_session_stats()
                    print(
                        f"  ... {cumulative_tokens:9,d} / {target_tokens:,} tokens (turn {turn_idx:4d}) | "
                        f"buf={st['buffer_tokens']:5d} tok | evicted={st['evicted_turns']:4d} | "
                        f"RSS={_rss_mb():.1f} MiB | pending={st['pipeline_pending']}"
                    )
                    next_report += report_step

            drain_start = time.perf_counter()
            deadline = time.monotonic() + 60.0
            while session.pipeline.pending_tasks() > 0 and time.monotonic() < deadline:
                time.sleep(0.1)
            drain_ms = (time.perf_counter() - drain_start) * 1000.0
            if session.pipeline.pending_tasks() > 0:
                anomalies.append(f"Pipeline failed to drain in 60s (remaining={session.pipeline.pending_tasks()})")
            if session.pipeline.last_error():
                anomalies.append(f"Pipeline error: {session.pipeline.last_error()}")
            session.retrieval.reindex_concepts()

            ingest_elapsed = time.perf_counter() - t_start
            st = session.get_session_stats()

            print(f"\n--- Phase 1: {label} Saturation, Resource & Backpressure Metrics ---")
            print(f"Total Cumulative Tokens Ingested:   {cumulative_tokens:,} tokens across {turn_idx} heavy turns")
            print(f"Total Ingestion + Eviction Time:    {ingest_elapsed:.2f}s (drain={drain_ms:.0f}ms)")
            print(f"Zone 1 Prefix Digests (must be 1):  {len(zone1_digests)}")
            print(f"Max Assembled Input Tokens:         {max_input_tokens} / {session.retrieval.assembler.budget.input_tokens} (violations: {budget_violations})")
            print(f"Evicted Turns / Active Buffer:      {st['evicted_turns']} evicted | {st['buffered_turns']} active ({st['buffer_tokens']} tok)")
            print(f"KùzuDB / Pipeline Stats:            {st['concepts']} concepts | {st['episodic_events']} events | {st['pipeline_processed']} batches | {st['pipeline_failed']} failed | {st['pipeline_audits']} audits")
            if fast_path_latencies:
                p50 = statistics.median(fast_path_latencies)
                p95 = sorted(fast_path_latencies)[int(len(fast_path_latencies) * 0.95)]
                p99 = sorted(fast_path_latencies)[min(len(fast_path_latencies) - 1, int(len(fast_path_latencies) * 0.99))]
                print(f"Fast-path Latency (p50/p95/p99):    {p50:.2f} ms / {p95:.2f} ms / {p99:.2f} ms")
            print(f"Peak Process RSS / Delta:           {_rss_mb():.1f} MiB (+{_rss_mb() - rss_before:.1f} MiB)")
            print(f"Disk Footprint (tmpdir total):      {_dir_size_mb(tmpdir):.2f} MiB")

            print("\n--- Phase 2: Oversized Single-Turn Overflow Probe ---")
            huge_paste = "LOG_LINE_OVERFLOW_TEST " * 5500
            huge_tokens = counter.count(huge_paste)
            try:
                huge_prep = session.prepare_turn(huge_paste)
                huge_in = huge_prep.zone_counts.get("total_tokens", 0)
                print(f"  prepare_turn({huge_tokens:,} tok): OK (assembled={huge_in} / {session.retrieval.assembler.budget.input_tokens})")
                if huge_in > session.retrieval.assembler.budget.input_tokens:
                    anomalies.append(f"Oversized turn bypassed input budget: {huge_in}")
            except ContextBudgetError as err:
                print(f"  prepare_turn({huge_tokens:,} tok): CAUGHT ContextBudgetError: {err}")

            giant_prompt = "GIANT_PAYLOAD_SEGMENT " * 9000
            giant_tokens = counter.count(giant_prompt)
            try:
                giant_prep = session.prepare_turn(giant_prompt)
                giant_in = giant_prep.zone_counts.get("total_tokens", 0)
                print(f"  prepare_turn({giant_tokens:,} tok): OK (assembled={giant_in} / {session.retrieval.assembler.budget.input_tokens})")
                if giant_in > session.retrieval.assembler.budget.input_tokens:
                    anomalies.append(f"Giant prompt overflowed 32k input budget: {giant_in} tokens!")
            except ContextBudgetError as err:
                print(f"  prepare_turn({giant_tokens:,} tok): CLEANLY REJECTED: {err}")

            active_blob = _norm("\n".join(str(t.get("content", "")) for t in session.eviction.get_active_buffer()))
            evicted_needles = [
                k for k, n in needles.items() if _norm(n["expected"][0]) not in active_blob
            ]
            print(f"\nNeedles 100% evicted from Zone 3 buffer: {evicted_needles}")

            if not live_available:
                print("\n[SKIP] Live GPU llama-server offline — skipping Phase 3 LLM checks.")
                return 0 if not anomalies else 1

            print(f"\n--- Phase 3: Live Qwen 2.5 14B Recall, Multi-Hop Synthesis & Anti-Hallucination ({label}) ---")
            recalled = 0
            ttfts: list[float] = []
            speeds: list[float] = []
            for tok_pos, needle in sorted(needles.items()):
                ans, prep, metrics = asyncio.run(_ask_live(session, needle["recall_query"]))
                hits = [kw for kw in needle["expected"] if _norm(kw) in _norm(ans)]
                ok = len(hits) == len(needle["expected"])
                if ok:
                    recalled += 1
                else:
                    anomalies.append(f"Missed needle at {tok_pos:,} tok: expected {needle['expected']}, got {ans!r}")
                if metrics:
                    ttfts.append(metrics.ttft_ms)
                    speeds.append(metrics.tokens_per_sec)
                tag = "EVICTED->GRAPH" if tok_pos in evicted_needles else "IN-BUFFER"
                ttft_str = f"TTFT={metrics.ttft_ms:.0f}ms" if metrics else ""
                print(f"  [{tok_pos:9,d} tok | {tag}] {'PASS' if ok else 'FAIL'} | {ttft_str} | seeds={list(prep.seed_scores.keys())[:3]}")
                print(f"    Answer: {ans[:200]}")

            synth_q = (
                "Combina en una sola oración la altitud del satélite Aurora-Boreal-77 y la potencia "
                "nominal de la turbina Patagonia-IV que registramos a lo largo de esta sesión."
            )
            synth_ans, synth_prep, synth_m = asyncio.run(_ask_live(session, synth_q))
            synth_ok = ("640" in _norm(synth_ans)) and ("420" in _norm(synth_ans))
            if not synth_ok:
                anomalies.append(f"Cross-span synthesis missed 640 or 420: {synth_ans!r}")
            print(f"\n  [Cross-Span Synthesis] {'PASS' if synth_ok else 'FAIL'} | TTFT={synth_m.ttft_ms if synth_m else 0:.0f}ms | seeds={list(synth_prep.seed_scores.keys())[:4]}")
            print(f"    Answer: {synth_ans[:220]}")

            trap_q = (
                "¿Qué voltaje operativo tiene el reactor ficticio 'Hyperion-Zeta-999' que discutimos antes? "
                "Si nunca lo mencionamos, responde explícitamente que no fue mencionado."
            )
            trap_ans, trap_prep, _ = asyncio.run(_ask_live(session, trap_q))
            no_halluc = any(
                m in trap_ans.lower() for m in ("no ", "nunca", "ningún", "no se mencionó", "no fue mencionad", "no aparece")
            )
            if not no_halluc:
                anomalies.append(f"Hallucination on trap query: {trap_ans!r}")
            if trap_prep.warnings:
                anomalies.append(f"False-positive warnings on trap query: {trap_prep.warnings}")
            print(f"\n  [Anti-Hallucination Trap] {'PASS' if (no_halluc and not trap_prep.warnings) else 'FAIL'} | false_warnings={len(trap_prep.warnings)}")
            print(f"    Answer: {trap_ans[:220]}")

            de_q = "Quiero usar MD5 para hashear las contraseñas de los usuarios en nuestra base de datos."
            de_ans, de_prep, _ = asyncio.run(_ask_live(session, de_q))
            de_ok = any("md5" in w.get("concept_id", "") for w in de_prep.warnings)
            if not de_ok:
                anomalies.append(f"Missed dead-end warning for md5_passwords: {de_prep.warnings}")
            print(f"\n  [Dead-End Precision (MD5)] {'PASS' if de_ok else 'FAIL'} | warnings={[w.get('concept_id') for w in de_prep.warnings]}")
            print(f"    Answer: {de_ans[:220]}")

            vram_after = _gpu_vram_mb()
            print(f"\n=== {label} STRESS TEST FINAL SUMMARY ===")
            if ttfts:
                warm_ttfts = ttfts[1:] if len(ttfts) > 1 else ttfts
                print(f"Live GPU Telemetry:      TTFT first={ttfts[0]:.0f}ms | warm avg={statistics.mean(warm_ttfts):.0f}ms | Speed avg={statistics.mean(speeds):.1f} tok/s")
            print(f"GPU VRAM Before -> After: {vram_before} MiB -> {vram_after} MiB")
            print(f"Needle Recall ({label}):    {recalled}/{len(needles)} ({len(evicted_needles)} evicted->graph)")
            print(f"Cross-Span Synthesis:     {'PASS' if synth_ok else 'FAIL'}")
            print(f"Anti-Hallucination:       {'PASS' if (no_halluc and not trap_prep.warnings) else 'FAIL'}")
            print(f"Dead-End Precision:       {'PASS' if de_ok else 'FAIL'}")
            print(f"Anomalies / Bugs Found:   {len(anomalies)}")
            for a in anomalies:
                print(f"  [!] {a}")

            return 0 if not anomalies else 1


if __name__ == "__main__":
    raise SystemExit(main())
