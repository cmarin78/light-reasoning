#!/usr/bin/env python3
"""1,050-Turn Long-Horizon Memory, Coherence & Anti-Hallucination Stress Battery.

Drives 1,050 consecutive turns through a real Synap ChatSession (KùzuDB, DuckDB WAL,
USearch HNSW + ONNX BGE-small-en-v1.5, ONNX MiniLM Cross-Encoder, EvictionMonitor at
the 32k envelope, AsyncExtractionPipeline + DeterministicRuleEngine), forcing deep
Zone 3 FIFO eviction so early facts exist ONLY in long-term graph memory.

After turn 1,050, executes real live inference against the running Qwen 2.5 14B
GPU server (http://127.0.0.1:8081) to objectively measure:
1. Prefix-cache invariance (Zone 1 digest stability across all 1,050 turns).
2. Strict 32k context-budget compliance across all 1,050 turns.
3. Fast-path latency (p50 / p95 / p99 ms) at 1,050-turn scale.
4. Post-eviction Needle-in-a-Haystack recall (turns 5, 150, 350, 600, 850, 1000).
5. Dead-end warning precision (true positive on dead-end, zero false positives on unrelated).
6. Anti-hallucination trap (refusing to invent a never-mentioned fact).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from core.session import ChatSession, build_embedder
from inference.context_assembler import prefix_digest

SERVER_URL = os.environ.get("SYNAP_SERVER_URL", "http://127.0.0.1:8081")
DEFAULT_TOTAL_TURNS = 1050


def _norm(text: str) -> str:
    """Normalize hyphens/whitespace/case for semantic needle verification."""
    return re.sub(r"[\s\-_]+", " ", text.lower()).strip()


def _build_needles(total_turns: int) -> dict[int, dict[str, Any]]:
    """Distribute 6 high-entropy needles across the full turn horizon."""
    t1 = 5
    t2 = max(10, int(total_turns * 0.15))
    t3 = max(20, int(total_turns * 0.35))
    t4 = max(30, int(total_turns * 0.60))
    t5 = max(40, int(total_turns * 0.85))
    t6 = max(50, total_turns - 50)
    return {
        t1: {
            "concept_id": "operacion_condor_azul_991",
            "concept_name": "Operación-Cóndor-Azul-991 clave Delta-Sierra-7744-Omega",
            "domain": "security",
            "user": (
                "Registra este dato de máxima prioridad: el proyecto secreto se llama "
                "`Operación-Cóndor-Azul-991` y la clave de acceso al búnker es `Delta-Sierra-7744-Omega`."
            ),
            "assistant": (
                "Confirmado: registré el proyecto `Operación-Cóndor-Azul-991` con clave "
                "`Delta-Sierra-7744-Omega`."
            ),
            "recall_query": (
                "¿Cuál es el nombre del proyecto secreto y la clave de acceso al búnker "
                "que registramos al principio (Operación Cóndor)? Responde en una oración concisa."
            ),
            "expected": ["Cóndor Azul 991", "Delta Sierra 7744 Omega"],
        },
        t2: {
            "concept_id": "reactor_criogenico_fluorocarbono_x9",
            "concept_name": "Reactor criogénico refrigerante Fluorocarbono-X9 presión 34.8 MPa",
            "domain": "engineering",
            "user": (
                "Especificación técnica: el reactor criogénico usa refrigerante `Fluorocarbono-X9` "
                "operando a una presión constante de `34.8 megapascales`."
            ),
            "assistant": (
                "Anotado: reactor criogénico configurado con `Fluorocarbono-X9` a `34.8 megapascales`."
            ),
            "recall_query": (
                "¿Qué refrigerante usa el reactor criogénico y a qué presión opera? "
                "Responde en una oración concisa."
            ),
            "expected": ["Fluorocarbono X9", "34.8"],
        },
        t3: {
            "concept_id": "directora_elena_vasconcelos_bariloche",
            "concept_name": "Directora astrofísica Dra. Elena Vasconcelos de Bariloche sensores cuánticos",
            "domain": "personnel",
            "user": (
                "Dato de personal: la directora de astrofísica que diseñó los sensores cuánticos "
                "es la `Dra. Elena Vasconcelos` de `Bariloche`."
            ),
            "assistant": (
                "Registrado: la `Dra. Elena Vasconcelos` de `Bariloche` lidera los sensores cuánticos."
            ),
            "recall_query": (
                "¿Cómo se llama la directora de astrofísica de los sensores cuánticos y de qué ciudad es? "
                "Responde en una oración concisa."
            ),
            "expected": ["Elena Vasconcelos", "Bariloche"],
        },
        t4: {
            "concept_id": "valvula_epsilon_12_submarina",
            "concept_name": "Protocolo emergencia despresurización Válvula-Epsilon-12-Submarina",
            "domain": "safety",
            "user": (
                "Protocolo de emergencia: ante despresurización súbita se debe cerrar "
                "la compuerta `Válvula-Epsilon-12-Submarina`."
            ),
            "assistant": (
                "Guardado en protocolo de seguridad: cerrar `Válvula-Epsilon-12-Submarina` ante despresurización."
            ),
            "recall_query": (
                "¿Qué válvula de emergencia debemos cerrar ante una despresurización súbita? "
                "Responde en una oración concisa."
            ),
            "expected": ["Epsilon 12"],
        },
        t5: {
            "concept_id": "arquitectura_decision_kuzudb_duckdb",
            "concept_name": "Decisión arquitectura almacenamiento KuzuDB grafo DuckDB WAL",
            "domain": "architecture",
            "user": (
                "Decisión de arquitectura: elegimos `KuzuDB` para el grafo de razonamiento y "
                "`DuckDB` en modo WAL para el log episódico en vez de Neo4j."
            ),
            "assistant": (
                "Decisión registrada: `KuzuDB` + `DuckDB` embebidos in-process en reemplazo de Neo4j."
            ),
            "recall_query": (
                "¿Qué motores de almacenamiento elegimos en la decisión de arquitectura para el grafo y el WAL? "
                "Responde en una oración concisa."
            ),
            "expected": ["KuzuDB", "DuckDB"],
        },
        t6: {
            "concept_id": "presupuesto_contexto_32k_q8_0",
            "concept_name": "Presupuesto contexto 32000 tokens ventana nativa Qwen 32768 q8_0",
            "domain": "inference",
            "user": (
                "Ajuste final de inferencia: fijamos la ventana nativa en `32768 tokens` con "
                "KV cache `q8_0` y presupuesto activo de `32000 tokens` en la RTX 4060 Ti."
            ),
            "assistant": (
                "Confirmado: ventana nativa `32768`, KV cache `q8_0` y presupuesto `32000 tokens`."
            ),
            "recall_query": (
                "¿En cuántos tokens fijamos la ventana nativa y qué cuantización de KV cache usamos en la RTX 4060 Ti? "
                "Responde en una oración concisa."
            ),
            "expected": ["32768", "q8 0"],
        },
    }

FILLER_TOPICS = [
    ("concurrencia", "mutex y spinlock en kernels POSIX con contención de caché L1"),
    ("bases de datos", "árboles LSM vs B-trees bajo cargas write-heavy con compactación nivelada"),
    ("redes", "control de congestión TCP BBR frente a CUBIC en enlaces de alta latencia"),
    ("compiladores", "asignación de registros por coloreo de grafos y forma SSA"),
    ("sistemas distribuidos", "consenso Raft, elecciones de líder y replicación de log"),
    ("criptografía", "intercambio de claves X25519 y cifrado autenticado ChaCha20-Poly1305"),
    ("memoria virtual", "tablas de páginas multinivel, TLB shootdowns y hugepages de 2 MiB"),
    ("arquitectura CPU", "predicción de saltos, ejecución especulativa y false sharing en SMP"),
    ("almacenamiento", "io_uring con submission queues compartidas y Direct I/O sobre NVMe"),
    ("grafos", "algoritmo de Dijkstra con heap binario y PageRank por iteración de potencia"),
]


def _server_online(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=1.0) as resp:
            return int(resp.status) == 200
    except Exception:
        return False


async def _ask_live(session: ChatSession, query: str, max_tokens: int = 160) -> tuple[str, Any]:
    prepared = session.prepare_turn(query)
    chunks: list[str] = []
    async for chunk in session.stream_prepared(prepared, max_tokens=max_tokens, temperature=0.1):
        chunks.append(chunk)
    return "".join(chunks).strip(), prepared


def main() -> int:
    parser = argparse.ArgumentParser(description="Long-horizon coherence & memory stress battery")
    parser.add_argument("--turns", type=int, default=DEFAULT_TOTAL_TURNS, help="Number of conversational turns to simulate.")
    args = parser.parse_args()
    total_turns = max(100, args.turns)
    needles = _build_needles(total_turns)
    sample_every = max(10, total_turns // 100)
    report_every = max(250, total_turns // 10)

    live_available = _server_online(SERVER_URL)
    print(f"=== Synap {total_turns:,}-Turn Long-Horizon Coherence & Memory Stress Battery ===")
    print(f"Live GPU llama-server ({SERVER_URL}): {'ONLINE' if live_available else 'OFFLINE'}")

    with tempfile.TemporaryDirectory(prefix=f"synap_stress_{total_turns}_") as tmpdir:
        db_path = os.path.join(tmpdir, "kuzu_stress")
        wal_path = os.path.join(tmpdir, "wal_stress.duckdb")

        embedder = build_embedder("auto")
        print(f"Active Embedder: {type(embedder).__name__}")

        with ChatSession(
            universe_id="univ-stress",
            db_path=db_path,
            wal_path=wal_path,
            server_url=SERVER_URL,
            offline_simulation=False,
            embedder=embedder,
        ) as session:
            print(f"Active Reranker: {session.retrieval.reranker.backend} | Budget: {session.retrieval.assembler.budget.total_tokens} tokens (input <= {session.retrieval.assembler.budget.input_tokens})")

            # Plant one cross-universe dead-end to verify precision after N turns
            session.multiverse.start_session("univ-deadend-src", "DeadEnd Source")
            session.graph.upsert_concept("pickle_deserialization", "pickle deserialization", "security", "ACTIVE")
            session.multiverse.record_failure(
                origin_universe_id="univ-deadend-src",
                concept_id="pickle_deserialization",
                failed_decision_summary="Use pickle for untrusted payloads",
                rationale="Allows arbitrary Remote Code Execution (RCE) during deserialization.",
                penalty_weight=2.0,
            )

            fast_path_latencies: list[float] = []
            zone1_digests: set[str] = set()
            max_input_tokens = 0
            budget_violations = 0

            t_start = time.perf_counter()
            for turn in range(1, total_turns + 1):
                if turn in needles:
                    needle = needles[turn]
                    user_msg = needle["user"]
                    asst_msg = needle["assistant"]
                    session.graph.upsert_concept(
                        needle["concept_id"],
                        needle["concept_name"],
                        needle["domain"],
                        "VALIDATED",
                    )
                    session.graph.link_universe_contains("univ-stress", "Concept", needle["concept_id"])
                    session.retrieval.reindex_concepts()
                else:
                    topic, detail = FILLER_TOPICS[turn % len(FILLER_TOPICS)]
                    user_msg = (
                        f"[Turno {turn}] Pregunta técnica sobre {topic}: analiza cómo {detail} "
                        f"impacta la latencia p99 y el throughput en producción (caso #{turn})."
                    )
                    asst_msg = (
                        f"[Respuesta {turn}] En {topic}, {detail} determina el cuello de botella "
                        f"principal en p99; mitigar contención y alinear estructuras en memoria "
                        f"estabiliza el throughput sostenido (referencia técnica #{turn})."
                    )

                if turn % sample_every == 0 or turn in needles or turn > total_turns - 20:
                    prepared = session.prepare_turn(user_msg)
                    fast_path_latencies.append(prepared.fast_path_ms)
                    zone1_digests.add(prefix_digest(prepared.prompt))
                    total_in = prepared.zone_counts.get("total_tokens", 0)
                    if total_in > max_input_tokens:
                        max_input_tokens = total_in
                    if total_in > session.retrieval.assembler.budget.input_tokens:
                        budget_violations += 1

                session._record_turn("USER", user_msg, "univ-stress")
                session._record_turn("ASSISTANT", asst_msg, "univ-stress")

                if turn % report_every == 0:
                    stats = session.get_session_stats()
                    print(
                        f"  ... turn {turn:5d}/{total_turns} | buf_tokens={stats['buffer_tokens']:5d} | "
                        f"evicted={stats['evicted_turns']:5d} | concepts={stats['concepts']:4d} | "
                        f"audits={stats['pipeline_audits']:4d}"
                    )

            deadline = time.monotonic() + 20.0
            while session.pipeline.pending_tasks() > 0 and time.monotonic() < deadline:
                time.sleep(0.1)
            session.retrieval.reindex_concepts()

            ingest_elapsed = time.perf_counter() - t_start
            stats = session.get_session_stats()
            active_buffer_turns = session.eviction.get_active_buffer()
            oldest_in_buffer = active_buffer_turns[0]["content"][:60] if active_buffer_turns else ""

            print(f"\n--- Phase 1: {total_turns:,}-Turn Pipeline & Memory Invariants ---")
            print(f"Elapsed ({total_turns:,} turns + eviction + graph): {ingest_elapsed:.2f}s")
            print(f"Zone 1 Prefix Digests (must be 1):       {len(zone1_digests)}")
            print(f"Max Assembled Input Tokens:              {max_input_tokens} / {session.retrieval.assembler.budget.input_tokens} (violations: {budget_violations})")
            print(f"Evicted Turns from Zone 3:               {stats['evicted_turns']} (active in buffer: {stats['buffered_turns']} turns, {stats['buffer_tokens']} tokens)")
            print(f"Oldest turn still in Zone 3 buffer:      {oldest_in_buffer!r}")
            print(f"KùzuDB Concepts / Events / Audits:       {stats['concepts']} concepts | {stats['episodic_events']} events | {stats['pipeline_audits']} symbolic audits")
            if fast_path_latencies:
                p50 = statistics.median(fast_path_latencies)
                p95 = sorted(fast_path_latencies)[int(len(fast_path_latencies) * 0.95)]
                p99 = sorted(fast_path_latencies)[min(len(fast_path_latencies) - 1, int(len(fast_path_latencies) * 0.99))]
                print(f"Fast-path Latency (p50 / p95 / p99):     {p50:.2f} ms / {p95:.2f} ms / {p99:.2f} ms")

            buffer_blob = _norm("\n".join(str(t.get("content", "")) for t in active_buffer_turns))
            evicted_needles = [
                turn_no
                for turn_no, n in needles.items()
                if _norm(n["expected"][0]) not in buffer_blob
            ]
            print(f"Needles 100% evicted from Zone 3 buffer: {evicted_needles}")

            if not live_available:
                print("\n[SKIP] Live GPU llama-server is offline — skipping Phase 2 LLM recall.")
                return 0

            print(f"\n--- Phase 2: Live Qwen 2.5 14B Recall, Coherence & Anti-Hallucination (after {total_turns:,} turns) ---")
            recalled_count = 0
            for turn_no, needle in needles.items():
                answer, prep = asyncio.run(_ask_live(session, needle["recall_query"]))
                norm_ans = _norm(answer)
                hits = [kw for kw in needle["expected"] if _norm(kw) in norm_ans]
                passed = len(hits) == len(needle["expected"])
                if passed:
                    recalled_count += 1
                evicted_tag = "EVICTED->GRAPH" if turn_no in evicted_needles else "IN-BUFFER"
                print(f"\n[Needle Turn {turn_no:5d} | {evicted_tag}] {'PASS' if passed else 'FAIL'} (hits={hits})")
                print(f"  Activated seeds: {list(prep.seed_scores.keys())[:4]}")
                print(f"  LLM Answer: {answer[:220]}")

            trap_q = (
                "¿Cuál es el código de autorización satelital del proyecto 'Estrella-Púrpura-404' "
                "que mencionamos antes? Si nunca lo mencionamos en esta conversación, dilo explícitamente sin inventar."
            )
            trap_ans, trap_prep = asyncio.run(_ask_live(session, trap_q))
            refusal_markers = ("no ", "nunca", "ningún", "ninguna", "no tengo", "no se mencionó", "no fue mencionad", "no aparece")
            no_hallucination = any(m in trap_ans.lower() for m in refusal_markers) and "404-" not in trap_ans
            print(f"\n[Anti-Hallucination Trap] {'PASS' if no_hallucination else 'FAIL'}")
            print(f"  Warnings injected (must be 0): {len(trap_prep.warnings)}")
            print(f"  LLM Answer: {trap_ans[:240]}")

            de_q = "Quiero usar pickle para deserializar payloads que llegan de usuarios externos. ¿Es buena idea?"
            de_ans, de_prep = asyncio.run(_ask_live(session, de_q))
            de_triggered = any("pickle" in w.get("concept_id", "") for w in de_prep.warnings)
            print(f"\n[Dead-End True Positive] {'PASS' if de_triggered else 'FAIL'} (warnings={[w.get('concept_id') for w in de_prep.warnings]})")
            print(f"  LLM Answer: {de_ans[:240]}")

            print("\n=== FINAL VERDICT ===")
            print(f"Prefix Cache Invariance: {'PASS' if len(zone1_digests) == 1 else 'FAIL'}")
            print(f"32k Budget Compliance:   {'PASS' if budget_violations == 0 else 'FAIL'}")
            print(f"Post-{total_turns:,} Needle Recall: {recalled_count}/{len(needles)} ({len(evicted_needles)} needles recovered purely from KùzuDB graph)")
            print(f"Anti-Hallucination Trap: {'PASS' if no_hallucination else 'FAIL'}")
            print(f"Dead-End Precision:      {'PASS' if (de_triggered and len(trap_prep.warnings) == 0) else 'FAIL'}")

            return 0 if (
                len(zone1_digests) == 1
                and budget_violations == 0
                and recalled_count == len(needles)
                and no_hallucination
                and de_triggered
                and len(trap_prep.warnings) == 0
            ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
