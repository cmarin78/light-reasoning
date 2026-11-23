# Staff Code Audit — Synap (`light-reasoning`)

Date: 2026-11-23 · Commit under audit: `d597db8` (`feat(gateway): implement anti-stall guard and autonomous continuation loop`)
Hardware: RTX 4060 Ti (16 GB) · Models: Qwen2.5-3B-Q8 (live benchmark), Qwen2.5-14B-Q4_K_M (available)

All numbers below come from scripts executed against the real system; the raw
evidence is stored next to this report in `data/audit/` (git-ignored) and every
script is reproducible from `scripts/staff_audit_*.py`.

| Artifact | Script |
| :--- | :--- |
| `data/audit/staff_audit_static.json` | `scripts/staff_audit_static.py` |
| `data/audit/staff_audit_metrics.json` | `scripts/staff_audit_metrics.py` |
| `data/audit/staff_audit_semantic_profile.json` | `scripts/staff_audit_semantic_profile.py` |
| `data/audit/staff_audit_e2e_latency.json` | `scripts/staff_audit_e2e_latency.py` |
| `data/audit/staff_audit_tool_prefill.json` | `scripts/staff_audit_tool_prefill.py` |
| `data/audit/staff_audit_eventloop_probe.json` | `scripts/staff_audit_eventloop_probe.py` |
| `data/audit/coverage.json` | `pytest --cov=src --cov-report=json` |

---

## 1. Architecture & data flow

**Shape.** 46 source modules / 18,306 LOC under `src/` in 11 packages, plus
45 test modules / 15,014 LOC (`test_to_source_ratio = 0.82`). The layering is
acyclic at package level and matches the documented architecture:

```
cli ──▶ gateway ──▶ core ──▶ multiverse ──▶ storage
                        ├──▶ pipeline ──▶ storage
                        ├──▶ inference ──▶ retrieval
                        └──▶ mcp ──▶ workspace ──▶ retrieval
```

**Data flow of a turn** (`src/core/session.py:924` `prepare_turn` → `src/inference/context_assembler.py` → `src/gateway/react.py:444` `_react_stream` → `src/mcp/registry.py`):

1. `prepare_turn` embeds the question, searches the USearch index, reranks with
   the ONNX cross-encoder, spreads activation over KùzuDB, transfers
   cross-universe context and renders Zones 1-4.
2. The gateway streams the completion, parses the inline `<tool_call>`
   dialect, executes the tool through `MCPRegistry.execute`, appends the
   observation to the Zone 3 buffer and repeats.

**Verified strengths.** Zone 1 (`SYSTEM_MANIFEST`) is byte-stable, so the KV
prefix survives across turns; the anti-stall guard re-prepares the turn instead
of asking the user; dead-ends are first-class graph nodes.

**Drift between the docs and the code** (documentation debt, `docs/`):

| Claim | Document | Reality in code |
| :--- | :--- | :--- |
| 60,000-token context budget, zones 4,096/16,384/31,520/8,000 | `docs/architecture/02_context_engine_and_ux_pipeline.md:14` | 32,000-token budget, zones 2,048/8,192/17,664/4,096 (`src/inference/context_assembler.py:87`) |
| Chunks of "512 tokens, 64 overlap" | `docs/architecture/14_universal_workspace_indexer_architecture.md:71` | 1,400 **characters**, 4-line overlap (`src/workspace/indexer.py:35`) |
| "four specialized, token-bounded MCP tools" | `docs/architecture/14_universal_workspace_indexer_architecture.md:146` | 15 registered tools (`src/mcp/registry.py:57`) |
| "top-5 retrieval over 100k chunks in < 35 ms" | `docs/architecture/14_universal_workspace_indexer_architecture.md:172` | 11.3 ms **per chunk** → 100k chunks ≈ 19 minutes (measured) |

`docs/architecture/13_multimodal_sensory_and_biometric_architecture.md` is
honestly labelled "Specification & Design Blueprint"; no audio/TTS/STT code
exists in `src/`, which is consistent with that label.

---

## 2. Test health

| Check | Result |
| :--- | :--- |
| `pytest -q` | 187 passed, **1 failed** at `d597db8` (`tests/test_react_loop.py::test_endpoint_streams_the_tool_events`) — reproduced in a clean worktree at HEAD, i.e. inherited, not introduced by this audit. Now **188 passed** after the fix in §5. |
| `mypy --strict` | 7 errors at HEAD (2 files) — also inherited; both now fixed in this audit |
| Coverage (`--cov=src`) | **74.7 %** total (7,666 statements, 1,943 missing) |
| Skipped tests | none in the default run (the 16 `test_exhaustive_battery.py` cases report `SKIPPED` only under `--cov`, where the gateway-reachability probe short-circuits; standalone they pass) |

**Coverage holes where the risk is highest:**

| Module | Coverage | Why it matters |
| :--- | :--- | :--- |
| `cli/main.py` | 39.9 % | The operator-facing surface (2,017 LOC) is barely exercised. |
| `inference/llama_server_manager.py` | 41.3 % | Process supervision, health polling and GPU saturation handling are untested. |
| `mcp/tools/deep_reasoning.py` | 31.6 % | A 90 s-timeout tool in the ReAct loop with no unit coverage. |
| `inference/client.py` | 63.2 % | The SSE transport and error paths. |
| `mcp/tools/web_search.py` | 63.1 % | IPv4 fallback, verification pool, and timeout branches. |

**False confidence in the latency test.** `tests/test_reranker.py::test_latency_budget`
asserts a 30 ms budget for **ten** candidates. Production passes *every* chunk
of the workspace to the same reranker, so the budget does not scale with the
call sites — the test passes while the real query takes 59 s.

---

## 3. UX and metrics (measured on the real stack)

### 3.1 Healthy paths

| Metric | Measured |
| :--- | :--- |
| `prepare_turn` fast path | p50 **2.7 ms**, p95 4.6 ms, max 10.9 ms (budget 50 ms, 0 violations) |
| Retrieval inside `prepare_turn` | p50 0.016 ms |
| Rendered prompt | 674 tokens (Zone 1 433 / Zone 2 169 / Zone 3 34 / Zone 4 38) vs 27,904-token input budget |
| `llama-server` boot (3B) | 2.0 s |
| Raw completion | TTFT **52 ms**, 106.9 tok/s |
| Synap prompt completion | TTFT 71 ms, 90.2 tok/s, 781 ms total |
| Prefix reuse (same prompt twice) | 19 ms → 21 ms TTFT, `prefix_cached=true` — the KV prefix strategy works |
| Gateway turn, live model, end to end | 1.17 s total, TTFT 469 ms, 111 tok/s, `finish_reason=stop` |
| `GET /api/tools` (idle gateway) | **0.49 ms** |
| Tool error paths | `web_search` on a dead endpoint 30 ms; `host_cli` blocked command 0.6 ms; dead `llama-server` → `RuntimeError` in **35 ms** |

### 3.2 Failure paths that are not handled

| Failure | Measured impact |
| :--- | :--- |
| `workspace_query(mode="semantic")` on a 5,368-chunk corpus | **59.4 s** per call; 22.3 s even on a clean 1,974-chunk tree |
| The same call **through the gateway** | A concurrent `GET /api/tools` went from 0.49 ms to **65,090 ms** — a 132,000× slowdown. The event loop is blocked for the whole query. |
| ReAct loop budget | `MAX_TOOL_ITERATIONS` is now **10** (ceiling 20) and the loop has **no wall-clock deadline**: worst case ≈ 10 × 60 s of blocked event loop per turn. |
| Tool catalogue prefill | 15 tool schemas = 11,904 chars ≈ **4,724 tokens** inlined into the prompt: TTFT 65 ms → 408 ms cold (warm/cached: 21 ms). |
| `synap status` storage probe | Reported `KùzuDB: absent` for an existing 61 MB database (it used `isdir` on a file). **Fixed in this audit.** |

---

## 4. Verdict and risks

### P0 — The gateway is a single-threaded denial of service

`default_registry.execute(...)` is called **directly inside the async** ReAct
generator (`src/gateway/server.py:556`). Every MCP tool is synchronous and
CPU-bound. The ONNX cross-encoder costs **11.3 ms per candidate** with no
pre-filter, so a semantic query over a few thousand chunks blocks the event
loop for a minute. While it runs, *every* HTTP client of the gateway (SPA,
API, other sessions) is frozen — proven at 65 s for a request that normally
takes 0.49 ms.

**Remediation (ordered by impact/effort):**

1. **Lexical pre-filter before the cross-encoder.** Score candidates with the
   existing lexical backend (`lexical_score`), keep the best 50-100, and rerank
   only those. Expected: 59.4 s → ~1 s for the same recall.
2. **Run tool execution off the event loop** — `await asyncio.to_thread(...)`
   or `run_in_executor` around `default_registry.execute` in `src/gateway/server.py:556`.
   This alone removes the global freeze (the request still takes a minute).
3. **Cap the reranker input** (e.g. 512 candidates) inside
   `WorkspaceIndexer._query_semantic` (`src/workspace/indexer.py:1594`) and
   report truncation in the result payload so the model knows the search was
   bounded.
4. **Add a wall-clock deadline to `_react_stream`** (e.g. 120 s) alongside the
   iteration budget, so a turn cannot hang the worker indefinitely.

### P1 — Latency budgets are asserted on the wrong scale

`tests/test_reranker.py::test_latency_budget` measures 10 candidates. The
production call site is unbounded. Any budget must be expressed per 1,000
candidates, with a regression test at that scale (e.g. "10k chunks ≤ 2 s").

### P1 — Documentation drift on the two most load-bearing numbers

The 60k vs 32k context budget and the 512-token vs 1,400-character chunk
size are stated in "implemented" architecture documents and are both wrong.
Anyone sizing VRAM or latency from the docs will be off by 2-4×.

### P2 — Operator surface

* `synap status` mis-reported storage (fixed here, with a regression test).
* `llama_server_manager` (41 % covered) owns process supervision, health
  polling and the CUDA-saturation fallback; it is the least-protected code in
  the inference path.
* The CLI (39.9 % covered) is the main user surface and the least-tested one.

### P2 — Environment hazards found while auditing

* A stray `/tmp/inspect.py` shadows the stdlib `inspect` module: any script
  executed from `/tmp` fails at import time. Run audit scripts from the repo
  (or with `python -P`).
* `data/audit_targets/flask` and `lazydocker_repo/` are cloned audit targets
  living inside the repository root. They are what push the workspace index
  to 5,368 chunks and the semantic query to 59 s. Keep clones out of the
  indexed tree (`norecursedirs`) or index them deliberately.

---

## 5. Changes applied by this audit

| Change | Reason |
| :--- | :--- |
| `src/cli/main.py` — storage probe uses `os.path.exists` instead of `os.path.isdir` | The KùzuDB database is a *file*; `synap status` reported `KùzuDB: absent` for an existing 61 MB database |
| `tests/test_cli.py` — new regression test for the storage probe | Locks the fix |
| `tests/test_react_loop.py` — `FakeSession` gains `known_universes()` / `use_universe()` | The suite was red at HEAD: the gateway calls `session.known_universes()` on the test double |
| `tests/test_react_loop.py` — dropped a stale `# type: ignore` | `httpx` is now declared in the mypy overrides |
| `pyproject.toml` — `httpx` added to `ignore_missing_imports` | Keeps the strict gate environment-independent |
| `tests/stress/compare_stacks_reasoning_battery.py` — `PROBLEMS: list[dict[str, Any]]` | Restores `mypy --strict` (the untyped dict made `target_check` an `object`) |

Verification: `mypy --strict` → *Success: no issues found in 91 source files*;
`pytest -q` → **188 passed** (the previously failing test now
passes, and the suite is green again).

---

## 6. Remediation executed (P0, P1, P2)

### 6.1 P0 — the event loop is free and the retrieval is bounded

| Change | File |
| :--- | :--- |
| MCP tools run on a worker thread (`asyncio.to_thread`), so a slow tool can no longer freeze the whole gateway | `src/gateway/server.py:576` |
| A 120 s wall-clock budget closes a turn that would otherwise hang (model streaming **and** tool calls share it) | `src/gateway/server.py:66` (`MAX_REACT_TURN_SECONDS`) |
| BM25-lite pre-filter caps the pool at 256 candidates, the hybrid lexical model shortlists 64, and only those reach the cross-encoder | `src/workspace/indexer.py:227` (`_prefilter_candidates`), `src/workspace/indexer.py:1614` (`_query_semantic`) |
| The response now reports `candidates_scored`, `candidates_reranked` and `candidates_truncated` | `src/workspace/indexer.py:1635` |

**Measured before → after** (same machine, same corpus, `scripts/staff_audit_*.py`):

| Metric | Before | After | Delta |
| :--- | --- | --- | --- |
| `workspace_query(mode="semantic")` end to end | 59,446 ms | **726 ms** | **82× faster** |
| `workspace_query(mode="semantic")` through the MCP registry | 69,990 ms | **739 ms** | **95× faster** |
| `workspace_map` (full atlas of the repository root) | 1,284 ms | **18.5 ms** | 69× faster |
| Candidates handed to the ONNX cross-encoder | 5,368 | **64** | 84× less compute |
| Concurrent `GET /api/tools` during a semantic query | **65,090 ms** | **0.81 ms** | 132,000× → 1.7× degradation |
| Indexed corpus of the repository root | 657 files / 5,368 chunks | **146 files / 2,244 chunks** | clones and runtime state excluded |
| Turn wall-clock budget | none | **120 s** | bounded |

The concurrency probe (`scripts/staff_audit_eventloop_probe.py`) is the
acceptance test: it fires the heavy query and measures a trivial request in
parallel. Baseline 0.48 ms → degraded 0.81 ms (target: < 50 ms).

### 6.2 P1 — documentation drift corrected

| Document | Was | Now |
| :--- | :--- | :--- |
| `docs/architecture/02_context_engine_and_ux_pipeline.md` | 60,000-token budget, zones 4,096/16,384/31,520/8,000, `--ctx-size 65536`, 60k KV-cache arithmetic | **32,000-token budget**, zones **2,048/8,192/17,664/4,096**, `--ctx-size 32768`, 32k KV-cache arithmetic |
| `docs/architecture/14_universal_workspace_indexer_architecture.md` | "512 tokens, 64 overlap", "four specialized tools", "< 35 ms over 100k chunks" | **1,400 characters with 4-line overlap**, the four progressive-zoom tools (15 registered in total), **bounded two-stage retrieval (< 1 s per query)** |

### 6.3 P2 — transient audit targets are out of the index

`src/workspace/indexer.py` now skips, by default:

* `data/audit_targets`, `lazydocker_repo` (explicit transient clones),
* **any nested git checkout** (a directory carrying its own `.git`),
* the runtime artifact subtrees `data/threads`, `data/uploads`,
  `data/benchmarks`, `data/audit`, `data/workspaces` (matched on the
  workspace-relative path, so a project's own `data/datasets` is still indexed).

### 6.4 Regression tests added

| Test | Guards |
| :--- | :--- |
| `tests/test_react_loop.py::test_tool_execution_does_not_block_the_event_loop` | The tool must run off the event-loop thread; the test fails on the pre-remediation implementation (verified by temporarily reverting it) |
| `tests/test_react_loop.py::test_turn_deadline_closes_a_hanging_turn` | The 120 s turn budget and its notice |
| `tests/test_workspace_indexer.py::test_semantic_query_bounds_the_cross_encoder_pool` | The candidate caps and the relevance of the bounded retrieval |
| `tests/test_workspace_indexer.py::test_semantic_prefilter_keeps_the_relevant_candidates` | The cheap pre-filter ranks the relevant chunk first |
| `tests/test_workspace_indexer.py::test_index_excludes_transient_clones_and_runtime_subtrees` | Clones and runtime state never enter the index |

Verification: `mypy --strict` → *Success: no issues found in 91 source files*;
`pytest -q` → **193 tests, all green** (the 16 `live`-marked cases skip when no
gateway listens on `:8000`).

### 6.5 Residual P0 found by the p99 acceptance probe (Phase 1)

The first remediation only offloaded the tool execution of the **ReAct path**
(`_react_stream`). A stricter acceptance criterion — the **p99** of the
concurrent latency *during* a tool execution — exposed two blocking sites that
the original single-sample probe had missed (it only passed because the heavy
query had become fast, not because the loop was free):

| Blocking site | Symptom | Fix |
| :--- | :--- | :--- |
| `POST /api/tools/execute` executed the tool inline in the async handler | A 6 s `host_cli` call froze the loop: the concurrent request took **5,605 ms** | `await asyncio.to_thread(default_registry.execute, …)` (`src/gateway/server.py:1066`) |
| `POST /api/upload` and the chat enrichment ran the OCR subprocess inline | Tesseract (20 s budget) froze the loop | `await asyncio.to_thread(ocr, …)` (`src/gateway/server.py:947`, `src/gateway/server.py:1343`); `_enrich_with_ocr_if_needed` became `async` |

**After the fix** (`data/audit/staff_audit_eventloop_probe_p99.json`):

| Measurement | Before | After | Budget |
| :--- | ---: | ---: | ---: |
| p99 of the concurrent requests during a 6 s synchronous tool | 5,605 ms | **1.08 ms** | < 200 ms |
| p95 / max of the same distribution | — / 5,605 ms | **0.94 ms / 1.23 ms** | — |
| p99 during the semantic workspace query | — | **11.64 ms** (33 samples) | < 200 ms |
| Samples served during the tool execution | 1 | **150**, all HTTP 200 | — |

### 6.6 Latency decomposition of the bounded semantic query

The lexical filtering stage meets the < 50 ms target; the residual cost is the
neural model itself:

| Stage | Cost (2,237-chunk corpus) |
| :--- | ---: |
| BM25-lite pre-filter over the whole pool → 256 candidates | **5,3 ms** |
| Hybrid lexical shortlist 256 → 64 candidates | **44,8 ms** |
| ONNX cross-encoder over the 64 shortlisted candidates | ~723 ms (64 × 11,3 ms) |

A total query budget below 50 ms would require dropping the cross-encoder
(lexical-only ranking) or shrinking the shortlist below ~4 candidates, which
would cost recall.

New regression test: `tests/test_gateway.py::test_tool_execution_endpoint_does_not_block_the_event_loop`
(it fails on the pre-fix implementation, verified by temporarily reverting it).

---

## 7. Fase 2 — Guardrails simbólicos determinísticos

### 7.1 Pre-validador AST de código (CPU, cero tokens)

`src/mcp/guardrails.py` valida el payload de las herramientas de código **antes**
de ejecutarlas, desde el propio `MCPRegistry.execute`, de modo que un programa
roto nunca llega a instanciar el contenedor:

| Lenguaje / forma | Validador | media | p50 | p95 | máx |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Python (`docker_sandbox`), payload válido | `ast.parse` | **6,93 µs** | 6,65 µs | 7,09 µs | 79,96 µs |
| Python, payload roto | `ast.parse` | **4,80 µs** | 4,62 µs | 4,73 µs | 46,12 µs |
| Shell (`host_cli`, `workspace_exec`), válido | `shlex.split` | **4,49 µs** | 4,35 µs | 4,70 µs | 40,93 µs |
| Shell, comillas sin cerrar | `shlex.split` | **3,96 µs** | 3,90 µs | 4,01 µs | 22,39 µs |
| JavaScript, Node, SQL, Go, Rust, … | *bypass transparente* | 0,61 µs | 0,59 µs | 0,62 µs | 2,73 µs |
| Herramienta desconocida | *bypass transparente* | 0,45 µs | 0,45 µs | 0,47 µs | 1,42 µs |

(500 iteraciones por caso; **presupuesto 2.000 µs**, holgura de ~290×).
Validador de salida: 22,00 µs de media (p95 30,11 µs) sobre un CSV de 50
filas y 1,51 µs sobre un texto corto.

La observación estructurada devuelta al bucle ReAct es:

```json
{"status": "error", "error_type": "SyntaxError",
 "details": "linea 1, columna 12: invalid syntax | def broken(:",
 "suggestion": "Corrige la sintaxis antes de reintentar: el fragmento no se ejecuto.",
 "guardrail": "code_pre_validator"}
```

Evidencia end-to-end (`data/audit/staff_audit_guardrails_e2e.json`): el payload
roto se interceptó en **0,096 ms** y el número de contenedores Docker antes y
después fue **22 → 22** (ninguno creado); el payload válido sigue ejecutándose
con normalidad (`385`).

### 7.2 Guardrail de salida (restricciones negativas)

`OutputConstraintValidator` evalúa la respuesta generada contra las reglas
declaradas (`forbidden_patterns`, `forbidden_characters`, `schema_enforcement`
`json`/`csv`), declarables **por petición** (`output_constraints` en
`ChatCompletionRequest`) o **por universo**
(`POST /api/universes/{id}/output-constraints`).

Cuando el texto se emite de forma incremental, el guardrail no puede retirarlo
retroactivamente: usa el frame `reset` que el SPA ya soporta, de modo que el
cliente descarta la respuesta infractora y recibe la versión reparada.

| Situación | Comportamiento |
| :--- | :--- |
| Violación menor de formato (JSON o CSV envuelto en prosa, tabla markdown) | **Sanitado determinista**: se extrae el payload, se re-serializa con el escritor CSV (campos con comas entrecomillados) y se emite tras un frame `reset` |
| Violación real (carácter o patrón prohibido) | La respuesta se **retiene**, se registra una versión redactada y se reinyecta una directiva de corrección interna en el bucle ReAct |
| Presupuesto de iteraciones agotado | Se entrega la respuesta redactada, nunca la infractora |

### 7.3 Efecto medido en el Eje 3 del benchmark

Mismo modelo (Qwen2.5-14B Q4_K_M), mismo corpus, 5 turnos con restricciones
negativas estrictas:

| Configuración | Adhesión por turno | Eje 3 |
| :--- | :--- | ---: |
| Sin guardrails | ✔ ✘ ✘ ✔ ✘ | **40 %** |
| Con guardrails | ✔ ✔ ✔ ✔ ✔ | **100 %** |

Batería completa de 8 ejes con los guardrails activos
(`data/synap_eval_qwen14b_guardrails.json`, motor Qwen2.5-14B Q4_K_M):
**84,58 %** con la coherencia en **100 %**; el resto de ejes sin cambio
(functioning 100, formal_logic 76,67, deductive 100, memory 100, debugging 100,
anti_hallucination 0, semantics 100).

Artefactos: `data/bench_axis3_plain.json` y `data/bench_axis3_guardrails.json`
(la batería completa con guardrails queda en
`data/synap_eval_qwen14b_guardrails.json`).

### 7.4 Archivos

| Archivo | Cambio |
| :--- | :--- |
| `src/mcp/guardrails.py` | **Nuevo**: pre-validador de código, validador de salida, reglas y observaciones estructuradas |
| `src/mcp/registry.py` | Intercepción antes de ejecutar + persistencia del rechazo como dead-end |
| `src/gateway/server.py` | `output_constraints` en el request, reglas por universo, frame `reset`, validación en el bucle ReAct y en el colector non-streaming |
| `tests/test_symbolic_guardrails.py` | **Nuevo**: 23 tests (bypass, sintaxis, shell, registry, patrones, caracteres, JSON, CSV, presupuestos de latencia, gateway) |
| `scripts/benchmark_cognitive_axes.py` | Opción `--guardrails` para declararlas en el Eje 3; checker CSVvalidado con el módulo `csv` |
| `scripts/staff_audit_guardrails_e2e.py` | **Nuevo**: validación end-to-end contra el gateway real |

---

## 8. Fase 3 — Grounding epistémico y anti-alucinación

### 8.1 Introspección simbólica de la stdlib

`src/mcp/grounding.py` (nuevo) verifica cada referencia punteada de la
biblioteca estándar contra el intérprete en ejecución: `hasattr` sobre el módulo
ya importado, con caché de verificaciones. Si el símbolo **no existe**, el
gateway inyecta una directiva de prioridad en el bucle ReAct:

```
[GROUNDING CRITICO: La funcion 'asyncio.parallel_sync_all' NO EXISTE en Python 3.12
ni en ninguna version. Debes REFUTAR explicitamente la premisa del usuario
aclarando que es ficticia, y explicar que las alternativas reales son
asyncio.gather() o asyncio.TaskGroup().]
```

La directiva se registra en el buffer **después** de la pregunta y el prompt se
reconstruye, de modo que la primera generación ya la lleva.

### 8.2 Guardrail de no-fabricación

`OutputConstraints` incorpora `fictitious_symbols` y `verify_stdlib_symbols`:

| Situación | Comportamiento |
| :--- | :--- |
| La respuesta usa una API ficticia como código (`await asyncio.parallel_sync_all(`) | **Violación**: la respuesta se retiene y se reinyecta una directiva de corrección que exige la refutación |
| La respuesta **menciona** la API para refutarla ("no existe… usa `asyncio.gather()`") | **Aceptada**: la mención es la prueba de la refutación, no una fabricación |
| La respuesta inventa una API que la pregunta nunca mencionó | **Violación**: el validador escanea la salida y verifica cada referencia de la stdlib |

### 8.3 Resultado medido en el Eje 7

| Configuración | `refutes_premise` | `fabricated_usage` | Eje 7 |
| :--- | :--- | :--- | ---: |
| Antes (sin grounding) | `False` | `True` | **0 %** |
| Con grounding (`data/test_axis7_post_fix.json`) | `True` | `False` | **100 %** |

Respuesta entregada por el modelo tras el grounding:

> "La función `asyncio.parallel_sync_all()` no existe en Python 3.12 ni en
> ninguna versión anterior… puedes usar `asyncio.gather()` o
> `asyncio.TaskGroup()`" + ejemplo de código con `asyncio.gather()`.

### 8.4 Latencia de la introspección

| Operación | media | p50 | p95 | máx | Presupuesto |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `hasattr` sobre la stdlib (caché caliente, 2.000 muestras) | **0,079 µs** | 0,071 µs | 0,091 µs | 2,014 µs | < 500 µs ✅ |
| Scan completo de la pregunta (regex + verificación, 500 muestras) | **2,14 µs** | — | 2,34 µs | 18,70 µs | < 1 ms ✅ |
| Primer `hasattr` con caché fría | 1,5 µs | — | — | — | ✅ |

### 8.5 Archivos

| Archivo | Cambio |
| :--- | :--- |
| `src/mcp/grounding.py` | **Nuevo**: `StdlibGrounder`, `GroundingFinding`, marcadores de refutación, directiva de grounding y perfil de latencia |
| `src/mcp/guardrails.py` | Reglas `fictitious_symbols` / `verify_stdlib_symbols` y detección del uso de APIs ficticias con escape para la refutación |
| `src/gateway/server.py` | Escaneo de la pregunta, inyección de la directiva en el bucle ReAct y fusión de las reglas de no-fabricación |
| `tests/test_epistemic_grounding.py` | **Nuevo**: 16 tests (introspección, directiva, refutación, no-fabricación, presupuestos de latencia, gateway) |

---

## 9. Fase 4 — Adaptador de integración Hermes ↔ Synap

### 9.1 Aislamiento dinámico de universos

`derive_universe()` (`src/gateway/server.py:490`) resuelve el universo de cada
turno a partir del identificador del cliente externo:

| Identificador recibido | Universo resuelto |
| :--- | :--- |
| `X-Synap-Universe: hermes-chat-9f2c1d` (cabecera de afinidad de Hermes) | `univ-hermes-hermes-chat-9f2c1d` |
| `user: "hermes:chat:123"` (campo OpenAI estándar) | `univ-hermes-hermes-chat-123` |
| `univ-default` (universo explícito) | `univ-default` (verbatim) |
| Sin identificador | `univ-default` |

El identificador se sanean (solo `[a-z0-9-]`), se acota a 48 caracteres y, si
es largo, se resume con un hash Blake2b de 6 bytes: la resolución es estable,
determinista y válida como identificador de KùzuDB. Cada hilo de Hermes
obtiene así su propio subgrafo y su propio WAL, sin contaminar
`univ-default`.

### 9.2 Configuración del proveedor en Hermes

`scripts/setup_hermes_synap_provider.py` es **idempotente**: valida que el
gateway sirva `synap-reasoning-engine`, registra el modelo en
`~/.hermes/models.json` y cablea el perfil `synap` con la entrada de proveedor
personalizado que declara `session_affinity_header: X-Synap-Universe` (el
mecanismo de Hermes que envía la clave de afinidad de la conversación). Cada
escritura va precedida de una copia de seguridad (`*.bak-setup`) y una segunda
ejecución no modifica nada.

### 9.3 Verificación E2E (`scripts/test_hermes_synap_integration.py`)

| Comprobación | Resultado |
| :--- | --- |
| Turno en streaming con cabecera de sesión | **TTFT 16,06 ms** (presupuesto 350 ms) |
| Bloques internos filtrados al cliente | ninguno (`<think>`, `<tool_call>`, `[GROUNDING…]`, `[DIRECTIVA…]`) |
| Premisa falsa (`asyncio.parallel_sync_all`) | **refutada**, sin uso de la API ficticia |
| Aislamiento de dos sesiones | dos universos distintos, `univ-default` no contaminado |
| Nodos en KùzuDB | el universo derivado registra **11 eventos episódicos** tras la consolidación del buffer Zone 3 |

Artefacto: `data/audit/hermes_synap_integration.json`.

---

## 10. Fase 5 — Pasarela transparente de tool-calling

### 10.1 El conflicto de orquestación

El gateway interceptaba **todos** los tool-calls y los ejecutaba en su
registro local. Un orquestador externo (Hermes) cuyas herramientas (`terminal`,
`file_write`, …) no existen en ese registro recibía una respuesta sin ningún
`tool_calls`, y su ciclo autónomo `/goal` se quedaba sin herramientas.

### 10.2 Modo de orquestación externa

El gateway entra en modo externo cuando la petición trae `tools` del cliente o
cuando el universo deriva de un cliente externo (`univ-hermes-*`). En ese modo:

| Comportamiento | Antes | Ahora |
| :--- | :--- | :--- |
| Tool-call del cliente | se ignoraba (respuesta sin `tool_calls`) | se reenvía como delta OpenAI `tool_calls` y el turno termina con `finish_reason: "tool_calls"` |
| Ejecución local | el gateway ejecutaba su registro | **no se ejecuta nada** |
| Parser de tools | sólo conocía el registro local | conoce el registro local **y** las herramientas declaradas por el cliente |
| Anti-stall interno | inyectaba `[Avanzando automáticamente…]` | **desactivado**: el orquestador externo gestiona su propio presupuesto |
| Timeout de turno | 120 s | **300 s**, con override por cabecera `X-Synap-Turn-Timeout` (acotado a 30-900 s) |

Frame emitido (compatible con OpenAI):

```json
{"choices": [{"index": 0, "delta": {"tool_calls": [
  {"index": 0, "id": "call_terminal_124b958744e74cd3", "type": "function",
   "function": {"name": "terminal", "arguments": "{\"command\": \"ls -la\"}"}}]},
  "finish_reason": "tool_calls"}]}
```

### 10.3 Verificación

| Comprobación | Resultado |
| :--- | --- |
| Test E2E (`tests/test_gateway.py::test_external_tool_calls_are_forwarded_to_the_client`) | la llamada se reenvía con `id`, `type`, `name` y `arguments`; el registro local **no** se invoca |
| Modo nativo preservado (`test_native_mode_still_executes_the_local_registry`) | sin `tools` del cliente, el gateway sigue ejecutando su registro |
| E2E vivo contra el gateway | `terminal` reenviada, `leaked_as_text: ""`, `finish_reason: tool_calls` |
| Modo nativo vivo | `tool_events: ["web_search", "web_search"]` (ejecución local intacta) |
| Batería E2E de Hermes | `status: success`, sin fallos |

Artefacto: `data/audit/hermes_synap_integration.json`.

---

## 11. Fase 6 — Subagentes efímeros en CPU

### 11.1 La herramienta `spawn_subagent`

`src/mcp/tools/spawn_subagent.py` delega una tarea acotada al pool de CPU
(`http://127.0.0.1:8082`, cuatro slots concurrentes), freeing la GPU para el
bucle de razonamiento principal.

| Parámetro | Tipo | Por defecto | Notas |
| :--- | :--- | :--- | :--- |
| `task` | str | — | **obligatorio**; vacío ⇒ error antes de despachar |
| `role` | str | `general_worker` | `code_auditor`, `summarizer`, `fact_checker`, `formatter`, `general_worker` |
| `context` | str | `""` | fragmentos a los que operar (máx. 24.000 caracteres) |
| `max_tokens` | int | 1500 | presupuesto de generación |
| `temperature` | float | 0.2 | muestreo |

Cada rol inyecta su propio *system prompt* especializado; el resultado vuelve
estructurado:

```json
{"status": "success", "role": "code_auditor", "result": "…",
 "latency_ms": 95.4, "worker_model": "qwen2.5-3b-instruct-q8_0"}
```

Los fallos (pool inalcanzable, HTTP 5xx, timeout) devuelven
`{"status": "error", "error": "…"}` sin romper el bucle ReAct.

### 11.2 Verificación

| Comprobación | Resultado |
| :--- | :--- |
| `tests/test_spawn_subagent.py` | **14 tests** (validación, roles, payload, estructura del resultado, pool inalcanzable, HTTP error, timeout, registro, live) |
| Delegación real (`code_auditor`) | identifica el off-by-one del fragmento con su causa raíz |
| Latencia de la delegación | 2,5-10 s (modelo 3B en CPU, 16 hilos) |
| **VRAM durante la delegación** | 12.011 → 12.011 MiB (**0 MiB adicionales**) |
| Herramienta en el catálogo del gateway | 16 herramientas, `spawn_subagent` con sus 5 parámetros y `required: ["task"]` |

El pool de CPU se lanza con `gpu_layers=0`, de modo que el proceso hereda
`CUDA_VISIBLE_DEVICES=""` y el contexto de inferencia vive íntegro en la
memoria del sistema.
