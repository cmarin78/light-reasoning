# Modularization roadmap

Versioned plan for breaking the Synap monoliths apart. Each task is one
reviewable slice with its tests and regression guard, checked with
`pytest`, `mypy --strict`, `ael check --strict` and, where the moved logic is
pure, a MutantQA adapter under `tests/mutation/adapters/`.

## Phase 0 - Stability baseline (done)

- Suite no longer crashes: goal workers are joined before KùzuDB closes.
- `mypy --strict` clean; the stale prompt and anti-deflection assertions fixed.
- CI runs mypy, pytest with a 73% coverage gate, `ael check` and a manual
  mutation sample.

## Phase 1 - First gateway extractions (done)

| Task | Artifact | Guard |
| --- | --- | --- |
| T1 ReAct text guards | `gateway/guards.py` | existing anti-stall/anti-deflection tests |
| T2 Thread store | `gateway/thread_store.py` | gateway thread endpoints |
| T3 Session owner | `gateway/session_manager.py` | gateway + symbolic guardrails |

## Phase 2 - Pure gateway helpers

| Task | Artifact | Tests | Mutation target |
| --- | --- | --- | --- |
| T4 Universe routing (done) | `gateway/routing.py` | `tests/test_gateway_helpers.py` | `derive_universe`: 7/7 mutants killed |
| T5 SSE frame builders (done) | `gateway/frames.py` | `tests/test_gateway_helpers.py` | `_openai_calls`: 5/5 mutants killed |
| T6 Upload file naming and validation (done) | `gateway/uploads.py` | `tests/test_gateway_uploads.py` | `safe_upload_name`: 1/1 mutant killed |

## Phase 3 - Route groups

| Task | Artifact | Tests |
| --- | --- | --- |
| T7 Cognitive routes (curiosity, experiences, dream, dialectic) (done) | `gateway/routes/cognitive.py` | `tests/test_gateway.py` cognitive endpoint tests |
| T8 Sensory routes (audio, vision, presence) (done) | `gateway/routes/sensory.py` | sensory endpoint tests |
| T9 Workspace routes (universes, threads, uploads) (done) | `gateway/routes/workspace.py` | gateway/goal tests |
| T10 Chat and ReAct routes (done) | `gateway/routes/chat.py` | react loop + gateway tests |

## Phase 4 - Storage

| Task | Artifact | Tests |
| --- | --- | --- |
| T11 Split `kuzu_graph.py` by aggregate behind the engine facade (done) | `storage/graph/*.py` | phase 1/4 + bitemporal + WAL tests |
| T12 Vector index and procedural memory ownership (done) | `storage/vector_index.py`, `storage/procedural_memory.py` | phase 1/3 tests |

## Phase 5 - CLI and reasoning

| Task | Artifact | Tests |
| --- | --- | --- |
| T13 Split `cli/main.py` by command group (done) | `cli/commands/*.py` | CLI tests |
| T14 Split `goal_orchestrator.py` (planning, dispatch, verification) (done) | `reasoning/goal/*.py` | goal orchestrator tests |
| T15 Split `workspace/indexer.py` (index, query, parsers) (done) | `workspace/indexing/*.py` | workspace indexer tests |

## Working agreement

1. Before moving code, pin its behavior with a focused test if none exists.
2. Move verbatim; only delete dead code with evidence.
3. After the move: full suite, `mypy`, `ael check`, and a mutation run on the
   extracted pure logic.
4. Update this file and commit the slice with its evidence.
5. Every batch closes with both documentation channels updated (human-readable `docs/development/` and AI-readable `odd/tasks/`) and the branch pushed.

## Progress log

- 2026-12-17 - T4: `derive_universe` and `_tool_names` moved to
  `gateway/routing.py`. Added `tests/test_gateway_helpers.py` (6 tests).
  MutantQA: 7 mutants, 6 killed by the pinned tests, 1 found by annealing,
  7/7 final, no survivors. Full suite 379 passed, mypy clean, AEL 0 findings.
- 2026-12-17 - T5: `_reset_frame`, `_content_frame`, `_tool_call_frame`,
  `_tool_frame` and `_openai_calls` moved to `gateway/frames.py`. Covered by
  the same helper tests plus `test_react_loop`.
- 2026-12-17 - T5 closure: added `tests/mutation/adapters/openai_calls.py`.
  MutantQA: 5 mutants, 5/5 killed by the pinned tests, no survivors.
- 2026-12-17 - T6: `safe_upload_name` and `classify_upload` moved to
  `gateway/uploads.py` with the extension sets and `DEFAULT_UPLOADS_DIR`;
  `server.py` re-exports them and the upload endpoint now calls the helpers.
  Added `tests/test_gateway_uploads.py` (6 tests) and
  `tests/mutation/adapters/upload_naming.py` (1 mutant, killed by all pinned
  tests). Full suite 385 passed, 17 skipped; mypy clean; no OOM in any run.
- 2026-12-17 - T7: experiences, curiosity, dream and dialectic handlers moved
  verbatim to `gateway/routes/cognitive.py` behind
  `register_cognitive_routes(app, session_manager)`; `server.py` keeps the
  call site. Added 7 endpoint tests to `tests/test_gateway.py` (none existed
  before the move). Full suite 392 passed, 17 skipped; mypy clean; no OOM.
- 2026-12-17 - T8: audio, vision and presence handlers moved verbatim to
  `gateway/routes/sensory.py` behind `register_sensory_routes(app,
  session_manager)`. Presence gained its first endpoint test in
  `tests/test_gateway.py`; audio and vision endpoint suites already existed
  and still pass. Full suite 393 passed, 17 skipped; mypy clean; no OOM even
  with the real sensory engines loaded.
- 2026-12-17 - T9: universes, threads and uploads handlers moved verbatim to
  `gateway/routes/workspace.py` behind `register_workspace_routes(app,
  session_manager, thread_store, upload_path)`. `OutputConstraintsRequest`
  moved with them and is re-exported from `gateway.server` for existing
  importers. Orphan imports pruned from `server.py`. Full suite 393 passed,
  17 skipped; mypy clean; no OOM.
- 2026-12-17 - T10: the goal streaming, `/v1/models` and
  `/v1/chat/completions` handlers moved verbatim to
  `gateway/routes/chat.py` behind `register_chat_routes(app,
  session_manager)`. Request models stay in `server.py` (tests import them
  from there) and are read by chat.py through a late import; helpers defined
  in `server.py` are resolved at registration time. Orphan imports pruned.
  Full suite 393 passed, 17 skipped (one reranker latency flake passed on
  retry); mypy clean; no OOM.
- 2026-12-17 - T11 first slice: 27 methods moved verbatim from
  `KuzuGraphEngine` into `storage/graph/{curiosity,user_identity,procedural,
  dead_ends,universes}.py` mixins over an abstract `GraphPrimitives` base
  (`_fetch`, `_execute`, `_now_ms`, `_transaction`). State constants moved to
  `storage/graph/constants.py` and stay importable from `storage.kuzu_graph`.
  The facade is unchanged: same class, same public methods, same MRO surface.
  Storage/phase suites 37 passed; full suite 393 passed, 17 skipped; mypy
  clean; no OOM. Remaining: concepts, bulk copy paths and activation walk.
- 2026-12-17 - T11 second slice: 18 more methods moved to
  `storage/graph/{concepts,activation}.py`. The concept aggregate travels
  with the bulk staging/copy helpers it calls (`_stage`, `_copy_*`,
  `_edge_row`, `_concept_row`, `_assert_concepts_exist`), and the activation
  walk keeps its gamma/frontier constants in `storage/graph/constants.py`,
  still re-exported from `storage.kuzu_graph`. Storage suites 37 passed; full
  suite 393 passed, 17 skipped; mypy clean; no OOM. `kuzu_graph.py` is down
  from 2744 to 1201 lines; remaining: cross-aggregate links, correlation
  edges, bitemporal query and connection lifecycle.
- 2026-12-17 - T11 final slice: the remaining 19 aggregate methods moved to
  `storage/graph/{links,correlation,queries,episodic}.py`, and the shared
  staging helpers to `bulk.py` (inherited by the concept and correlation
  mixins). `NODE_TABLES`/`REL_TABLES` moved to `storage/graph/constants.py`
  and stay re-exported. `kuzu_graph.py` keeps only construction, migrations,
  the Kùzu primitives and `close`: 2744 -> 621 lines, same facade. Storage
  suites 37 passed; full suite 393 passed, 17 skipped; mypy clean; no OOM.
- 2026-12-17 - T13 first slice: shared runtime helpers (`DEFAULT_DB_PATH`,
  `DEFAULT_GATEWAY_URL`, `_open_graph`, `_use_gateway`, `_gateway_online`,
  `_gateway_json`) moved to `cli/runtime.py`, and the `graph` command group
  (12 functions) to `cli/commands/graph.py` behind
  `register_graph_commands(app)`. `main.py` re-exports the runtime names for
  existing importers and patchers. CLI tests 12 passed; full suite 393
  passed, 17 skipped; mypy clean; no OOM.
- 2026-12-17 - T13 second slice: the `session` group (6 functions) moved to
  `cli/commands/session.py` behind `register_session_commands(app)`;
  `DEFAULT_WAL_PATH` joined the shared runtime module. CLI tests 12 passed;
  full suite 393 passed, 17 skipped; mypy clean; no OOM.
- 2026-12-17 - T13 third slice: process-state helpers, URL defaults, the
  llama probe and the gateway liveness check moved to `cli/runtime.py`; the
  Hermes/OMP launchers to `cli/agents.py`; `status`, `tui` and `_render_status`
  to `cli/commands/status.py`. `_render_status` stays re-exported from `main`
  for the existing patch target. CLI tests 12 passed; full suite 393 passed,
  17 skipped; mypy clean; no OOM.
- 2026-12-17 - T14 first slice: `DispatchSlot`, `ThroughputDispatcher`,
  `WorkerSlotState` and `GoalTask` moved verbatim to
  `reasoning/goal/dispatch.py` and stay re-exported from
  `reasoning.goal_orchestrator` for the existing test imports. Goal tests 64
  passed; full suite 393 passed, 17 skipped; mypy clean; no OOM.
- 2026-12-17 - T15 first slice: the eight module-level parsing helpers and
  the modality extension sets moved to `workspace/indexing/`
  (`parsing.py`, `constants.py`) and stay re-exported from
  `workspace.indexer` (`_prefilter_candidates` explicitly, for its test).
  Workspace indexer tests 14 passed; full suite 392 passed + one latency
  flake that passed on rerun; mypy clean; no OOM.
- 2026-12-17 - T13 fourth slice: the `server` command and its supervision
  helpers (`_server_start`, `_server_stop`, `_gateway_start`, `_gateway_stop`,
  `_server_status`) moved verbatim to `cli/commands/server.py` behind
  `register_server_commands(app)`; the model/context defaults joined
  `cli/runtime.py`. `main.py` re-exports the helpers so the existing
  `cli.main.*` patch targets keep working. CLI tests 12 passed; full suite
  393 passed, 17 skipped; `mypy --strict src/cli` clean; `ael check --strict`
  0 errors; no OOM.
- 2026-12-17 - T13 fifth slice: the interactive block (`chat`, `goal`, the
  gateway turn helpers, the goal live monitor and host-command executor, and
  the direct REPL helpers) moved verbatim to `cli/commands/chat.py` behind
  `register_chat_commands(app)`. `main.py` re-exports the helpers the tests
  patch; the affected patch targets in `tests/test_cli.py` and
  `tests/test_goal_orchestrator.py` now point at `cli.commands.chat`. CLI and
  goal tests 44 passed; full suite 392 passed + the known latency flake that
  passed on rerun; `mypy --strict src/cli` clean; `ael check --strict`
  0 findings; no OOM.
- 2026-12-17 - T13 final slice: the `omp`/`api` launchers, the worker pool and
  the `start`/`stop`/`restart` lifecycle commands moved verbatim to
  `cli/commands/service.py` behind `register_service_commands(app)`.
  `main.py` is now only the Typer app, the callback and the historical
  re-export surface (99 lines); the lifecycle test patches moved to
  `cli.commands.service`. CLI and goal tests 44 passed; full suite 393
  passed, 17 skipped; `mypy --strict src/cli` clean; `ael check --strict`
  0 findings; no OOM. T13 complete.
- 2026-12-17 - T14 final slices: shared dataclasses and the domain-profile
  model moved to `reasoning/goal/models.py`; the planning concern
  (`decompose` and its helpers, topic constants and the semantic sanity
  exceptions) to `reasoning/goal/planning.py` as `PlanningMixin`; the
  verification concern (`verify`, `_sanitize_markdown_output`) to
  `reasoning/goal/verification.py` as `VerificationMixin`. `GoalOrchestrator`
  composes both mixins and re-exports every historical name;
  `goal_orchestrator.py` went 1797 -> 832 lines. Goal and gateway-goal tests
  37 passed; full suite 393 passed, 17 skipped; `mypy --strict src/reasoning`
  clean; `ael check --strict` 0 findings. T14 complete.
- 2026-12-17 - T15 final slices: `indexing/ingestion.py` (`IngestionMixin`
  with the ingestion pipeline, format adapters and chunkers),
  `indexing/query.py` (`QueryMixin` with the atlas/compass/microscope
  queries and `_RERANKER`) and `indexing/base.py` (the leaf `IndexerCore`
  ABC shared by both concerns); the indexer constants and regexes joined
  `indexing/constants.py`. `WorkspaceIndexer` is now a facade composing the
  mixins and keeping the cache/root helpers, write/exec methods and the
  historical re-exports; `indexer.py` went 1785 -> 254 lines. All 27 moved
  methods were diffed byte-for-byte against HEAD. Workspace indexer tests 14
  passed; full suite 393 passed, 17 skipped; `mypy --strict src/workspace`
  clean; `ael check --strict` 0 findings. T15 complete.
- 2026-12-17 - T12: `storage/procedural_memory.py` now owns its dependency
  surface: it imports the `STATE_*` constants from `storage.graph.constants`
  instead of the `kuzu_graph` facade and types its graph against a local
  `ProceduralGraph` Protocol listing exactly the eleven engine methods it
  calls. `storage/vector_index.py` was audited as an already-pure leaf
  (stdlib + numpy + usearch, no storage imports). Phase 1/3 tests 18 passed;
  full suite 393 passed, 17 skipped; `mypy --strict src/storage` clean;
  `ael check --strict` 0 findings. Roadmap complete.
