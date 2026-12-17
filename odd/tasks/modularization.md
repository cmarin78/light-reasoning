# Modularization of the Synap monoliths

Objective: split the four oversized modules of `src/` into cohesive units
without changing behavior. Branch `feature/ael-mutantqa-adoption`. Test runner:
`pytest tests --ignore=tests/stress` (plus `mypy --strict` and `ael check --strict`).

## Specs

- **S1** `src/gateway/server.py` keeps only app wiring, the request models it
  serves directly, and compatibility re-exports. Guards move to
  `gateway/guards.py`; route groups move to `gateway/routes/` in later slices.
- **S2** Every public or test-imported name (`_is_deflective_surrender`,
  `_is_premature_conversational_stall`, `create_app`, `derive_universe`, ...)
  stays importable from its historical module during the migration; a
  re-export is removed only when no caller imports it from there.
- **S3** No behavior change: `pytest`, `mypy --strict` and `ael check --strict`
  stay green after every slice.
- **S4** Each slice is one commit; unreachable code found on the way is
  removed with evidence, not moved.

## Tasks

- **T1** Extract the anti-stall and anti-deflection guards into
  `gateway/guards.py`; drop the unreachable block after the first `return`
  in `_synthesize_deflection_resolution`. (done)
- **T2** Extract `ThreadStore` into `gateway/thread_store.py`. (done)
- **T3** Extract `SessionManager` into `gateway/session_manager.py`. (done)
- **T4** Extract the curiosity, experience and dream routes into
  `gateway/routes/cognitive.py`. (done)
- **T5** Extract the vision, audio and presence routes into
  `gateway/routes/sensory.py`. (done)
- **T6** Extract the universe, thread and upload routes into
  `gateway/routes/workspace.py`. (done)
- **T7** Split `storage/kuzu_graph.py` by aggregate (concepts, universes,
  procedural memory, dead ends) behind the existing engine facade. (done)
- **T8** Split `cli/main.py` by command group.
- **T9** Split `reasoning/goal_orchestrator.py` (planning, dispatch,
  verification) and `workspace/indexer.py` (index, query, parsers).

## Log

- **L1** User request, verbatim: "si, empieza a modularizar todo lo que se pueda"
- **L2** T1 evidence: guards extracted verbatim; the 12 lines after the first
  `return cleaned` in `_synthesize_deflection_resolution` were unreachable
  and were deleted.
- **L3** T2/T3 evidence: `ThreadStore` and `SessionManager` moved out of
  `server.py`; every slice kept `373 passed`, `mypy` clean and
  `ael check --strict` at 0 findings. Engram mirror pending: the memory
  server is degraded in this session.
- **L4** T4 evidence: cognitive routes moved verbatim to
  `gateway/routes/cognitive.py` behind `register_cognitive_routes`. Seven
  endpoint tests added to `tests/test_gateway.py` before the move was
  accepted: `392 passed, 17 skipped`, `mypy` clean, `ael check --strict` at
  0 findings.
- **L5** T5 evidence: audio, vision and presence routes moved verbatim to
  `gateway/routes/sensory.py` behind `register_sensory_routes`. Added the
  missing presence briefing endpoint test; `393 passed, 17 skipped`,
  `mypy` clean, `ael check --strict` at 0 findings, no OOM.
- **L6** T6 evidence: universe, thread and upload routes moved verbatim to
  `gateway/routes/workspace.py` behind `register_workspace_routes`. The
  request model moved too and stays importable from `gateway.server` through
  an explicit re-export. `393 passed, 17 skipped`, `mypy` clean,
  `ael check --strict` at 0 findings, no OOM.
- **L7** T7 first slice evidence: the aggregate mixins
  (`curiosity`, `user_identity`, `procedural`, `dead_ends`, `universes`) now
  live under `storage/graph/` over a `GraphPrimitives` ABC; `kuzu_graph.py`
  keeps the facade and the low-level connection/transaction code. State
  constants moved to `storage/graph/constants.py` with explicit re-exports.
  `393 passed, 17 skipped`, `mypy` clean, `ael check --strict` at 0 findings.
- **L8** T7 second slice: concept aggregate + bulk copy paths and the
  spreading-activation walk moved to `storage/graph/`. `kuzu_graph.py` keeps
  the construction, migrations, primitives, links and query surface.
  `393 passed, 17 skipped`, `mypy` clean, `ael check --strict` at 0 findings.
- **L9** T7 final slice: links, correlation edges, query surface and episodic
  writes moved to `storage/graph/`; staging helpers live in `bulk.py`.
  `kuzu_graph.py` is down to 621 lines holding construction, migrations,
  primitives and `close`. `393 passed, 17 skipped`, `mypy` clean,
  `ael check --strict` at 0 findings.
- **L10** T8 fourth slice: the `server` command group (`server`,
  `_server_start`, `_server_stop`, `_gateway_start`, `_gateway_stop`,
  `_server_status`) moved verbatim to `cli/commands/server.py` behind
  `register_server_commands(app)`; `DEFAULT_MODEL`, `DEFAULT_WORKER_MODEL`,
  `DEFAULT_DRAFT_MODEL` and `DEFAULT_CTX_SIZE` moved to `cli/runtime.py` and
  stay re-exported from `cli.main`. `_gateway_start`'s `__file__`-relative
  project root was rebased for the deeper module path. `393 passed,
  17 skipped`, `mypy --strict src/cli` clean, `ael check --strict` at
  0 findings.
- **L11** T8 fifth slice: `chat`, `goal` and every interactive helper
  (gateway turn streaming, goal live monitor, host commands, REPL and
  consolidation) moved verbatim to `cli/commands/chat.py` behind
  `register_chat_commands(app)`. `main.py` re-exports `_run_gateway_repl`,
  `_execute_host_command`, `_stream_gateway_turn` and
  `_consolidate_via_gateway`; test patch targets follow the code to
  `cli.commands.chat`. `393 passed, 17 skipped` after the known latency
  flake passed on rerun, `mypy --strict src/cli` clean, `ael check --strict`
  at 0 findings.
- **L12** T8 final slice: `omp`, `api`, `_worker_start`, `_worker_stop`,
  `start`, `stop` and `restart` moved verbatim to `cli/commands/service.py`
  behind `register_service_commands(app)`. `main.py` keeps only the app,
  the callback and the historical re-export surface (120 lines); the
  `cli.main.*` lifecycle patch targets in `tests/test_cli.py` now point at
  `cli.commands.service`. `393 passed, 17 skipped`, `mypy --strict src/cli`
  clean, `ael check --strict` at 0 findings. T8 done.
- **L13** T9 goal slice: `models.py` (shared dataclasses + domain profile),
  `planning.py` (`PlanningMixin`) and `verification.py`
  (`VerificationMixin`) extracted from `goal_orchestrator.py`; all 32 moved
  definitions were diffed byte-for-byte against `HEAD` and every name stays
  importable from `reasoning.goal_orchestrator`. `393 passed, 17 skipped`,
  `mypy --strict src/reasoning` clean, `ael check --strict` at 0 findings.
- **L14** T9 workspace slice: `IngestionMixin` (`indexing/ingestion.py`),
  `QueryMixin` (`indexing/query.py`) and the leaf `IndexerCore` ABC
  (`indexing/base.py`) extracted from `WorkspaceIndexer`; constants and the
  polyglot/SQL regexes moved to `indexing/constants.py`. The facade keeps the
  cache/root helpers, `write_file`, `execute_in_workspace`, the singleton and
  every historical re-export. `393 passed, 17 skipped`,
  `mypy --strict src/workspace` clean, `ael check --strict` at 0 findings.
  T9 done.
