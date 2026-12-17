# Modularization status

Living summary of the ongoing split of Synap's oversized modules. The
authoritative task specs and slice-by-slice evidence live in
`odd/tasks/roadmap.md` and `odd/tasks/modularization.md` (AI-readable); this
page is the human-readable overview.

Branch: `feature/ael-mutantqa-adoption`.

## Why

The monoliths (`gateway/server.py`, `storage/kuzu_graph.py`, `cli/main.py`,
`reasoning/goal_orchestrator.py`, `workspace/indexer.py`) made review and
targeted change expensive. Each slice moves behavior **verbatim**, pins it
with tests, and keeps the public facade unchanged.

## Working agreement

1. Pin behavior with a focused test before moving code that has none.
2. Move verbatim; delete dead code only with evidence.
3. After every slice: full suite, `mypy --strict`, `ael check --strict`,
   and a mutation run where the moved logic is pure.
4. One commit per slice, with its evidence recorded in `odd/tasks/`.
5. Every batch closes with both documentation channels updated (human-readable `docs/development/` and AI-readable `odd/tasks/`) and the branch pushed.

## Current state

### Gateway routes (`src/gateway/routes/`)

| Group | Module | Status |
| --- | --- | --- |
| Cognitive (experiences, curiosity, dream, dialectic) | `cognitive.py` | done |
| Sensory (audio, vision, presence) | `sensory.py` | done |
| Workspace (universes, threads, uploads) | `workspace.py` | done |
| Chat and ReAct (`/api/goal`, `/v1/models`, `/v1/chat/completions`) | `chat.py` | done |

`server.py` keeps app wiring, the request models, the graph/tools/reflect
routes and the ReAct helpers the chat group reads at registration time.

### Storage (`src/storage/graph/`)

`KuzuGraphEngine` is a facade composed of aggregate mixins over a
`GraphPrimitives` ABC (`_fetch`, `_execute`, `_now_ms`, `_transaction`):

- `curiosity.py`, `user_identity.py`, `procedural.py`, `dead_ends.py`,
  `universes.py`
- `concepts.py` (concept aggregate + bulk copy paths), `bulk.py` (shared
  staging helpers), `activation.py` (spreading-activation walk)
- `links.py`, `correlation.py`, `queries.py`, `episodic.py`
- `constants.py` holds the shared `STATE_*`, activation constants and
  `NODE_TABLES`/`REL_TABLES`, re-exported from `storage.kuzu_graph`.

`kuzu_graph.py`: 2744 → 621 lines (construction, migrations, primitives,
`close`). **T11 done.**

`procedural_memory.py` imports the `STATE_*` constants from
`storage.graph.constants` and types its graph against a local
`ProceduralGraph` Protocol (the eleven methods it calls), so it no longer
depends on the engine facade. `vector_index.py` is a pure leaf (stdlib +
numpy + usearch). **T12 done.**

### CLI (`src/cli/`)

- `runtime.py`: shared gateway fallback, graph access, process-state helpers,
  URL defaults, the llama probe and the model/context defaults.
- `agents.py`: Hermes/OMP launchers.
- `commands/graph.py`, `commands/session.py`, `commands/status.py`
  (status + tui), `commands/server.py` (llama-server and gateway
  supervision), `commands/chat.py` (interactive `chat` and `goal`),
  `commands/service.py` (`omp`/`api`, worker pool, `start`/`stop`/`restart`).

`main.py` is now only the Typer app, the callback and the historical
re-export surface (99 lines). **T13 done.**

### Reasoning goal (`src/reasoning/goal/`)

- `dispatch.py`: `DispatchSlot`, `ThroughputDispatcher`, `WorkerSlotState`,
  `GoalTask`, re-exported from `reasoning.goal_orchestrator`.
- `models.py`: shared plan/result dataclasses and the domain-profile model.
- `planning.py`: `PlanningMixin` (`decompose` and its helpers).
- `verification.py`: `VerificationMixin` (`verify` and the markdown
  sanitizer).

`goal_orchestrator.py` keeps the composed `GoalOrchestrator`, execution and
the re-export surface (832 lines). **T14 done.**

### Workspace indexing (`src/workspace/indexing/`)

- `parsing.py`: file parsing and modality helpers.
- `constants.py`: modality extension sets, alias regex, indexer limits and
  the polyglot/SQL regexes.
- `base.py`: `IndexerCore`, the leaf ABC shared by the concern mixins.
- `ingestion.py`: `IngestionMixin` (indexing pipeline, format adapters,
  chunkers).
- `query.py`: `QueryMixin` (atlas/compass/microscope queries).

`indexer.py` is now a 254-line facade composing the mixins and keeping the
cache helpers, write/exec methods and re-exports. **T15 done.**

## Verification

From the repository root, inside `.venv`:

```bash
pytest tests -q --ignore=tests/stress
mypy
ael check --strict </dev/null
PYTHONPATH=src python .agents/skills/kill-mutants/scripts/hunt.py \
  tests/mutation/adapters/<adapter>.py --search anneal --budget 300
```

Two latency-budget tests (`test_reranker.py::test_latency_budget`,
`test_symbolic_guardrails.py::test_output_validator_latency_budget`) are
sensitive to machine load; they can flake during a full run and pass on
rerun.

## Memory mirror

AI-readable persistence uses Engram topics such as
`architecture/gateway-modularization`, `architecture/kuzu-graph-modularization`
and `architecture/synap-modularization-batch`, plus the `odd/tasks/`
documents in the repository.
