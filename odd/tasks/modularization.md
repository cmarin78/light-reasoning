# Modularization of the Synap monoliths

Objective: split the four oversized modules of `src/` into cohesive units
without changing behavior. Branch `feature/modularization`. Test runner:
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
- **T2** Extract the curiosity, experience and dream routes into
  `gateway/routes/cognitive.py`.
- **T3** Extract the vision, audio and presence routes into
  `gateway/routes/sensory.py`.
- **T4** Extract the universe, thread and upload routes into
  `gateway/routes/workspace.py`.
- **T5** Split `storage/kuzu_graph.py` by aggregate (concepts, universes,
  procedural memory, dead ends) behind the existing engine facade.
- **T6** Split `cli/main.py` by command group.
- **T7** Split `reasoning/goal_orchestrator.py` (planning, dispatch,
  verification) and `workspace/indexer.py` (index, query, parsers).

## Log

- **L1** User request, verbatim: "si, empieza a modularizar todo lo que se pueda"
- **L2** T1 evidence: guards extracted verbatim; the 12 lines after the first
  `return cleaned` in `_synthesize_deflection_resolution` were unreachable
  and were deleted.
