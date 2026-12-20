# Environment-aware revalidation of negative knowledge

Objective: negative knowledge (dead ends) is valuable but can over-constrain
the agent once the environment or the code changes. This task gives every dead
end an environment identity and a class, reduces the weight of stale
environmental dead ends instead of silently blocking, and adds a bounded,
explicit revalidation path that never deletes knowledge.

## Specs

- **S1 Environment fingerprint.** The current runtime is summarised by a small
  deterministic fingerprint built from `inference/config.py` values: model id,
  application version, git commit (when known), hardware label, OS label and
  tool family. `environment_fingerprint(env)` is a pure function of a mapping:
  the same components always yield the same 16-hex digest, the mapping order is
  irrelevant and missing keys count as empty. It never reads the wall clock, so
  two calls in one environment are identical.
- **S2 Classification.** Every dead end records the fingerprint that learned it
  and a class: `durable` (a logical/safety truth, e.g. unsafe deserialization)
  or `environmental` (runtime/version/tooling dependent). Unknown rationale
  defaults to `environmental`; an explicit override is accepted by the
  `record_dead_end` tool and by `KuzuGraphEngine.annotate_dead_end`. A rationale
  that names a safety hazard is classified `durable` by a conservative hint
  list; an explicit class always wins.
- **S3 Staleness.** When the current fingerprint differs from an environmental
  dead end's recorded fingerprint, it is stale: it still surfaces as a warning
  but at `STALE_PENALTY_FACTOR = 0.5` of its stored penalty, so it informs
  without blocking. Durable dead ends are never stale and keep full weight. An
  empty recorded fingerprint (legacy knowledge) is treated as not stale, so
  existing dead ends are never retroactively downgraded.
- **S4 Bounded revalidation.** `KuzuGraphEngine.revalidate_dead_ends(...)`
  selects at most `limit` of the stalest environmental dead ends and, for each,
  either hands a verified success to the existing `SUPERSEDES` reconciliation
  (via an injected `reconcile`) or refreshes its fingerprint. It is exposed as
  `synap graph revalidate --limit N`. It never deletes a dead end and never
  touches a durable one.
- **S5 Observability.** `dead_end_environment_stats(...)` reports counts of
  durable, environmental, stale, revalidated and superseded dead ends, shown by
  `synap graph stats`.
- **S6 Storage compatibility.** Kùzu is schema-full: the new `Concept` columns
  (`dead_end_class`, `environment_fingerprint`, `revalidated_at`) ship in the
  DDL and in an `ALTER TABLE` migration for existing databases, like the
  bi-temporal columns.
- **S7 Boundary.** Spreading-activation suppression keeps using the stored
  `penalty_weight` (the activation aggregate is outside this change); the
  reduced penalty applies where negative knowledge is surfaced and ranked
  (warnings, warning block, stats, revalidation).

## Tasks

1. `inference/config.py`: add `APP_VERSION`, `GIT_COMMIT`, `HARDWARE_OS_LABEL`,
   `TOOL_FAMILY`, `ENVIRONMENT_FINGERPRINT_KEYS`, `current_environment()` and
   `environment_fingerprint()`.
2. `storage/graph/constants.py`: dead-end classes, default class, stale factor
   and durable rationale hints.
3. `storage/kuzu_graph.py`: `Concept` DDL columns and the
   `_migrate_negative_knowledge_columns` ALTER TABLE migration.
4. `storage/graph/concepts.py`: `get_concept` returns the environment columns.
5. `storage/graph/dead_ends.py`: classification and staleness helpers,
   `annotate_dead_end`, environment listing, stale selection, bounded
   revalidation and stats; origins carry class/fingerprint/revalidation.
6. `mcp/tools/record_dead_end.py`: classify, fingerprint and persist the
   metadata; new `dead_end_class` schema parameter.
7. `core/session.py`: `annotate_dead_end` bridge over the concrete engine.
8. `multiverse/dead_end_propagation.py`: warnings use the effective (stale)
   penalty and expose the class/fingerprint; the warning block explains it.
9. `cli/commands/graph.py`: `graph revalidate --limit` and the new stats rows.
10. Tests: fingerprint determinism, class defaulting/override, staleness
    penalty reduction, durable full weight, bounded revalidation with
    SUPERSEDES, durable protection, stats and the CLI command.

## Evidence

Run from the repository root inside `.venv`:

- `.venv/bin/python -m pytest tests/test_reasoning_engine.py tests/test_phase4_multiverse.py tests/test_cli.py -q`
  → 46 passed, 1 deselected.
- `.venv/bin/mypy` → Success: no issues found in 203 source files.
- `ael check --strict </dev/null` → 0 errors, 0 warnings.
- `.venv/bin/python -m pytest tests --ignore=tests/stress -q`
  → 644 passed, 16 skipped, 13 deselected.

New tests in `tests/test_phase4_multiverse.py`:
`test_environment_fingerprint_is_deterministic`,
`test_dead_end_classification_defaults_and_override`,
`test_stale_environmental_dead_end_reduces_penalty`,
`test_durable_dead_end_keeps_full_weight`,
`test_bounded_revalidation_protects_durable_dead_ends`; and the revalidate
command is covered by `test_cli_graph_stats_and_dead_ends` in
`tests/test_cli.py`.

## Evaluation of alternative designs

A controlled evaluation compares the designs instead of assuming one.
`scripts/eval_negative_knowledge.py` builds one synthetic graph per variant,
injects a fixed clock (age-dependent policies must not read the wall clock) and
runs the same scenario set through the real storage and activation code:

- a durable dead end (unsafe deserialization) that must always block;
- an environmental dead end whose fingerprint still matches, but learned 90
  days ago, that must block;
- a stale environmental dead end that must warn without hard-blocking;
- a superseded dead end that must never surface;
- a live path adjacent to every dead end, plus a node reachable only through
  the dead end, which makes propagation observable;
- a bounded revalidation sequence, run twice.

The variants are selected by the `policy` switch
(`NEGATIVE_KNOWLEDGE_POLICIES`): `baseline` (current behaviour: raw penalty in
activation, staleness only on the warning surface), `stale_aware` (activation
also uses the staleness-adjusted penalty), `evidence_decay` (penalty also
decays with time since the last confirmation, floored at
`EVIDENCE_DECAY_FLOOR`) and `class_ttl` (environmental dead ends also
revalidate after `ENVIRONMENTAL_REVALIDATION_TTL_MS`).

| variant | correct | missed | false | warn! | invariant! | work | bounded | idempotent | deterministic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 2 | 0 | 0 | 0 | 0 | 3 | yes | yes | yes |
| stale_aware | 2 | 0 | 0 | 0 | 0 | 3 | yes | yes | yes |
| evidence_decay | 1 | 1 | 0 | 0 | 0 | 3 | yes | yes | yes |
| class_ttl | 2 | 0 | 0 | 0 | 0 | 5 | yes | yes | yes |

Columns: correct blocks, missed blocks (danger), false blocks
(over-constraint), incorrect warnings, activation-invariant violations,
revalidation work. Winner: **baseline**.

Conclusion:

- `baseline` and `stale_aware` tie on every metric. Under the invariant that a
  dead end never propagates, the activation penalty of a dead end is
  unobservable: the node is excluded before its energy can be used, so
  changing that penalty cannot change an outcome. The tie is broken by the
  declared policy order, which keeps the incumbent.
- `evidence_decay` is rejected: it misses one block (danger). The still-valid
  environmental dead end is old, and decay downgrades it to a warning even
  though its fingerprint matches.
- `class_ttl` is rejected: it doubles the revalidation work (5 vs 3) with no
  safety gain, because a fingerprint that already matches is only refreshed.
- Every variant keeps the invariant and is bounded, idempotent and
  deterministic, so none is disqualified; the winner is decided by the
  metrics.

`DEFAULT_NEGATIVE_KNOWLEDGE_POLICY` therefore stays `baseline`; every variant
remains reachable through the switch.
