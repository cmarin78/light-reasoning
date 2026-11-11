# Phase 4 Implementation: Multiverse Engine & Cross-Session Transfer

Status: **implemented** — `src/multiverse/` implements the multiverse
described in
[03_cross_session_multiverse.md](03_cross_session_multiverse.md).

---

## 1. Module Map

| Module | Responsibility |
| --- | --- |
| `src/multiverse/universe_branch.py` | Session lifecycle: universe creation, forking with historical decision snapshots, lineage queries, portable snapshots. |
| `src/multiverse/cross_universe_bridge.py` | Canonical entity resolution: lexical normalisation, alias table, vector linking (cosine ≥ 0.92), cross-universe `ACTIVATES`/`CONTAINS` edges. |
| `src/multiverse/dead_end_propagation.py` | Negative knowledge transfer: failure recording, transferable warnings, Zone 2 warning block. |
| `src/multiverse/conflict_arbitration.py` | Evidence-tier arbitration, `SUPERSEDES` invalidation edges, stale-assumption flagging. |
| `src/multiverse/engine.py` | Unified façade: session lifecycle, transfer queries, context pre-assembly hooks. |

## 2. Isolation Boundaries

Every universe owns its raw transcript; nothing crosses the boundary:

* the episodic log is queried per universe (`EpisodicWAL.fetch_turns`);
* the graph scopes the events with `MATCH (u:Universe {id})-[:CONTAINS]->(e:EpisodicEvent)`;
* the Phase 2 pipeline now links every `EpisodicEvent` node to its universe,
  which is what makes the isolation query return the right rows.

A dead-end transfer carries **negative heuristics only** — concept id,
origin universe, penalty, outcome status and the verified rationale of the
rejected decision. No episodic turn of the origin universe is read, copied or
rendered.

## 3. Canonical Entity Bridging

```python
bridge.resolve_or_create_canonical_concept(
    universe_id, name, domain, embedding, state="ACTIVE", penalty_weight=0.0
) -> str
```

1. **Lexical normalisation** — lower-case, symbol stripping, whitespace
   collapsing and an alias table (`KV-Cache`, `kv_cache`, `key-value cache`
   → `kv_cache_management`). The canonical id is `concept:<key>`.
2. **Vector linking** — the embedding is matched against the global USearch
   index; a cosine similarity of at least **0.92** aliases the concept to the
   existing canonical node instead of duplicating it.
3. **Cross-universe edges** — `CONTAINS` scopes the concept to the universe
   and `ACTIVATES` records the bridge, exactly as the architecture doc
   prescribes.

## 4. Negative Knowledge Transfer

`record_failure` performs the state mutation of the architecture doc:

* the concept becomes `FAILED_DEAD_END` with the penalty weight (default
  1.8), keeping the strongest penalty ever applied;
* a `REJECTED` decision carries the summary and the verified rationale;
* an episodic event records the failure **inside the origin universe**;
* the decision is linked to that event with `RESULTED_IN` /
  `outcome_status = 'DEAD_END'` and `impact_score = -penalty`, and to the
  dead concept with `ACTIVATES`.

`get_transferable_warnings(target_universe_id, candidate_concept_ids)`
resolves the warnings that apply to a universe: a warning is raised when a
candidate concept — or one of its 1-hop `CORRELATES_WITH` neighbours — is a
proven dead end. Warnings raised by the target universe itself are excluded
(they are not transfers; `include_local=True` returns them anyway). The
`render_warning_block` helper emits the Zone 2 block of the architecture doc:

```markdown
### ⚠️ KNOWN DEAD-ENDS & NEGATIVE HEURISTICS (CROSS-UNIVERSE TRANSFER)
- **Concept:** `concept:quantization_q2_k_on_14b`
- **Origin Universe:** `univ-001`
- **Outcome Status:** `FAILED_DEAD_END` (Penalty: 1.80)
- **Verified Rationale:** Severe perplexity explosion (>15.4) … Do not propose or re-attempt.
```

## 5. Conflict Arbitration

| Tier | Source | W (authority) |
| --- | --- | --- |
| `TIER_1_EXECUTION` | verified test execution / compiler output | 1.0 |
| `TIER_2_STATIC_AST` | code AST / static analysis invariants | 0.8 |
| `TIER_3_USER_INPUT` | explicit user correction / direct input | 0.7 |
| `TIER_4_GENERATION` | pure model generation / reasoning trace | 0.3 |

`arbitrate(concept_id, assertion_a, assertion_b)` selects the assertion with
the higher authority weight (the tier weight scaled by the confidence),
persists the outcome and returns the resolution document:

1. the canonical concept is updated to the winning state;
2. the winning decision supersedes the losing one through the new
   `SUPERSEDES` relation;
3. the losing decision is flagged `SUPERSEDED` in its own universe, so the
   stale assumption is refreshed on the next wake-up cycle.

Equal authority is resolved deterministically: the older claim stays in
force, the universe id breaks the tie.

## 6. Branching

`UniverseBranch.fork(new_universe_id, new_name)` creates a child universe
that inherits the decisions recorded up to the fork point. The inherited
decisions are copied under child-scoped identifiers (`<child>~<decision>`),
so the parent keeps its own lineage untouched and every mutation after the
fork stays inside the child. The parent link lives in the `Universe.metadata`
document, which keeps the schema of the architecture doc 01 unchanged.

## 7. Schema Extensions

The multiverse architecture doc mandates two relations that the Phase 1
schema did not declare:

| Relation | Definition | Reason |
| --- | --- | --- |
| `ACTIVATES` | `FROM Universe TO Concept` (added to the existing pairs) | canonical entity bridge (doc 03, section 3.1) |
| `SUPERSEDES` | `FROM Decision TO Decision` | causal invalidation edge (doc 03, section 5) |

KùzuDB cannot add a FROM/TO pair to an existing rel table, so the engine
rebuilds `ACTIVATES` on the first start against an existing database: the
edges are read out, the table is renamed, recreated with the additional pair
and the edges are written back.

## 8. Compliance Numbers

Measured by `tests/benchmark_phase4.py` (25,000 canonical concepts, 25,000
correlation edges, 50 simultaneous universes):

| Gate | Budget | Measured |
| --- | --- | --- |
| Cross-universe warning resolution | < 15 ms | **11.1 ms** max (8.7 ms avg) |
| Canonical concept resolution | < 25 ms | 19.0 ms max (7.2 ms avg) |
| Universe isolation query | — | 1.3 ms max |
| Isolation violations | 0 | **0** (no universe observes foreign events) |
| Warnings propagated | > 0 | 6 universes warned |

```bash
.venv/bin/python tests/benchmark_phase4.py      # JSON compliance report
.venv/bin/python tests/test_phase4_multiverse.py # behavioural regression checks
```
