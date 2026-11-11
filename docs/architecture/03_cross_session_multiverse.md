# Architectural Specification: Cross-Session Multiverse

## 1. Concept: Session as Universe, Multiverse as Global Knowledge

In conventional agent workflows, each session is either entirely ephemeral (context lost upon restart) or dumped into an unindexed historical vector store (causing context pollution, contradictory assertions, and hallucination loops across disparate projects).

Synap formalizes the concept of **Multiverse Branching**:
- **Universe ($U_k$):** A single, isolated user session or independent task branch. It possesses an isolated episodic history, distinct local variable bindings, and independent hypothesis lifecycles.
- **Multiverse ($\mathcal{M}$):** The overarching knowledge manifold connecting all universes. Universes share an underlying semantic ontology, cross-universe entity bridges, and **transferable success/failure heuristics**.

```
+---------------------------------------------------------------------------------------------------+
|                                      THE AGY MULTIVERSE                                           |
|                                                                                                   |
|   +-----------------------+     Canonical Entity Bridge     +-----------------------+             |
|   |   UNIVERSE ALPHA      | <=============================> |    UNIVERSE BETA      |             |
|   | (Session: Task A)     |                                 | (Session: Task B)     |             |
|   |                       |                                 |                       |             |
|   | - Episodic Turns      |      Warning Marker Transfer    | - Episodic Turns      |             |
|   | - Local State Machine | < - - - - - - - - - - - - - - - | - Local State Machine |             |
|   | - Active Decisions    |      [DEAD-END DETECTED]        | - Active Decisions    |             |
|   +-----------+-----------+                                 +-----------+-----------+             |
|               |                                                         |                         |
|               +---------------------------+-----------------------------+                         |
|                                           |                                                       |
|                                           v                                                       |
|                        +-------------------------------------+                                    |
|                        |     GLOBAL SEMANTIC BASE (KùzuDB)   |                                    |
|                        |  - Canonical Concepts               |                                    |
|                        |  - Cross-Universe Hebbian Edges     |                                    |
|                        |  - Global Conflict Arbitration      |                                    |
|                        +-------------------------------------+                                    |
+---------------------------------------------------------------------------------------------------+
```

---

## 2. Universe Isolation Boundaries

Each session is instantiated with a unique `universe_id` (UUIDv7, monotonically increasing). All localized nodes and edges are partitioned using explicit boundary scopes:

```cypher
// Querying strictly inside Universe Alpha
MATCH (u:Universe {id: $universe_id})-[:CONTAINS]->(e:EpisodicEvent)
RETURN e.turn_index, e.content_hash, e.timestamp
ORDER BY e.turn_index ASC;
```

### Boundary Guarantees:
1. **Episodic Strict Isolation:** Turns, conversation buffers, and raw tool outputs from Session A are **never** directly injected into Session B's context window.
2. **Namespace Collision Prevention:** If Universe A defines a local mock `DatabaseClient` and Universe B defines a production `DatabaseClient`, local implementations remain strictly scoped to their respective universe IDs.
3. **Branching & Forking:** Any universe can fork into a sub-universe (e.g., $U_{\alpha} \rightarrow U_{\alpha.1}$), inheriting all historical decisions up to the fork point while isolating subsequent exploratory mutations.

---

## 3. Global Concept Resolution & Canonical Entity Bridges

While episodic turns remain isolated, abstract concepts (`Concept` nodes) and verified architectural patterns are resolved to a global canonical ontology.

### 3.1 Entity Resolution Pipeline

When a background worker extracts a concept from Universe $U_k$:
1. **Lexical Normalization:** String sanitization, case normalization, and alias mapping (e.g., `["KV-Cache", "kv_cache", "key-value cache"]` $\rightarrow$ `concept:kv_cache_management`).
2. **Vector Space Linking:** If lexical matching fails, the concept vector $v_c$ is queried against the global USearch index. If $\text{cosine}(v_c, v_{\text{existing}}) \ge 0.92$, the node is aliased to the existing canonical concept rather than duplicated.
3. **Cross-Universe Edge Creation:**
   ```cypher
   MATCH (u:Universe {id: $universe_id}), (c:Concept {id: $canonical_id})
   MERGE (u)-[r:ACTIVATES]->(c)
   ON CREATE SET r.weight = 0.5, r.co_occurrences = 1
   ON MATCH SET r.co_occurrences = r.co_occurrences + 1;
   ```

---

## 4. Failure Transfer & Negative Warning Markers

The most valuable cross-universe capability is **preventing redundant mistakes**. When an exploratory path in Universe A results in a verified dead-end, the failure marker is propagated to the global ontology without polluting Universe B's episodic history.

```mermaid
flowchart TD
    subgraph UniverseA ["Universe Alpha (Refactoring Task)"]
        DecA["Decision: Apply Quantization Q2_K to Main Model"]
        ExecA["Compilation & Perplexity Test"]
        FailA["Crash: Severe Perplexity Explosion (>15.4)"]
        DecA --> ExecA --> FailA
    end

    subgraph StateUpdate ["Multiverse State Mutation"]
        FailA --> MarkDeadEnd["Mark Concept: 'Quantization_Q2_K_on_14B' as FAILED_DEAD_END"]
        MarkDeadEnd --> SetPenalty["Assign Penalty Weight γ = 1.8"]
        SetPenalty --> EdgeNeg["Weight Edge to Task Class with Negative Correlation"]
    end

    subgraph UniverseB ["Universe Beta (Subsequent Optimization Task)"]
        UserQ["User: 'Optimize inference latency on 14B model'"]
        SpreadingAct["Spreading Activation Traversal"]
        WarningInjection["Inject Warning Marker into Context:
        ⚠️ AVOID: Q2_K Quantization on 14B (Caused perplexity collapse in Universe Alpha)"]
        UserQ --> SpreadingAct
        EdgeNeg -.-> SpreadingAct
        SpreadingAct --> WarningInjection
    end
```

### Warning Marker Injection Schema:
When spreading activation activates a concept with `state == 'FAILED_DEAD_END'`, Zone 2 context compiler renders a high-priority warning marker in the context:

```markdown
### ⚠️ KNOWN DEAD-ENDS & NEGATIVE HEURISTICS (CROSS-UNIVERSE TRANSFER)
- **Concept:** `Quantization_Q2_K_on_14B`
- **Origin Universe:** `univ_01h8x9p2...` (Commit `7f3a8b`)
- **Outcome Status:** `FAILED_DEAD_END` (Penalty: 1.8)
- **Verified Rationale:** Severe perplexity explosion (>15.4) observed on coding benchmarks. Do not propose or re-attempt.
```

---

## 5. Conflict Resolution & Anti-Hallucination Arbitration

When diverging universes assert contradictory conclusions (e.g., Universe A asserts "Library X supports AVX-512" while Universe B asserts "Library X lacks AVX-512 support"), Synap applies an **Empirical Verification Consensus Protocol**:

| Evidence Tier | Source Type | Authority Weight ($W_{\text{auth}}$) | Overrides |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Highest)** | Verified Test Execution / Compiler Output | $1.0$ | Tiers 2, 3, 4 |
| **Tier 2** | Code AST / Static Analysis Invariants | $0.8$ | Tiers 3, 4 |
| **Tier 3** | User Explicit Correction / Direct Input | $0.7$ | Tier 4 |
| **Tier 4 (Lowest)** | Pure Model Generation / Reasoning Trace | $0.3$ | Overridden by any verified fact |

### Conflict Resolution Rule:
If Universe A has Tier 4 evidence and Universe B provides Tier 1 execution evidence:
1. The canonical concept in KùzuDB is immediately updated to match Tier 1 state.
2. A causal invalidation edge `SUPERSEDES` is drawn from Tier 1 decision to Tier 4 decision.
3. Universe A's cached assumptions are flagged as stale on its next wake-up cycle.
