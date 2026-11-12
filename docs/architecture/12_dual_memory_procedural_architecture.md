# Dual-Memory Cognitive Architecture: Declarative + Procedural

Status: **implemented** — `src/storage/procedural_memory.py`, `src/storage/kuzu_graph.py`, `src/inference/context_assembler.py`, and `src/gateway/server.py` implement the parallel human-like dual-memory architecture in Synap.

---

## 1. Theoretical Grounding & Biological Cognitive Analogy

In cognitive science and neurobiology, human memory is strictly bifurcated across distinct anatomical regions:

1. **Declarative Memory (Hippocampus & Neocortex) — The "WHAT":**
   * **Episodic Memory:** Temporal record of events, dialogue turns, and occurrences. In Synap, this is backed by the append-only `DuckDB` WAL.
   * **Semantic Memory:** Structured ontology of concepts, entities, facts, and causal relations. In Synap, this is modeled by `(:Concept)-[:CORRELATES_WITH]->(:Concept)` in `KùzuDB`.
2. **Procedural Memory (Basal Ganglia & Cerebellum) — The "HOW":**
   * Motor skills, operational heuristics, proven tool sequences, execution policies, and automated antipattern avoidance.
   * In Synap, this is modeled as an operational execution graph: `(:TaskPattern)-[:RESOLVED_BY]->(:Recipe)` and connected to concepts via `(:Recipe)-[:OPERATES_ON]->(:Concept)`.

Rather than treating the LLM as a passive conversationalist that repeatedly stalls asking for permission, Synap injects active operational recipes into the working context, teaching the agent how to execute autonomously.

---

## 2. KùzuDB Procedural Relational Schema

```sql
CREATE NODE TABLE IF NOT EXISTS TaskPattern (
    id STRING,
    name STRING,
    signature STRING,
    domain STRING,
    created_at INT64,
    success_count INT32,
    failure_count INT32,
    PRIMARY KEY (id)
);

CREATE NODE TABLE IF NOT EXISTS Recipe (
    id STRING,
    name STRING,
    tool_sequence STRING,
    guidelines STRING,
    state STRING,
    reward_weight DOUBLE,
    penalty_weight DOUBLE,
    last_used INT64,
    execution_count INT32,
    PRIMARY KEY (id)
);

CREATE REL TABLE IF NOT EXISTS RESOLVED_BY (
    FROM TaskPattern TO Recipe,
    weight DOUBLE,
    last_reinforced INT64,
    success_rate DOUBLE
);

CREATE REL TABLE IF NOT EXISTS OPERATES_ON (
    FROM Recipe TO Concept,
    relevance DOUBLE
);
```

### 2.1 Cross-Memory Traversal
The procedural substrate directly intersects with declarative semantic memory:
```cypher
MATCH (p:TaskPattern)-[r1:RESOLVED_BY]->(rec:Recipe)-[r2:OPERATES_ON]->(c:Concept)
WHERE p.id = $pattern_id
RETURN rec.name, rec.guidelines, c.name, rec.reward_weight, rec.penalty_weight
ORDER BY (rec.reward_weight - rec.penalty_weight) DESC;
```

---

## 3. Hebbian Reinforcement & Dead-End Antipattern Suppression

Each recipe maintains independent reinforcement weights:
* `reward_weight`: Incremented by $\Delta_\alpha = +0.2$ upon successful tool execution or task resolution.
* `penalty_weight`: Incremented by $\Delta_\beta = +0.5$ upon tool failure, exception, or conversational stalling loop.
* **Dead-End Transition:** When `penalty_weight >= 2.0` and `penalty_weight > reward_weight * 1.5`, the recipe state automatically transitions to `FAILED_DEAD_END`.

In the context assembler, `FAILED_DEAD_END` recipes are rendered as high-priority negative constraints:
```markdown
- [⚠️ PROCEDURAL DEAD-END] **Conversational Permission Stalling Antipattern** (penalty 3.00):
  Antipattern: Asking '¿Estás de acuerdo?' or promising 'Comenzaré por listar...' without
  invoking tools freezes autonomous progress and causes execution failure.
```

---

## 4. Deterministic 4-Zone Context Partitioning

Zone 2 (16,384 tokens) is partitioned into two deterministic sections:
1. **Zone 2A: Procedural Recipes & Guidelines:** Top-ranked active recipes matching the detected intent signature, followed by active procedural dead-end warnings.
2. **Zone 2B: Declarative Knowledge Subgraph:** Spreading activation concept nodes, ontology tables, and semantic dead ends.

### Invariance Guarantee:
Zone 1 (Immutable Prefix, 4,096 tokens) remains 100% byte-identical across turns regardless of which procedural recipes are selected, preserving full GPU KV cache residency and enabling sub-250 ms Time to First Token (TTFT).

---

## 5. Autonomous ReAct Tool Stream Interception

To prevent tool call markup from leaking to client UIs, `ToolCallStreamParser` in `src/gateway/react.py` provides multi-dialect interception:
* Standard tags: `<tool_call>...</tool_call>`
* Direct function calls: `tool_name(...)` or `tool_name{...}`
* Bare JSON schemas: `{"name": "tool_name", "arguments": {...}}`
* Markdown-fenced JSON blocks: ````json\n{"name": "tool_name", ...}\n````

When intercepted, the tool runs asynchronously via `default_registry.execute()`, its stdout/stderr is formatted into a `TOOL` observation turn, and the generation resumes for final synthesis.

---

## 6. Verification & Test Coverage

* Unit test suite: `tests/test_procedural_memory.py` (KùzuDB schema, seeding, Hebbian updates, context assembly).
* Multi-tier test battery: `tests/test_dual_memory_battery.py` (Tier 1 graph traversal, Tier 2 budget compliance, Tier 3 live end-to-end anti-stalling verification).
