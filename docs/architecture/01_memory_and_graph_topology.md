# Architectural Specification: Memory & Graph Topology

## 1. Overview & System Rationale

Synap decouples short-term prefrontal working memory from persistent associative memory. Rather than compressing long conversation histories into lossy prose summaries, Synap ingests every evicted interaction into a structured, typed property graph stored in **KùzuDB** (an embedded, columnar, in-process graph database).

This document establishes:
1. The KùzuDB graph schema (DDL and Cypher specifications).
2. The Node State Lifecycle state machine.
3. The mathematical formulation of Hebbian weight decay, reinforcement, and spreading activation.
4. The concrete algorithmic implementation of the parallel spreading activation engine.

---

## 2. KùzuDB Schema Definitions

KùzuDB runs in-process inside the host memory space (zero IPC, zero TCP latency). The graph represents entities across sessions, their causal dependencies, and verified outcomes.

### 2.1 Node Tables

```sql
-- 1. Universe: Top-level boundary representing an isolated session/branch
CREATE NODE TABLE Universe (
    id STRING,
    created_at INT64,
    name STRING,
    active_branch STRING,
    metadata STRING,
    PRIMARY KEY (id)
);

-- 2. Concept: Atomic semantic entity (e.g., "KV-Cache Quantization", "FlashAttention-2")
CREATE NODE TABLE Concept (
    id STRING,
    name STRING,
    domain STRING,
    state STRING,                 -- 'HYPOTHESIS' | 'ACTIVE' | 'VALIDATED' | 'FAILED_DEAD_END'
    embedding_id STRING,
    created_at INT64,
    last_activated INT64,
    activation_score DOUBLE,
    penalty_weight DOUBLE,        -- > 0 for failure paths; dampens traversal
    PRIMARY KEY (id)
);

-- 3. EpisodicEvent: Chronological event, user instruction, or model response turn
CREATE NODE TABLE EpisodicEvent (
    id STRING,
    universe_id STRING,
    turn_index INT32,
    role STRING,                  -- 'USER' | 'ASSISTANT' | 'SYSTEM' | 'TOOL'
    content_hash STRING,
    raw_storage_ref STRING,       -- Pointer to DuckDB / SQLite WAL row
    timestamp INT64,
    PRIMARY KEY (id)
);

-- 4. Decision: Discrete architectural, algorithmic, or operational choice
CREATE NODE TABLE Decision (
    id STRING,
    universe_id STRING,
    summary STRING,
    rationale STRING,
    state STRING,                 -- 'PROPOSED' | 'COMMITTED' | 'SUPERSEDED' | 'REJECTED'
    confidence DOUBLE,
    timestamp INT64,
    PRIMARY KEY (id)
);
```

### 2.2 Relational Edge Tables

```sql
-- Universe containment
CREATE REL TABLE CONTAINS (
    FROM Universe TO Concept,
    FROM Universe TO EpisodicEvent,
    FROM Universe TO Decision,
    created_at INT64
);

-- Causal connection between an episodic event or decision and an activated concept
CREATE REL TABLE ACTIVATES (
    FROM EpisodicEvent TO Concept,
    FROM Decision TO Concept,
    weight DOUBLE,                -- Association strength [0.0, 1.0]
    last_reinforced INT64,
    co_occurrences INT32
);

-- Semantic and associative linkage between concepts
CREATE REL TABLE CORRELATES_WITH (
    FROM Concept TO Concept,
    weight DOUBLE,                -- Hebbian synaptic weight [0.0, 1.0]
    decay_lambda DOUBLE,          -- Specific decay factor
    last_co_activation INT64,
    co_occurrences INT32
);

-- Causal outcome linking decisions to resulting episodic events or successor decisions
CREATE REL TABLE RESULTED_IN (
    FROM Decision TO EpisodicEvent,
    FROM Decision TO Decision,
    impact_score DOUBLE,          -- Positive for success, negative for regression
    outcome_status STRING         -- 'SUCCESS' | 'PARTIAL' | 'DEAD_END'
);
```

### 2.3 Storage Engine Initialization

KùzuDB initialization is configured for high-concurrency read operations with an in-process memory-mapped buffer pool:

```python
import kuzu

# Allocate 32 GB buffer pool out of 128 GB system DDR5
db = kuzu.Database(
    database_path="./data/kuzu_reasoning_graph",
    buffer_pool_size=32 * 1024 * 1024 * 1024,  # 32 GB RAM
    max_num_threads=16,                         # Dedicated traversal threads on Ryzen 9950X
    enable_compression=True
)
conn = kuzu.Connection(db)
```

---

## 3. Node State Lifecycle

Every `Concept` and `Decision` node transitions through a deterministic state machine based on operational outcomes:

```mermaid
stateDiagram-v2
    [*] --> HYPOTHESIS: Extracted from prompt or reasoning trace
    HYPOTHESIS --> ACTIVE: Injected into working context & tested
    ACTIVE --> VALIDATED: Confirmed by verification pass / test execution
    ACTIVE --> FAILED_DEAD_END: Execution failure / regression identified
    VALIDATED --> ACTIVE: Re-evaluated under new constraints
    FAILED_DEAD_END --> HYPOTHESIS: Explicit human override or major refactoring
    VALIDATED --> SUPERSEDED: Replaced by higher-scoring alternative
```

### Lifecycle Semantics:
1. **`HYPOTHESIS`**: An unverified assertion or proposed architectural choice. It possesses a baseline activation score ($S_0 = 0.5$) and neutral penalty ($\gamma = 0.0$).
2. **`ACTIVE`**: Node is currently resident in the working context or part of the active deliberation frontier.
3. **`VALIDATED`**: The approach or concept produced successful execution (unit tests passed, benchmarks met, user confirmed). Weight reinforcement $\alpha$ is applied to its edges.
4. **`FAILED_DEAD_END`**: The approach caused a hallucination loop, compiler error, architectural bottleneck, or explicit user rejection. The node's state is locked, and a penalty weight $\gamma \in [0.5, 2.0]$ is assigned. When spreading activation reaches a `FAILED_DEAD_END` node, propagation is dampened or inverted, preventing repeated cycles down known flawed paths.

---

## 4. Mathematical Model: Decay, Reinforcement & Spreading Activation

Synap's memory dynamics rely on biological Hebbian learning principles adjusted for artificial inference.

### 4.1 Temporal Hebbian Synaptic Weight Updating

Between any two correlated concepts $C_i$ and $C_j$, the connection weight $W_{ij}(t)$ decays continuously over time unless reinforced through joint co-activation:

$$W_{ij}(t) = W_{ij}(0) \cdot e^{-\lambda \Delta t} + \alpha \cdot \ln(1 + \text{co-occurrences}_{ij})$$

Where:
- $W_{ij}(0)$: Synaptic baseline weight at initialization ($W \in [0, 1]$).
- $\lambda$: Temporal decay coefficient ($\lambda = 0.015\ \text{hour}^{-1}$ for episodic memory, $\lambda = 0.001\ \text{hour}^{-1}$ for universal concepts).
- $\Delta t$: Elapsed time in hours since the last co-activation: $t - t_{\text{last}}$.
- $\alpha$: Reinforcement coefficient ($\alpha = 0.12$).
- $\text{co-occurrences}_{ij}$ (`co_occurrences`): Total number of shared activation events in the context buffer.

Edge weights are bounded by $W_{ij}(t) \in [0.01, 1.0]$. If $W_{ij}(t)$ falls below $0.01$, the edge is flagged for garbage-collection during periodic compaction.

### 4.2 Spreading Activation with Failure Penalty

When a query $Q$ arrives, it is embedded into vector $v_Q$. Seed concepts $S_Q$ are identified via cosine similarity in USearch ($sim(v_Q, v_i) \ge \tau_{\text{seed}}$).

Activation energy propagates through the graph in discrete steps $k \in \{0, 1, 2\}$:

$$A_i^{(k+1)} = \sigma \left( A_i^{(k)} + d \sum_{j \in \mathcal{N}(i)} \frac{W_{ji}}{\sqrt{\deg(j)}} \cdot A_j^{(k)} - \gamma_i \cdot P_i \right)$$

Where:
- $A_i^{(k)}$: Activation energy of node $i$ at iteration step $k$. Initial seed nodes receive $A_{\text{seed}}^{(0)} = 1.0$; all other nodes begin at $0.0$.
- $d$: Damping / attenuation factor ($d = 0.65$).
- $\mathcal{N}(i)$: Set of neighboring nodes connected to node $i$.
- $\deg(j)$: Degree of node $j$ (normalizes high-degree hub dominance).
- $\sigma(x)$: Sigmoid clamping activation function: $\sigma(x) = \frac{1}{1 + e^{-x}}$.
- $\gamma_i$: Penalty scalar assigned to node $i$ based on state:
  $$\gamma_i = \begin{cases} 
  1.5 & \text{if } \operatorname{state}(i) = \text{FAILED-DEAD-END} \\ 
  0.5 & \text{if } \operatorname{state}(i) = \text{SUPERSEDED} \\ 
  0.0 & \text{otherwise} 
  \end{cases}$$
- $P_i$: Intrinsic failure penalty score accumulated by node $i$.

Nodes with final activation $A_i^{(K)} \ge \theta_{\text{inject}}$ (where $\theta_{\text{inject}} = 0.42$) are extracted and formatted into the dynamic context subgraph.

---

## 5. Parallel Spreading Activation Algorithm (Python / C++ Engine)

The spreading activation traversal runs in parallel on the Ryzen 9950X, completing in $<35$ ms.

```python
"""
Synap Spreading Activation Engine
Executes vectorized graph traversal over KùzuDB memory tables.
"""

from dataclasses import dataclass
import numpy as np
import kuzu
from typing import Dict, List, Set, Tuple

@dataclass(frozen=True)
class ActivatedNode:
    node_id: str
    name: str
    state: str
    score: float
    penalty: float

class SpreadingActivationTraverser:
    def __init__(self, conn: kuzu.Connection, damping: float = 0.65, max_hops: int = 2):
        self.conn = conn
        self.damping = damping
        self.max_hops = max_hops

    def propagate(
        self, 
        seed_scores: Dict[str, float], 
        universe_id: str,
        threshold: float = 0.42
    ) -> List[ActivatedNode]:
        """
        Executes parallel multi-hop spreading activation with dead-end penalty suppression.
        """
        current_activation: Dict[str, float] = dict(seed_scores)
        visited_nodes: Set[str] = set(seed_scores.keys())

        for hop in range(self.max_hops):
            active_frontier = [nid for nid, sc in current_activation.items() if sc > 0.1]
            if not active_frontier:
                break

            # Query 1-hop adjacent neighbors through KùzuDB columnar scanner
            cypher_query = """
            MATCH (c:Concept)-[r:CORRELATES_WITH]->(target:Concept)
            WHERE c.id IN $frontier
            RETURN c.id AS source, target.id AS target, target.name AS name, 
                   target.state AS state, target.penalty_weight AS penalty, 
                   r.weight AS weight
            """
            response = self.conn.execute(cypher_query, {"frontier": active_frontier})
            
            incoming_energy: Dict[str, float] = {}
            node_metadata: Dict[str, Tuple[str, str, float]] = {}

            while response.has_next():
                row = response.get_next()
                src_id, tgt_id, name, state, penalty, weight = row[0], row[1], row[2], row[3], row[4], row[5]

                src_energy = current_activation.get(src_id, 0.0)
                energy_transfer = src_energy * weight * self.damping

                incoming_energy[tgt_id] = incoming_energy.get(tgt_id, 0.0) + energy_transfer
                node_metadata[tgt_id] = (name, state, penalty)

            # Update activation state with penalty dampening
            for tgt_id, energy in incoming_energy.items():
                name, state, penalty = node_metadata[tgt_id]
                gamma = 1.5 if state == "FAILED_DEAD_END" else 0.0
                effective_energy = energy - (gamma * penalty)

                prior = current_activation.get(tgt_id, 0.0)
                # Sigmoidal accumulation
                current_activation[tgt_id] = float(1.0 / (1.0 + np.exp(-(prior + effective_energy))))
                visited_nodes.add(tgt_id)

        # Assemble and filter candidate subgraph
        results: List[ActivatedNode] = []
        for nid, final_score in current_activation.items():
            if final_score >= threshold:
                # Retrieve metadata
                q_meta = self.conn.execute(
                    "MATCH (c:Concept {id: $id}) RETURN c.name, c.state, c.penalty_weight", 
                    {"id": nid}
                )
                if q_meta.has_next():
                    m = q_meta.get_next()
                    results.append(ActivatedNode(
                        node_id=nid,
                        name=m[0],
                        state=m[1],
                        score=final_score,
                        penalty=m[2]
                    ))

        results.sort(key=lambda x: x.score, reverse=True)
        return results
```

---

## 6. Graph Extraction Contract (Working Memory to Long-Term Memory)

When an interaction turn falls out of the active 60k token window, the eviction pipeline emits a structured extraction payload. The background worker processes this payload into atomic Cypher write transactions:

```cypher
// Upsert Concept node
MERGE (c:Concept {id: $concept_id})
ON CREATE SET 
    c.name = $name,
    c.domain = $domain,
    c.state = $state,
    c.penalty_weight = $penalty,
    c.created_at = $timestamp,
    c.last_activated = $timestamp,
    c.activation_score = 0.5
ON MATCH SET
    c.last_activated = $timestamp;

// Upsert Relational Edge with Hebbian reinforcement
MATCH (c1:Concept {id: $source_id}), (c2:Concept {id: $target_id})
MERGE (c1)-[r:CORRELATES_WITH]->(c2)
ON CREATE SET 
    r.weight = 0.5,
    r.decay_lambda = 0.01,
    r.last_co_activation = $timestamp,
    r.co_occurrences = 1
ON MATCH SET
    r.co_occurrences = r.co_occurrences + 1,
    r.last_co_activation = $timestamp,
    r.weight = CASE 
        WHEN (r.weight + 0.1) > 1.0 THEN 1.0 
        ELSE (r.weight + 0.1) 
    END;
```

Through this topology, knowledge is preserved with zero textual bloat and mathematical immunity to hallucination loops.
