# Operational Specification: Synap & MiniMax Agent Protocol

## 1. Operating Model & Separation of Concerns

Synap is structured on an asymmetric agentic pair:
- **Synap Architect (Antigravity): Master Orchestrator & Repo Custodian**
  - Manages runtime execution, state machines, file operations, CLI interactions, and test runners.
  - Enforces architectural invariants, hardware boundary ceilings, and schema integrity.
  - Formulates bounded task contracts and dispatches them to MiniMax.
  - Runs local audits (JSON schema validation, AST parsing, compiler passes) before any code is committed.
- **MiniMax: High-Throughput Generative Engine**
  - Generates dense code implementations, expansive refactors, documentation drafts, and repetitive boilerplate.
  - Parses raw unstructured episodic dialogue into relational triple graphs.
  - Operates purely within strictly bounded task schemas provided by Synap Architect.

```
 [User Request]
       |
       v
 [AGY ORCHESTRATOR]
   - Evaluates system state & context budget
   - Prepares Task Specification (JSON Schema)
       |
       +----------------------------+
       | Dispatches Task via API    |
       v                            v
 [MINIMAX WORKER]              [Local Hardware Monitor]
   - Executes dense synthesis   - Tracks VRAM/RAM constraints
   - Generates code/triples     
       |
       +----------------------------+
       | Emits Structured Payload   |
       v
 [AGY AUDIT GATE]
   - Validates JSON Schema
   - Runs AST syntax check (Python/Rust)
   - Runs unit tests / benchmarks
       |
       +-----> Passed? ----> [COMMIT TO REPO & UPDATE GRAPH]
       |
       +-----> Failed? ----> [TRIGGER AUTOMATIC ROLLBACK & LOG DEAD-END]
```

---

## 2. Interface Schemas & JSON Contracts

All communication between Synap and MiniMax must strictly adhere to typed JSON contracts.

### 2.1 Task Dispatch Contract (Synap $\rightarrow$ MiniMax)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "SynapToMiniMaxTaskDispatch",
  "type": "object",
  "required": [
    "task_id",
    "universe_id",
    "task_type",
    "target_files",
    "hardware_constraints",
    "input_payload",
    "expected_output_schema"
  ],
  "properties": {
    "task_id": { "type": "string", "format": "uuid" },
    "universe_id": { "type": "string" },
    "task_type": {
      "type": "string",
      "enum": [
        "CODE_SCAFFOLDING",
        "RELATIONAL_TRIPLE_EXTRACTION",
        "DOCUMENTATION_DRAFTING",
        "REFACTORING_AUDIT"
      ]
    },
    "target_files": {
      "type": "array",
      "items": { "type": "string" }
    },
    "hardware_constraints": {
      "type": "object",
      "required": ["max_vram_gb", "target_runtime"],
      "properties": {
        "max_vram_gb": { "type": "number", "maximum": 14.8 },
        "target_runtime": { "type": "string", "enum": ["CUDA", "CPU_AVX512", "EMBEDDED_KUZU"] }
      }
    },
    "input_payload": { "type": "object" },
    "expected_output_schema": { "type": "string" }
  }
}
```

### 2.2 Relational Triple Extraction Payload (MiniMax $\rightarrow$ Synap)

When MiniMax processes evicted conversational turns, it must return relational updates in this explicit format:

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "MiniMaxTripleExtractionResponse",
  "type": "object",
  "required": ["task_id", "concepts", "decisions", "relations"],
  "properties": {
    "task_id": { "type": "string" },
    "concepts": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["id", "name", "domain", "state", "penalty_weight"],
        "properties": {
          "id": { "type": "string" },
          "name": { "type": "string" },
          "domain": { "type": "string" },
          "state": { 
            "type": "string", 
            "enum": ["HYPOTHESIS", "ACTIVE", "VALIDATED", "FAILED_DEAD_END"] 
          },
          "penalty_weight": { "type": "number", "minimum": 0.0, "maximum": 2.0 }
        }
      }
    },
    "decisions": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["id", "summary", "rationale", "state"],
        "properties": {
          "id": { "type": "string" },
          "summary": { "type": "string" },
          "rationale": { "type": "string" },
          "state": { 
            "type": "string", 
            "enum": ["PROPOSED", "COMMITTED", "SUPERSEDED", "REJECTED"] 
          }
        }
      }
    },
    "relations": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["source_id", "target_id", "relation_type", "weight"],
        "properties": {
          "source_id": { "type": "string" },
          "target_id": { "type": "string" },
          "relation_type": { 
            "type": "string", 
            "enum": ["ACTIVATES", "CORRELATES_WITH", "RESULTED_IN"] 
          },
          "weight": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
          "outcome_status": { 
            "type": "string", 
            "enum": ["SUCCESS", "PARTIAL", "DEAD_END"] 
          }
        }
      }
    }
  }
}
```

### 2.3 Verification Pass & Audit Gate Schema

Before Synap commits generated files, an automated verification pass evaluates the output:

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "SynapVerificationResult",
  "type": "object",
  "required": ["task_id", "passed", "checks", "action_taken"],
  "properties": {
    "task_id": { "type": "string" },
    "passed": { "type": "boolean" },
    "checks": {
      "type": "object",
      "required": ["schema_valid", "syntax_valid", "hardware_compliant", "tests_passing"],
      "properties": {
        "schema_valid": { "type": "boolean" },
        "syntax_valid": { "type": "boolean" },
        "hardware_compliant": { "type": "boolean" },
        "tests_passing": { "type": "boolean" },
        "diagnostics": { "type": "array", "items": { "type": "string" } }
      }
    },
    "action_taken": { 
      "type": "string", 
      "enum": ["COMMITTED", "REVERTED_ROLLBACK", "RETRY_DISPATCHED"] 
    }
  }
}
```

---

## 3. Rollback & Fault Tolerance Procedures

If MiniMax emits an output that fails verification, Synap enforces deterministic rollback:

1. **Failure Classification:**
   - **Schema Breach:** Payload violates required JSON types $\rightarrow$ Automatic retry with explicit schema correction prompt.
   - **Syntax Error / Broken AST:** Generated Python/Rust files do not compile $\rightarrow$ Immediate git rollback of target files.
   - **Hardware Boundary Violation:** Output introduces dependency on heavy services (e.g., Neo4j, Redis, Java runtime) $\rightarrow$ Rejection with reference to `PROJECT_CHARTER.md` constraints.
2. **Automatic Rollback Execution:**
   ```bash
   git checkout -- <target_files>
   ```
3. **Dead-End Recording:**
   The failure cause is automatically registered in KùzuDB as a `FAILED_DEAD_END` node associated with the current `Universe`, preventing the orchestrator from dispatching the identical failed strategy again.
