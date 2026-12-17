"""Synap: Universal Reasoning Graph & Infinite Context Orchestrator.

The first AEL specification: component ownership, the load-bearing layout
constraints, the external promises and the decisions that explain them.
"""

import ael
import ael.impl
import ael.ref

# ---------------------------------------------------------------------------
# Intent
# ---------------------------------------------------------------------------

ael.Requirement("bounded_working_context") {
    title = "Bounded working context"
    statement = "A session keeps a fixed-size working context while earlier turns stay retrievable from durable memory."
    rationale = "Long raw histories dilute attention and make prefill latency grow with the conversation."
}

ael.Requirement("local_first_stack") {
    title = "Local-first stack"
    statement = "The full stack runs in one workstation process group with embedded storage and no external services."
}

ael.Requirement("graceful_offline_mode") {
    title = "Graceful offline mode"
    statement = "Every entry point stays usable, in simulation when needed, without a GPU or a running llama-server."
}

ael.Requirement("isolated_universes") {
    title = "Isolated universes"
    statement = "Each conversation universe is isolated, and validated knowledge or dead ends can transfer deliberately between universes."
}

ael.Constraint("embedded_storage_only") {
    title = "Embedded storage only"
    statement = "Persistence uses in-process KùzuDB, USearch and DuckDB, never a networked database or a JVM."
    category = "platform"
    scope = [ref.component("storage")]
}

# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------

ael.Component("storage") {
    title = "Storage engines"
    statement = "Owns the KùzuDB graph, the USearch vector index, the DuckDB WAL and procedural memory."
    satisfies = [ref.requirement("local_first_stack")]
    preserves = [ref.invariant("single_writer_graph")]
    forbids = [
        ael.Forbid(ref.component("gateway")) { per = [ref.decision("layered_architecture")] },
        ael.Forbid(ref.component("cli")) { per = [ref.decision("layered_architecture")] },
        ael.Forbid(ref.component("reasoning")) { per = [ref.decision("layered_architecture")] },
        ael.Forbid(ref.component("multiverse")) { per = [ref.decision("layered_architecture")] },
        ael.Forbid(ref.component("pipeline")) { per = [ref.decision("layered_architecture")] },
        ael.Forbid(ref.component("mcp")) { per = [ref.decision("layered_architecture")] },
        ael.Forbid(ref.component("workspace")) { per = [ref.decision("layered_architecture")] },
        ael.Forbid(ref.component("sensory")) { per = [ref.decision("layered_architecture")] },
        ael.Forbid(ref.component("inference")) { per = [ref.decision("layered_architecture")] },
    ]
}

ael.Component("retrieval") {
    title = "Retrieval and reranking"
    statement = "Scores and reranks candidate memories with a deterministic lexical backend and an optional ONNX cross-encoder."
    forbids = [
        ael.Forbid(ref.component("gateway")) { per = [ref.decision("layered_architecture")] },
        ael.Forbid(ref.component("cli")) { per = [ref.decision("layered_architecture")] },
    ]
}

ael.Component("pipeline") {
    title = "Background extraction pipeline"
    statement = "Digests evicted turns asynchronously, extracting graph triples and applying Hebbian decay."
    uses = [
        ael.Use(ref.component("storage")) { purpose = "Persists extracted concepts and weighted edges." },
    ]
}

ael.Component("multiverse") {
    title = "Multiverse"
    statement = "Forks, arbitrates and bridges isolated session universes, propagating dead ends."
    satisfies = [ref.requirement("isolated_universes")]
    uses = [
        ael.Use(ref.component("storage")) { purpose = "Records universes, branches and cross-universe transfers." },
    ]
}

ael.Component("inference") {
    title = "Inference layer"
    statement = "Assembles the four context zones and talks to the llama-server cluster or its simulator."
    satisfies = [ref.requirement("graceful_offline_mode")]
}

ael.Component("core") {
    title = "Session core"
    statement = "Coordinates a chat session: turn preparation, eviction, memory sync and universe switching."
    preserves = [ref.invariant("prefix_is_byte_stable")]
    uses = [
        ael.Use(ref.component("storage")) { purpose = "Reads and writes the graph, vector index and WAL." },
        ael.Use(ref.component("inference")) { purpose = "Prepares and streams turns." },
        ael.Use(ref.component("multiverse")) { purpose = "Forks and selects universes." },
        ael.Use(ref.component("pipeline")) { purpose = "Hands evicted turns to background extraction." },
        ael.Use(ref.component("retrieval")) { purpose = "Embeds and reranks candidate memories." },
        ael.Use(ref.component("workspace")) { purpose = "Indexes and queries the workspace." },
        ael.Use(ref.component("mcp")) { purpose = "Executes registered tools." },
    ]
}

ael.Component("reasoning") {
    title = "Cognitive reasoning engines"
    statement = "Hosts the critic, MCTS planner, inner dialogue, curiosity, dream loop, post-mortem and goal orchestration."
    uses = [
        ael.Use(ref.component("storage")) { purpose = "Persists heuristics, cues and branch outcomes." },
    ]
}

ael.Component("mcp") {
    title = "MCP tool registry"
    statement = "Registers, guards and executes the cognitive and host tools exposed to the ReAct loop."
    preserves = [ref.invariant("dead_ends_are_first_class")]
    uses = [
        ael.Use(ref.component("storage")) { purpose = "Records tool failures as dead ends." },
        ael.Use(ref.component("workspace")) { purpose = "Maps, reads and executes inside the workspace." },
    ]
}

ael.Component("workspace") {
    title = "Universal workspace indexer"
    statement = "Indexes repository files into a queryable atlas and enforces bounded, safe workspace access."
    uses = [
        ael.Use(ref.component("retrieval")) { purpose = "Embeds and reranks indexed chunks." },
    ]
}

ael.Component("sensory") {
    title = "Sensory engines"
    statement = "Normalizes audio speech and vision inputs into text the reasoning layers consume."
}

ael.Component("gateway") {
    title = "Cognitive gateway"
    statement = "Serves the HTTP API and SPA, runs the ReAct loop and enforces anti-stall and anti-deflection guards."
    uses = [
        ael.Use(ref.component("core")) { purpose = "Owns the live session and its turns." },
        ael.Use(ref.component("mcp")) { purpose = "Executes tools for the ReAct loop." },
        ael.Use(ref.component("reasoning")) { purpose = "Invokes critic, curiosity and goal orchestration." },
        ael.Use(ref.component("inference")) { purpose = "Streams model completions." },
    ]
}

ael.Component("cli") {
    title = "Command line interface"
    statement = "Exposes chat, graph, session and server commands with rich display and slash-command handling."
    uses = [
        ael.Use(ref.component("core")) { purpose = "Runs interactive and single-shot sessions." },
        ael.Use(ref.component("gateway")) { purpose = "Starts the embedded web UI server." },
        ael.Use(ref.component("inference")) { purpose = "Supervises llama-server processes." },
    ]
}

ael.Component("dev_tooling") {
    title = "Audit and benchmark tooling"
    statement = "Reproducible staff audits, benchmarks and stack scripts that measure the running system."
}

# ---------------------------------------------------------------------------
# Behavior
# ---------------------------------------------------------------------------

ael.Operation(ref.component("core"), "prepare_turn") {
    title = "Prepare a turn"
    statement = "Embeds the question, retrieves and reranks memories, spreads activation and renders the four context zones."
    satisfies = [ref.requirement("bounded_working_context")]
    preserves = [ref.invariant("prefix_is_byte_stable")]
    post = ["The rendered prompt fits the zone budget and the immutable prefix is unchanged."]
}

ael.Operation(ref.component("gateway"), "react_stream") {
    title = "Run the ReAct loop"
    statement = "Streams a completion, parses tool calls, executes them off the event loop and feeds observations back."
    effects = { forbids = ["blocking"] }
    errors = { turn_deadline = "The turn is closed after the wall-clock budget instead of hanging the worker." }
}

# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------

ael.Invariant("prefix_is_byte_stable") {
    title = "Prefix is byte-stable"
    statement = "The immutable Zone 1 system manifest stays byte-identical across requests so the KV prefix cache survives."
    category = "budget"
    scope = [ref.component("inference"), ref.component("core")]
    rationale = "Any byte change in the prefix invalidates the cached KV and raises time to first token."
}

ael.Invariant("dead_ends_are_first_class") {
    title = "Dead ends are first class"
    statement = "A failed hypothesis is stored as a penalized graph node, never silently dropped from memory."
    category = "consistency"
    scope = [ref.component("storage"), ref.component("multiverse"), ref.component("reasoning"), ref.component("mcp")]
}

ael.Invariant("single_writer_graph") {
    title = "Single writer graph"
    statement = "Writes to the KùzuDB connection are serialized through one lock while reads use per-thread connections."
    category = "consistency"
    scope = [ref.component("storage")]
}

# ---------------------------------------------------------------------------
# Reasoning
# ---------------------------------------------------------------------------

ael.Decision("layered_architecture") {
    title = "One-way package layering"
    statement = "Packages import strictly downward: cli and gateway at the top, storage at the bottom."
    rationale = "A cycle between a UI layer and the storage engine would make the embedded stack untestable in isolation."
    governs = [
        ref.component("storage"),
        ref.component("retrieval"),
        ref.component("core"),
        ref.component("gateway"),
        ref.component("cli"),
    ]
    rejected_alternatives = {
        flat_package = "A flat namespace would hide accidental coupling between the gateway and the storage internals."
    }
}

ael.Decision("cognitive_graph_over_stuffing") {
    title = "Cognitive graph over context stuffing"
    statement = "Evicted history becomes typed graph entities and causal relations instead of recursive prose summaries."
    rationale = "Recursive summaries blur and hallucinate; typed triples stay queryable and can carry penalties."
    governs = [ref.component("pipeline"), ref.component("storage"), ref.component("core")]
}

ael.Decision("universes_are_isolated") {
    title = "Universes are isolated"
    statement = "A session's universe is an isolated namespace, and cross-universe transfer is explicit and recorded."
    rationale = "Isolation prevents one client's context or dead ends from contaminating another's."
    governs = [ref.component("multiverse"), ref.component("core")]
}

# ---------------------------------------------------------------------------
# Bindings
# ---------------------------------------------------------------------------

impl.Bind(ref.component("storage")) { owns = [impl.glob("src/storage/**")] }
impl.Bind(ref.component("retrieval")) { owns = [impl.glob("src/retrieval/**")] }
impl.Bind(ref.component("pipeline")) { owns = [impl.glob("src/pipeline/**")] }
impl.Bind(ref.component("multiverse")) { owns = [impl.glob("src/multiverse/**")] }
impl.Bind(ref.component("inference")) { owns = [impl.glob("src/inference/**")] }
impl.Bind(ref.component("core")) { owns = [impl.glob("src/core/**")] }
impl.Bind(ref.component("reasoning")) { owns = [impl.glob("src/reasoning/**")] }
impl.Bind(ref.component("mcp")) { owns = [impl.glob("src/mcp/**")] }
impl.Bind(ref.component("workspace")) { owns = [impl.glob("src/workspace/**")] }
impl.Bind(ref.component("sensory")) { owns = [impl.glob("src/sensory/**")] }
impl.Bind(ref.component("gateway")) { owns = [impl.glob("src/gateway/**")] }
impl.Bind(ref.component("cli")) { owns = [impl.glob("src/cli/**")] }
impl.Bind(ref.component("dev_tooling")) { owns = [impl.glob("scripts/**")] }

impl.Bind(ref.component("core").operation("prepare_turn")) {
    code = [impl.symbol("ChatSession::prepare_turn")]
    verified_by = [impl.symbol("test_prefix_invariance")]
}

impl.Bind(ref.invariant("prefix_is_byte_stable")) {
    verified_by = [impl.symbol("test_prefix_invariance")]
}

impl.Bind(ref.invariant("dead_ends_are_first_class")) {
    verified_by = [impl.symbol("test_cognitive_rule_dead_end_decision_invariant")]
}

impl.Bind(ref.invariant("single_writer_graph")) {
    unverified = [impl.Gap {
        reason = "No test exercises concurrent readers and writers on one engine; the suite crashes instead when the goal orchestrator runs after the gateway tests."
    }]
}
