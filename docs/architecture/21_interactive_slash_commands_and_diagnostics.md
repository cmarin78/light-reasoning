# Interactive Slash Commands & System Diagnostics

Status: **Implemented** (`src/cli/prompt.py`, `src/cli/main.py`, `src/gateway/react.py`, `src/mcp/tools/host_cli.py`, `tests/test_cli.py`, `tests/test_prompt.py`).

The Synap chat REPL provides a predictive command console with real-time autocompletion, Fish-style history suggestions, live terminal syntax coloring, and integrated system diagnostics.

---

## 1. Slash Command Suite

| Command | Purpose | Execution Target |
| :--- | :--- | :--- |
| `/goal <objective>` | Autonomous multi-task goal planning and execution with deterministic disk audit | GoalOrchestrator + Hybrid Dispatcher (GPU Master + CPU Pool) |
| `/think <query>` | Epistemic multi-hypothesis deep reasoning | MCTSPlanner parallel universe branching across 4 CPU pool slots |
| `/think:deep <query>` | Explicit deep exploration directive | MCTSPlanner branching search (also recognized in raw Web UI messages) |
| `/command <cmd>` | Safe local host diagnostics and inspection | Direct `host_cli` tool execution with Rich panel formatting |
| `/purge [heur_id\|query]` | Roll back last exchange from active buffer or purge disproven heuristics from KùzuDB/HNSW | `session.rollback_last_exchange` / `procedural.purge_heuristics` |
| `/abort` | Abort session immediately WITHOUT post-mortem consolidation (drop trajectory) | REPL exit bypassing `PostMortemConsolidator` |
| `/reject [reason]` | Reject last turn, record `FAILED_DEAD_END` penalty in KùzuDB, and roll back exchange | `session.record_dead_end` + `session.rollback_last_exchange` |
| `/reflect` | Post-mortem trajectory consolidation into procedural memory | `PostMortemConsolidator` -> KùzuDB + USearch HNSW vector index |
| `/fork <id> [name]` | Fork active reasoning universe into an isolated child branch | `ChatSession.fork_universe` -> MultiverseEngine |
| `/stats` | Telemetry, active universe metrics, and turn statistics | Gateway `/api/universes` or local session telemetry |
| `/warnings` | Inspect safety boundary and semantic constraints from previous turn | `session.last_prepared.warnings` |
| `/help` | Display interactive Rich table with commands and usage examples | `print_command_help` |
| `/clear` | Clear the terminal console screen | `console.clear()` |
| `/exit`, `/quit` | Consolidate session trajectory and exit cleanly | Automatic post-mortem consolidation before exit |

---

## 2. Predictive UX & Syntax Highlighting

The prompt layer (`src/cli/prompt.py`) is powered by `prompt_toolkit`:

1. **`SlashCommandCompleter`**:
   - Triggers predictive dropdown upon typing `/` before argument spaces.
   - Displays command name and Spanish semantic description.
   - Exact matching prevents unwanted suggestion popups once a command is completed.

2. **`SlashCommandLexer`**:
   - Dynamic real-time syntax tokenizer.
   - Known commands: highlighted in bold magenta (`class:synap.command`).
   - Unknown commands: highlighted in italic red (`class:synap.command.unknown`).
   - Command arguments: highlighted in bright white (`class:synap.args`).
   - Conversational text: clean neutral text (`class:synap.text`).

---

## 3. Host Diagnostics Architecture (`/command`)

The `/command` handler bridges the interactive REPL with the MCP `host_cli` diagnostic tool:

```mermaid
flowchart LR
    UserCommand["/command <cmd>"] --> Parse["Parse & Split Arguments"]
    Parse --> WhitelistCheck{"Allowlisted Executable?"}
    WhitelistCheck -- No --> ErrorPanel["Rich Error Panel: Security Boundary Violation"]
    WhitelistCheck -- Yes --> SubprocessRun["subprocess.run(timeout=10s)"]
    SubprocessRun --> SuccessResult["Rich Formatted Panel: stdout"]
    SubprocessRun --> TimeoutError["Rich Error Panel: Execution Error"]
```

### Whitelist Boundaries
Permitted diagnostic binaries (`ALLOWED_COMMANDS`):
`cat`, `curl`, `df`, `docker`, `echo`, `env`, `free`, `git`, `grep`, `head`, `ip`, `ls`, `nvidia-smi`, `ps`, `pwd`, `pytest`, `python`, `python3`, `sleep`, `synap`, `tail`, `uname`, `uptime`, `wc`, `which`, `whoami`.

Destructive patterns (e.g. `rm `, `mkfs`, `dd `, `shutdown`, `:(){`, `kill -9 1`, shell redirection) are blocked at the perimeter.

---

## 4. Deep Reasoning Dispatch (`/think`)

When the user prefixes a prompt with `/think` or `/think:deep`:
1. The REPL strips the directive and marks `deep_exploration=True`.
2. In the Gateway, `detect_deep_exploration` intercepts the directive across both CLI streams and Web UI requests.
3. The turn forks the parent universe into ephemeral KùzuDB universes and branches out across the 4-slot CPU pool (`:8082`), scoring the leaves with the epistemic value function before synthesizing the final reply.
