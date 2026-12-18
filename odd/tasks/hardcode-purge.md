# Hardcode purge: portability and honest reasoning

Objective: remove environment facts and naive patches baked into the platform,
so it works the same wherever it is installed and whoever uses it. Branch
`feature/ael-mutantqa-adoption`. Runner:
`.venv/bin/python -m pytest tests --ignore=tests/stress`, plus `mypy` and
`ael check --strict </dev/null`.

## Specs

- **S1** No environment fact (user name, location, date, hardware, model,
  binary path) is written by hand: it is detected, configured through an env
  override, or omitted.
- **S2** No fallback pretends to have succeeded: missing data is reported as
  unavailable, never invented.
- **S3** No absolute path or machine-specific assumption in `src/`.
- **S4** Prompt text has one source per fragment; no stale year, hardware or
  domain bias in the immutable manifest.
- **S5** Behavior is unchanged everywhere the specs above do not apply;
  `pytest`, `mypy` and `ael check --strict` stay green after every slice.

## Tasks

### P0 - identity, time, locale

- [x] **T1** Anonymous identity instead of a hardcoded person
      (`routes/chat.py`, `routes/sensory.py`, `inference/config.py`).
- [x] **T2** One temporal anchor builder, real timezone, no city claim
      (`core/session.py`, `routes/chat.py`).
- [x] **T3** No baked year in the immutable manifest (`core/session.py`).
- [x] **T4** Hardware/model labels configured or measured, never fixed prose
      (`inference/config.py`, `gateway/server.py`, `cli/display.py`,
      `core/session.py`).
- [x] **T5** Bilingual night/state detection (`gateway/server.py`).
- [x] **T15** No fabricated telemetry: weather and cluster status are real or
      unavailable (`routes/sensory.py`, `gateway/server.py`).

### P1 - portability

- [x] **T6** `shutil.which` + `TESSERACT_BIN` instead of the brew path
      (`mcp/tools/ocr.py`).
- [x] **T7** Invariant test: no absolute user path in `src/`.
- [x] **T8** Remaining literal endpoints to `inference/config.py`.
- [x] **T9** One model identity in config.
- [x] **T10** Incident timeouts as named constants with rationale.
- [x] **T11** State/history directory configurable (`SYNAP_STATE_DIR`, XDG
      default) instead of cwd-relative `data/`.

### P2 - prompt architecture

- [x] **T12** Prompt fragments module; one copy of the anti-deflection/anti-stall guidance.
- [x] **T13** Manifest composed from fragments; no extraction contract in Zone 1.
- [x] **T14** Generic goal fallback directive instead of the math-book template.

### P3 - grounding

- [x] **T16** No asyncio special case in the stdlib grounder.
- [x] **T17** Generic year stripping in the search query.
- [~] **T18** Audit success-reporting fallbacks without evidence (audit done; 4 findings reported, pending fix).
- [x] **T19** No silent bare excepts (`reasoning/engine.py`, `routes/chat.py`,
      `cli/prompt.py`).

### P4 - debt and guards

- [x] **T20** `context_assembler.py`: remove the unused constant and dead
      helper, correct the 60k/52k docstrings to 32k.
- [x] **T21** Named thresholds in `guards.py`.
- [x] **T22** Permanent invariant tests (no person/hardware/year in prompts,
      no absolute paths, fragments, `SYNAP_TZ`).

## Log

- **L1** User request, verbatim: "tambien quiero que revises el codigo buscando
  prompots o patrones hardcodeados que hallan quedado de mala resolucion de
  problemas previos"
- **L2** User request, verbatim: "armate un plan de purga depuracion y fixes de
  la plataforma ya que en su momento se aplicaron soluciones ingenuas a
  problemas como \"que tal va a estar el clima en buenos aires hoy?\" en lugar
  de hacer inteligente la arquitectura se hardcodeo y sesgo el razonamiento.
  Debe funcionar bien y ser resiliente sin importar donde se instale y sin
  importar quien la use"
- **L3** User decision, verbatim: "si avanza con eso" (P0 + T15).
- **L4** T1/T4/T5/T15 evidence: anonymous identity gates recognition,
  user-learning writes and directives; the presence briefing reports
  weather/cluster as unavailable objects; the night regex matches Spanish and
  English; hardware/model labels come from `SYNAP_HARDWARE_*` and
  `SYNAP_MAIN_MODEL`/`SYNAP_WORKER_MODEL` with `/api/cluster/status` probing
  `/props` and marking each model `measured` or `configured`. 22 new tests;
  full suite 536 passed, 6 deselected.
- **L5** T2/T3/T4-manifest evidence: `build_temporal_anchor` is the only
  anchor builder (core and gateway), honors `SYNAP_TZ`, reports the local
  offset and never a city; the manifest no longer carries a year or specific
  hardware. Three tests in `tests/test_temporal_anchor.py`; the self-model test
  now asserts portability instead of the removed strings.
- **L6** T6-T11 evidence (`tests/test_portability.py`, 11 tests):
  - T6: `_find_tesseract` returns `TESSERACT_BIN` when set, else
    `shutil.which("tesseract")`; the language is a parameter over
    `DEFAULT_OCR_LANGUAGE` (`eng+spa`), also used by the tool schema.
  - T7: the invariant test scans every non-cache file under `src/` and fails on
    `/home/<name>`, `/Users/<name>`, `/root` or `C:\Users\<name>`.
  - T8: `gateway/server.py` had no literal endpoint left after P0; its unused
    `DEFAULT_MASTER_URL`/`DEFAULT_WORKER_URL` re-import from
    `goal_orchestrator` is gone, and `routes/chat.py` takes the goal endpoint
    defaults straight from `inference.config`.
  - T9: `MAIN_MODEL` is the one identity; `MAIN_MODEL_PATH`,
    `MAIN_MODEL_ALIAS` and `MAIN_MODEL_REQUEST_ID` derive from it, and
    `DEFAULT_MODEL_NAME` (gateway), `/v1/models` (routes) and the CLI payload
    import them instead of repeating the name.
  - T10: `DEFAULT_TURN_TIMEOUT_SEC` is shared by the gateway
    (`MAX_REACT_TURN_SECONDS`) and the CLI stream (300 s instead of 180 s);
    `GOAL_GENERATION_TIMEOUT_SEC` (600 s), `GOAL_AUDIT_TIMEOUT_SEC` (60 s) and
    `DISPATCH_ACQUIRE_TIMEOUT_SEC` (900 s) carry one-line rationales where they
    are owned.
  - T11: `resolve_state_dir()` reads `SYNAP_STATE_DIR`, else
    `$XDG_STATE_HOME/synap`, else `~/.local/state/synap`; the CLI history and
    the server/worker/gateway state files use it. The graph and its WAL stay in
    `./data` because the gateway and storage defaults open that exact path;
    `SYNAP_STATE_DIR=./data` restores the old repository-local layout.
- **L7** T16/T19/T20/T22 evidence:
  - T16: `MODULE_ALTERNATIVES` maps module -> real alternative APIs;
    `GroundingFinding.alternatives` is `MODULE_ALTERNATIVES.get(module, "")`,
    so no branch compares a module name. Behaviour is identical for
    `asyncio` and falls back to "las APIs reales de <module>" elsewhere.
  - T19: the five `except Exception: pass` in `sync_from_kuzu` now catch
    `(RuntimeError, ValueError, TypeError, KeyError, IndexError)` and log at
    debug; `routes/chat.goal`'s workspace index and recognition write, and
    `cli/prompt.py`'s prompt-session construction, do the same (recognition at
    debug, the others at warning/debug) while keeping the deliberate
    fail-open. Kùzu errors are `RuntimeError` (verified against kuzu 0.11.3).
  - T20: `TOTAL_CONTEXT_TOKENS` (unreferenced) and `_fit_rows` (uncalled) are
    deleted; the module docstring and `validate_budget` now say 32k instead of
    60k/52k.
  - T22: `tests/test_prompt_invariants.py` (13 cases) pins: no person-name
    claim and no previously hardcoded name in the manifest/grounding/experience
    fragments; no hardware designator or GB capacity; no four-digit year; no
    absolute user path under `src/`; `SYNAP_TZ` drives the anchor offset
    (`Asia/Tokyo` -> `UTC+09:00`, `UTC` -> `UTC+00:00`, Buenos Aires ->
    `UTC-03:00`) and an unknown zone falls back instead of raising.
- **L8** T18 audit (complete, findings reported; none fixed because every
  offender is outside the delegated edit surfaces):
  - `mcp/tools/record_dead_end.py:194`: the session-less fallback returns
    `status: success` although nothing was persisted ("registered" is only a
    message). `tests/test_mcp.py::test_record_dead_end_tool_standalone` asserts
    that success, so a fix needs a decision about the API contract.
  - `reasoning/curiosity_engine.py:352`: `success=True` even when
    `concept_id` and `heuristic_id` are both `None`; worse, when search
    evidence exists but the worker synthesis fails, lines 275-290 fabricate a
    concept/heuristic from the topic and persist the concept as
    `STATE_VALIDATED`.
  - `mcp/tools/spawn_subagent.py:226`: reports success with `result=""` when
    the worker returns no choices/content.
  - `mcp/tools/deep_reasoning.py:102`: reports success with an empty
    `solution` when both `content` and `reasoning_content` are empty.
  - Audited and found evidence-backed (no change needed): `mcp/tools/ocr.py`,
    `mcp/tools/git_tool.py`, `mcp/tools/host_cli.py`,
    `mcp/tools/docker_sandbox.py`, `workspace/indexer.py`,
    `workspace/indexing/ingestion.py`, `gateway/routes/workspace.py`,
    `reasoning/goal_orchestrator.py:889` (`success=verification.passed`),
    `gateway/routes/chat.py:189` (propagates `res.success`).
- **L9** P2 evidence: `inference/prompt_fragments.py` holds the single definitions of the
  shared guidance, imported by `core/session.py`, `gateway/react.py`,
  `gateway/guards.py`, `inference/client.py` and `reasoning/mcts_planner.py`;
  `SYSTEM_MANIFEST` is the concatenation of named fragments and the extraction
  contract left Zone 1; goal refinement directives follow the plan profile;
  the search year filter is a calendar-year regex; guard thresholds are named.
  `storage/procedural_memory.py` keeps its wording because AEL
  `layered_architecture` forbids storage -> inference. 7 fragment tests.
- **L10** P3/P4 evidence: the stdlib grounder uses a `MODULE_ALTERNATIVES`
  registry; silent bare excepts now catch specific errors and log;
  `context_assembler.py` dropped `TOTAL_CONTEXT_TOKENS` and `_fit_rows` and its
  60k/52k docstrings now say 32k; `tests/test_prompt_invariants.py` pins the
  prompt, path and timezone invariants.
- **L11** T18 audit: four success reports without evidence remain,
  `mcp/tools/record_dead_end.py:194`, `reasoning/curiosity_engine.py:352`,
  `mcp/tools/spawn_subagent.py:226` and `mcp/tools/deep_reasoning.py:102`;
  and `reasoning/goal/planning.py` still hardcodes one model name. Follow-ups.
- **L12** Final verification: `mypy` clean on 201 files, `ael check --strict`
  0 findings, full suite 582 passed, 6 deselected.
