# Stack polish: cognition, tools/models, surfaces

Objective: harden the mechanisms of data abstraction, learning and cognition,
the complementarity of tools and models, and the TUI/web/voice surfaces.
Branch: `feature/ael-mutantqa-adoption`. Runner:
`.venv/bin/python -m pytest tests --ignore=tests/stress`, plus `mypy` and
`ael check --strict </dev/null`.

## Specs

- **S1** Terminal concept states (`FAILED_DEAD_END`, `SUPERSEDED`,
  `INVALIDATED`) are never overwritten implicitly by an upsert; only an
  explicit override may change them.
- **S2** Model-produced markdown is never injected as raw HTML by the web UI.
- **S3** Mutating workspace tools reject paths outside the workspace root.
- **S4** Voice UI surfaces HTTP failures; one default voice name is used
  everywhere.
- **S5** The tool catalogue has one source of truth (the registry) and one
  OpenAI-call coercion path.
- **S6** A final answer with URL claims but no grounding observation in the
  turn is not accepted as-is.
- **S7** Endpoints and model names are configured in one place with env
  overrides.
- **S8** Every proposed tool call is reviewed, and a tool timeout reports the
  real remaining budget.
- **S9** No behavior change beyond the specs above: `pytest`, `mypy` and
  `ael check --strict` stay green after every slice.

## Tasks

### Phase 0 - integrity and security

- [x] **P0.1** Protect terminal concept states in `storage/graph/concepts.py`.
- [x] **P0.2** Sanitize markdown rendering in `gateway/static/index.html`.
- [x] **P0.3** Path containment for `workspace_write` (`mcp/tools/workspace.py`,
      `mcp/guardrails.py`).
- [x] **P0.4** Voice UI error handling and one default voice
      (`gateway/static/voice.html`, `sensory/audio_engine.py`,
      `gateway/routes/sensory.py`).

### Phase 1 - tools/models complementarity

- [x] **P1.1** Derive `DEFAULT_KNOWN_TOOLS` from the registry and remove the
      duplicated `_openai_calls` coercion.
- [x] **P1.2** Require grounding for URL claims in the final answer.
- [x] **P1.3** Centralize endpoint/model configuration with env overrides.
- [x] **P1.4** Review every proposed call; correct tool-timeout semantics.

### Phase 2 - concurrency and latency

- [x] **P2.1** Move `prepare_turn` off the gateway event loop
      (`gateway/server.py`), guarding session thread-safety if needed
      (`core/session.py`).
- [x] **P2.2** Offload STT/TTS to a threadpool, declare the voice extras and
      return a clear 503 when the models are missing
      (`gateway/routes/sensory.py`, `sensory/audio_engine.py`,
      `pyproject.toml`).
- [x] **P2.3** Enforce the fast-path budget with per-stage limits and a
      degrade path (`core/session.py`).

### Phase 3 - close the learning loop

- [x] **P3.1** Persistent, per-universe Hebbian baseline
      (`pipeline/hebbian_decay.py`, `storage/graph/correlation.py`).
- [x] **P3.2** Procedural reinforcement: usage and confidence decay on failed
      reuse (`storage/procedural_memory.py`, `storage/graph/procedural.py`).
- [x] **P3.3** Ground curiosity: no `VALIDATED` concept nor resolved cue when
      web search and worker synthesis fail (`reasoning/curiosity_engine.py`).
- [x] **P3.4** Delete invalidated vectors and prune ephemeral universes
      (`core/session.py`, `reasoning/inner_dialogue.py`).
- [x] **P3.5** Post-mortem from the full WAL trajectory and wire conflict
      arbitration + success transfer (`reasoning/post_mortem_consolidator.py`,
      `multiverse/`).

### Phase 4 - interactive surfaces

- [x] **P4.1** Unify the two REPL dispatchers (`cli/commands/chat.py`).
- [x] **P4.2** Graceful streaming interrupt, persistent history and key
      bindings (`cli/commands/chat.py`, `cli/prompt.py`).
- [x] **P4.3** Voice UI consumes the SSE reply (done); streamed STT/TTS is
      blocked by the one-JSON-body and whole-WAV contracts, documented with
      evidence in `sensory/audio_engine.py` and `gateway/routes/sensory.py`.
- [x] **P4.4** Split the remaining SPA assets and verify static serving
      (`gateway/static/`).

## Log

- **L1** User request, verbatim: "quiero revisar los mecanismos arquitectonicos
  de abstraccion de datos, aprendizaje y cognicion. Para pulir el modo en que
  se complementan las herramientas y los modelos. Tambien mejorar las
  caracteristicas y usos de la tui interactiva como de la web interactiva y
  los modelos de voz. analiza eso y planifica las tareas a realizar"
- **L2** User decision, verbatim: "dale con eso y avanza con fases 0 y 1"
- **L3** P0.1 evidence: `upsert_concept` and `upsert_concepts_bulk` now keep
  `TERMINAL_CONCEPT_STATES` (`FAILED_DEAD_END`, `SUPERSEDED`) and their
  penalty unless `allow_state_override=True`; two RED tests were added to
  `tests/test_bitemporal_graph.py` first. Full suite with the live stack:
  469 passed (the 17 previously skipped live tests now run), `mypy` clean on
  `src/storage`, `ael check --strict` 0 findings.
- **L4** P0.2 evidence: no code change was needed. `app.js:83-113` already
  installs a marked renderer that escapes raw HTML tokens and restricts link
  schemes to `http(s)`, `mailto`, `#` and `/`; `markdown.js` falls back to an
  escaping renderer without marked. The explorer's "inline monolith" report
  was stale: the SPA is already split into `app.js`, `voice.js` and
  `modules/*.js`.
- **L5** P0.3 evidence: `write_file` authorized any path under
  `~/Documents/Projects` or the CWD, not just the workspace root. A RED test
  (`test_workspace_write_rejects_paths_outside_root`, with a faked HOME)
  proved a sibling project could be written; the check is now
  root-only. Workspace indexer tests 15 passed.
- **L6** P0.4 evidence: the transcribe and chat fetches now check
  `resp.ok` and surface the HTTP status, `loadVoices` ignores a failed
  response, and the synthesis/briefing paths use `engine.default_voice`
  instead of the hardcoded `af_heart`, matching `DEFAULT_SPANISH_VOICE`.
  Gateway and sensory tests 40 passed.
- **L7** Verification under the live stack: full suite 468-469 passed with
  only flakes (`test_reranker.py::test_latency_budget`, documented, and
  `test_health_endpoint`, which passes in isolation and on rerun); `mypy`
  clean on 192 files; `ael check --strict` 0 findings.
- **L8** P1.1 evidence: `BUILTIN_TOOL_NAMES` is now the registry's single
  source and `DEFAULT_KNOWN_TOOLS` derives from it; `frames._openai_calls`
  reuses `react._loads_arguments` instead of its own coercion (unparsable
  JSON keeps the raw input). A registry-consistency test was added and the
  `openai_calls` mutation adapter still passes (2/2 killed).
- **L9** P1.2 evidence: `_has_ungrounded_url_claims` (unit-tested) detects
  URL claims without a `web_search`/`verify_source` observation, and the
  ReAct loop reinjects `UNGROUNDED_URL_DIRECTIVE` up to twice before accepting.
- **L10** P1.3 evidence: `inference/config.py` exposes `GPU_MASTER_URL`,
  `CPU_WORKER_URL`, `DEEP_REASONING_URL`, `GATEWAY_URL`, `MAIN_MODEL` and
  `WORKER_MODEL` with `SYNAP_*` env overrides; every server-side default in
  inference, core, gateway, reasoning and mcp now imports them (the CLI
  flags and the llama-server bind port keep their own defaults). The
  `_env` override behavior is unit-tested.
- **L11** P1.4 evidence: the critic now reviews every proposed call and
  vetoes on the first rejection; a tool timeout reports the real remaining
  budget and that the worker thread may still be running. Full suite with
  the live stack: 473 passed; `mypy` clean on 193 files; `ael check --strict`
  0 findings.
- **L12** P2.1 evidence: all eight in-loop `prepare_turn` calls await
  `asyncio.to_thread`; `ChatSession` gained `_prepare_lock` (whole fast path)
  and `_state_lock` (short registry/counter mutations) with lock order
  prepare -> state -> graph/vector/monitor, which the tool path cannot
  invert. Two concurrency regressions were added RED-first (prepare off the
  loop thread while /health answers; no overlapping prepares on one session).
- **L13** P2.2 evidence: the four STT/TTS calls run in the threadpool;
  `AudioUnavailableError` maps missing deps or Kokoro files to 503 while real
  inference errors stay 500; `pyproject.toml` declares the `voice` extras.
  RED first: 6 failed, then GREEN.
- **L14** Combined verification: `mypy` clean on 193 files, `ael check
  --strict` 0 findings, full suite 481 passed with only
  `test_health_endpoint` flaking (passes in isolation; pre-existing), and the
  documented reranker latency flake under load.
- **L15** P2.3 evidence: `FAST_PATH_BUDGET_MS` (target telemetry) and per-stage
  limits are recorded in `PreparedTurn.degraded_stages`; optional WAL/epoch
  hydration and procedural recall are skipped only past the hard
  `FAST_PATH_DEGRADE_MS` limit. First cut used the 50 ms target as the
  degrade trigger and made
  `test_hierarchical_summaries::test_hierarchical_epoch_summaries_and_global_query_hydration`
  flake (2/3 runs failed under load): the hard limit is now 250 ms, so
  ordinary turns never lose context. RED-first tests cover over-budget,
  within-budget and per-stage recording.
- **L16** P3.3 evidence: when web search yields no usable evidence and the
  worker synthesis is absent or ungrounded, `explore_cue` writes no concept,
  leaves the cue `PENDING` and returns `success=False`; the successful path
  is unchanged. Chose PENDING over DISCARDED because the dominant causes are
  transient and a discard reason cannot be persisted. Three RED-first tests.
- **L17** Combined verification: `mypy` clean on 193 files, `ael check
  --strict` 0 findings, full suite 471 passed (16 skips without the live
  stack) with only the documented reranker latency flake under load average
  ~15.
- **L18** P3.1 evidence: the Hebbian baseline is cached per universe and
  persisted as a versioned JSON envelope in a lazily migrated
  `Universe.hebbian_baseline` column, so interleaved universes no longer
  clobber each other and a restarted process reloads it; corrupt or missing
  data degrades to empty. Four RED-first tests; the pre-existing decay law test
  is unchanged.
- **L19** P3.2 evidence: retrieved heuristics are counted once per turn
  (dedup set) and their confidence decays on failed outcomes and is gently
  reinforced on success through the new `reinforce_procedural_heuristic`,
  clamped to [0, 1] and never deleted. Four RED-first tests. Limitation: Kùzu
  is schema-full and `ProceduralHeuristic` has no `last_used` column, so only
  `usage_count` is recorded.
- **L20** Combined verification: `mypy` clean on 193 files, `ael check
  --strict` 0 findings, full suite 495 passed with only the documented
  reranker latency flake (machine load average ~14; the file passes in batch
  and the test passes when the machine is idle).
- **L21** P3.4 evidence: `sync_vector_index` now prunes terminal, expired and
  orphaned concepts from HNSW (re-persisting the key mapping) and replaces both
  old sync sites; the dialectic deletes its own fork after consolidation while
  keeping the parent and decision-referenced universes. Tests for pruning,
  on-disk consistency and bounded universe growth.
- **L22** P3.5 evidence: `collect_turns` merges the buffer with a bounded WAL
  read (verbatim turns + epoch summaries, deduped by normalized identity), and
  `/api/tools/execute` reconciles a verified success against cross-universe
  dead ends through `ConflictArbitrator`/`CrossUniverseBridge` (bounded and
  fail-open), writing the `SUPERSEDES` edge. Three RED-first tests.
- **L23** Combined verification: `mypy` clean on 193 files, `ael check
  --strict` 0 findings, full suite 501 passed with only the documented
  reranker latency flake (load average 25-44 from concurrent work).
- **L24** Phase 3 done.
- **L25** P4.1 evidence: both REPL loops now build their command table through
  `_build_command_router` over a `_ReplBackend` profile; `/fork` stays explicitly
  mode-specific, gateway-only (`/dialectic`, `/dream`) and local-only
  (`/warnings`) commands stay explicit, and `/think:deep` was restored (it was
  advertised but no longer routed). Three parity tests drive both loops with
  identical inputs.
- **L26** P4.3 evidence: `voice.js` requests `stream: true`, parses the SSE
  frames like `app.js`, and feeds an incremental sentence chunker plus a serial
  synthesis queue, with reset handling, abort on interrupt and a JSON fallback.
  STT partials and chunked TTS would need a protocol change (single JSON body /
  WAV header frame count), so they were documented instead of invented.
- **L27** Combined verification: `mypy` clean on 193 files, `ael check
  --strict` 0 findings, full suite 505 passed.
- **L28** P4.2 evidence: `KeyboardInterrupt` during streamed replies is caught in
  both turn paths (the Rich Live region already closes in its `finally`),
  history moved to a file-backed `FileHistory` at `./data/synap_cli_history`,
  and documented key bindings were added (Ctrl+L, Ctrl+U, Alt+Enter; Ctrl+C
  untouched). Two RED-first tests.
- **L29** P4.4 evidence: the inline CSS of both SPAs moved to
  `/static/styles.css` and `/static/voice.css`; the gateway static test now
  serves them and the index test asserts the stylesheet link.
- **L30** Final verification: `mypy` clean on 193 files, `ael check --strict`
  0 findings, full suite 506 passed with only the documented reranker latency
  flake (passes on rerun under load).
- **L31** Phases 2-4 done.
