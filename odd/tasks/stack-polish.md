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
