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
- [ ] **P0.2** Sanitize markdown rendering in `gateway/static/index.html`.
- [ ] **P0.3** Path containment for `workspace_write` (`mcp/tools/workspace.py`,
      `mcp/guardrails.py`).
- [ ] **P0.4** Voice UI error handling and one default voice
      (`gateway/static/voice.html`, `sensory/audio_engine.py`,
      `gateway/routes/sensory.py`).

### Phase 1 - tools/models complementarity

- [ ] **P1.1** Derive `DEFAULT_KNOWN_TOOLS` from the registry and remove the
      duplicated `_openai_calls` coercion.
- [ ] **P1.2** Require grounding for URL claims in the final answer.
- [ ] **P1.3** Centralize endpoint/model configuration with env overrides.
- [ ] **P1.4** Review every proposed call; correct tool-timeout semantics.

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
