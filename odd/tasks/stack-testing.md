# Stack testing and delivery batch

Objective: deepen verification of the modularization branch
`feature/ael-mutantqa-adoption` and close its delivery, in order.
Runner: `.venv/bin/python -m pytest tests --ignore=tests/stress` plus
`mypy --strict`, `ael check --strict`.

## Specs

- **S1** Every executed check reports its observed result, including
  failures, skips and environment-dependent blockers.
- **S2** No behavior change is introduced by this batch; adapters and
  scripts are added, code is only fixed if a check exposes a defect.
- **S3** Anything that needs a live model/server is either run when an
  endpoint answers or marked blocked with the exact missing prerequisite.

## Tasks

- [x] **T1 Mutation testing of the extracted pure logic**
  - [x] T1.1 Confirmed the hunt.py contract (`--search anneal --budget 300`).
  - [x] T1.2 `tests/mutation/adapters/workspace_prefilter.py` for
    `_prefilter_candidates`.
  - [x] T1.3 23 mutants: 21 killed (9 by hand-written tests, 12 by searched
    inputs), 2 proven equivalent (`m011`/`m012`, a uniform score offset
    cannot change the ordering). Exit 0.
  - [x] T1.4 `tests/mutation/adapters/goal_domain_profile.py` for
    `detect_domain_profile`: 3/3 killed. The verification logic is a mixin
    method and hunt.py only mutates top-level functions, so it stays covered
    by `tests/test_goal_orchestrator.py` instead.
  - [x] T1.5 Committed with this document.
- [x] **T2 Stress battery**
  - [x] T2.1 `tests/stress/` holds scripts, not pytest tests: 3 offline
    (`test_concurrent_workers`, `test_prefix_cache_latency`,
    `test_vram_saturation`), 11 needing live llama-server/gateway endpoints.
  - [x] T2.2 Offline runs: concurrent workers 430.7 q/s, P95 19.90 ms (gate
    < 25 ms) PASS; prefix cache speedup 41.03x, warm TTFT gate passed; VRAM
    saturation safe limit 15155 MB, Q4 fits, FP16 overflows.
  - [x] T2.3 Blocked with evidence: no Synap gateway or llama-server answers
    on 127.0.0.1:8000/8081/8082 (`/health` unreachable), so the live
    benchmarks cannot run in this environment.
- [x] **T3 Quality evaluations**
  - [x] T3.1 Both `tests/quality/` scripts are live-model evaluations
    (hallucination rate, retrieval precision) driven by the same gateway.
  - [x] T3.2 Re-run with the live stack (`synap start all`): hallucination
    eval PASS (2 cases, 0 violations, rate 0.0 vs max 0.02); retrieval
    precision PASS (precision 0.67, recall 1.0, 0 dead-end leaks).
- [x] **T4 Delivery**
  - [x] T4.1 Final gate: 393 passed, 17 skipped, 76.62% coverage; `mypy`
    clean on 179 files; `ael check --strict` 0 findings.
  - [x] T4.2 Pushed `feature/ael-mutantqa-adoption` (91f9bdc).
  - [x] T4.3 Opened the pull request against `main`.
  - [x] T4.4 https://github.com/cmarin78/light-reasoning/pull/1

## Log

- **L1** User request, verbatim: "prepara una serie de tareas y subtareas para
  los 4 puntos y ve ejecutandolas en orden"

- **L2** The stack was started by the user (`synap start all`): gateway 8000,
  GPU master 8081 and CPU worker 8082 answer `/health`.
- **L3** Live 5-turn conversation stress: 32.93 tok/s, TTFT 5378 ms, prefix
  cache hit 100%, 1277 concepts, 74 episodic events, needle recall 1/4.
- **L4** 5-turn coherence stress: prefix-cache invariance, 32k budget,
  needle recall 6/6, anti-hallucination trap and dead-end precision all PASS.
- **L5** `test_live_repo_audit.py` launched against the live stack; its result
  is reported when it finishes.
- **L6** Post-PR local re-verification (GitHub CI could not provision runners:
  `runner_id` 0, no steps, so it is an infrastructure failure, not a code one):
  `pytest` 411 passed at 76.67% coverage, `mypy` clean on 179 files,
  `ael check --strict` 0 findings. The live battery exposed one false dead-end
  warning on an unrelated query; fixed in `4e9a993` (zero-penalty dead ends stay
  informational unless explicitly named) with its unit check.
- **L7** Root cause behind L6: `inner_dialogue` wrote dead ends directly as
  zero-penalty concepts with 50-char names and a generic rationale. It now goes
  through `record_dead_end` (full text, validated rationale, penalty 1.0), and
  `tests/test_inner_dialogue.py` pins the new contract. Full suite after it:
  all green except the load-flaky `test_reranker.py::test_latency_budget`, which
  passes alone in 0.12 s while the live stack saturates the CPU.
- **L8** T13: both REPL loops now share one `SlashCommandRouter`; each
  registers its own commands explicitly. The drift is pinned by tests:
  gateway-only `/dialectic` and `/dream`, local-only `/warnings`. 11 new tests
  in `tests/test_cli_command_router.py`; the full suite is 422 passed, `mypy`
  clean and `ael check --strict` with 0 findings.
- **L9** T3: `storage.ports.GraphStore` now declares the graph surface the
  cognitive consumers use, and the multiverse, the extraction pipeline, the
  session and the reasoning engines depend on that port instead of the concrete
  `KuzuGraphEngine`. The Kùzu adapter still satisfies it structurally (anchored
  by `self.graph: GraphStore = KuzuGraphEngine(...)`), and
  `tests/test_storage_ports.py` fails if the protocol gains a member the
  adapter lacks. Suite: 423 passed, 77.67% coverage, `mypy` clean, `ael` 0
  findings.
- **L10** T4: `ChatSession` no longer owns the retrieval machinery.
  `retrieval.stack.RetrievalStack` owns the embedder, the HNSW vector index,
  the reranker and the context assembler, plus the index persistence and the
  ranking (`retrieve`, `rerank_concepts`, `rerank_turns`, `reindex_concepts`,
  `sync_index`); the session delegates and keeps the cognitive pipeline.
  `tests/test_retrieval_stack.py` covers indexing, embedder-space persistence,
  retrieval merge/filter, sync and turn reranking. 428 tests: 427 passed; the
  load-flaky reranker latency test failed under CPU saturation and passes
  alone in 0.11 s. Coverage 77.80%, `mypy` clean, `ael` 0 findings, and the
  live cognitive battery passes against a restarted gateway.
- **L11** T5: `pipeline.unit_of_work.MemoryUnitOfWork` groups the three stores
  of a batch. The WAL is the durable intent log written first; the graph writes
  commit in one Kùzu transaction (now reentrant, and reads inside it go through
  the write connection because Kùzu only exposes uncommitted writes to the
  owning connection); the vector index is staged and applied after the commit
  because it is a derived index. The worker uses the unit, embeds ingested
  concepts into the index, and drops its id caches after a failed batch. Tests:
  6 for the unit plus 2 worker-level (vector indexing, partial-batch rollback
  with the WAL retained). 436 tests: 434 passed; the two load-sensitive latency
  checks (gateway health < 50 ms, reranker) pass alone in 0.03 s and 0.12 s.
  `mypy` clean, `ael` 0 findings.
- **L12** T6: `UserLearningEngine.consolidate_directives` merges the durable
  UserIdentity directive list with the `user_correction` heuristics of the
  procedural memory (case-insensitive dedupe), and the prompt injection uses
  it. A directive survives the loss of either store, and repeated corrections
  consolidate to one. 4 new tests in `tests/test_user_learning_and_identity.py`;
  440 tests: 439 passed, the live gateway health latency check (load-sensitive)
  passes alone in 0.11 s. Coverage 78.16%, `mypy` clean, `ael` 0 findings.
- **L13** T7: `storage.graph.penalty` is now the single route of dead-end
  penalties. Every writer (`record_dead_end`, cross-universe propagation)
  reinforces monotonically inside one bounded range, the activation walk
  subtracts `suppression(penalty)`, and the Hebbian decay clamps its synaptic
  weights with the same `clamp` helper. `DEAD_END_GAMMA` has one definition.
  5 tests in `tests/test_penalty_ledger.py`; 445 passed, 78.22% coverage,
  `mypy` clean, `ael` 0 findings.
- **L14** T8: periodic post-mortem consolidation during long sessions.
  Evidence: Zone 3 holds 17,664 tokens, the eviction monitor already exposes
  `evicted_turns`, and the consolidator reads the active buffer, so a batch of
  evictions means its lessons can be stored early. `PeriodicConsolidation`
  (default: every 16 evictions) owns the trigger; the session schedules a
  deterministic-only run (`synthesize=False`) in the extraction pool after each
  eviction batch, serialized so runs never overlap. The close-time run keeps
  the CPU synthesis. 4 tests (interval, disable, scheduling, no synthesis).
  449 tests: 448 passed; the load-flaky reranker latency check passes alone in
  0.11 s. Coverage 78.31%, `mypy` clean, `ael` 0 findings.
- **L15** T9: an embedding-only dead-end hit is now grounded before it warns.
  `get_transferable_warnings` tracks the seed candidates apart from the
  trigger-bridged neighbours and accepts a direct hit only when it is
  explicitly named, reached through a trigger concept, or shares a content
  token/stem with the dead end's name, summary or rationale. The same lexical
  gate already protects procedural experience retrieval. RED verified by
  disabling the gate (the calculus query then warns). 450 passed, 78.33%
  coverage, `mypy` clean, `ael` 0 findings; the live cognitive battery passes
  against a restarted gateway.
- **L16** T10: prefix-cache audit. The tool catalogue was injected immediately
  after `<|im_start|>system`, ahead of Zone 1: a change of tool set invalidated
  the whole KV prefix even though Zone 1 itself was byte-identical. It now
  closes the system section, so the longest common prefix keeps Zones 1-3.
  `test_tool_catalog_does_not_shift_the_prefix` hashes Zone 1 and asserts that
  the common prefix of two different tool sets contains Zones 1, 2 and 3; RED
  was verified by restoring the old injection ("Zone 1 must survive inside the
  shared KV prefix"). 451 tests: 449 passed; the two live latency checks are
  load-sensitive (the health one is auto-skipped when the gateway misses the
  probe timeout) and the reranker check passes alone in 0.11 s. `mypy` clean,
  `ael` 0 findings.
- **L17** T11: `MCPRegistry.select_tools(intent)` bounds the per-turn
  catalogue. Every built-in tool declares capability tags,
  `detect_capabilities` maps Spanish/English wording (accent-free) to them,
  matches are scored deterministically (ties keep registration order), and a
  turn with no recognizable intent gets the core set
  (`web_search`, `workspace_query`, `record_dead_end`). The gateway chat route
  uses it; an explicit `request.tools` still wins. 7 tests in
  `tests/test_tool_selection.py`; 458 passed, 78.38% coverage, `mypy` clean,
  `ael` 0 findings; the live cognitive battery passes after a gateway restart.
- **L18** T12: the gateway `/api/cluster/status` now reports a `routing`
  section: the weighted-fair-queueing policy, the GPU/CPU weights and shares
  (38 vs 10 tok/s over 4 CPU slots: 48.7% / 51.3%), the live prefix-cache hit
  rate (0.773 on the running stack) and the recent per-turn dispatch decisions
  recorded by a process-wide `RoutingLedger` (each `ThroughputDispatcher.acquire`
  appends one). `probe_prefix_cache` takes a timeout so a status probe never
  blocks. 4 unit tests plus 1 gateway endpoint test; 463 passed, 78.45%
  coverage, `mypy` clean, `ael` 0 findings.
- **L19** T14 (slice): the inline scripts of the web UIs moved to
  `static/app.js` (2,572 lines) and `static/voice.js` (758 lines), referenced
  with plain `<script src>` so execution order and semantics stay identical.
  index.html shrank from 3,843 to 1,270 lines and voice.html from 1,260 to 501.
  The extraction is lossless (SHA-256 of the moved body equals the asset),
  `node --check` accepts both, and the gateway tests assert the assets are
  served with the endpoint wiring. The full ES-module split remains pending.
  463 tests: 462 passed; the reranker latency check is timing-sensitive under
  the live stack and unrelated to this change.
- **L20** T15: the voice path no longer hardcodes Spanish or truncates speech.
  `resolve_transcription_language` makes the request the only owner of the
  Whisper hint (missing/empty/auto -> detect), `resolve_voice` prefers the
  requested voice then the configured default (`SYNAP_TTS_VOICE`, reported by
  `/api/audio/voices`), and `split_speech_chunks` cuts the answer at sentence
  boundaries for sequential synthesis. voice.js sends the persisted/browser
  language, speaks chunk by chunk instead of `slice(0, 500)`, and persists the
  selected voice in localStorage. Tests: 4 pure-function checks plus the
  endpoint roundtrip without a language hint. 467 tests: 466 passed; the
  reranker latency check stays timing-sensitive under the live stack.
  Coverage 78.51%, `mypy` clean, `ael` 0 findings. The full ES-module split of
  app.js/voice.js is still pending: it changes script semantics and cannot be
  safely verified without the interactive UI.
- **L21** T14 (module split, first increments): `static/modules/speech.js`
  (speech text utilities) and `static/modules/markdown.js` (markdown rendering
  with math masking) now carry explicit ES exports; `voice.js` and `app.js`
  import them and both pages load them with `type="module"`. Verified without a
  browser: `scripts/frontend_dom_smoke.mjs` installs a DOM stub and imports each
  entry as a module, asserting no ReferenceError/TypeError (`OK app.js`,
  `OK voice.js`), plus `node --check` on every file. 467 tests: 465 passed; the
  two failures are the load-sensitive live latency checks (gateway health and
  the reranker budget), which pass when the machine is idle. `mypy` clean,
  `ael` 0 findings. Remaining: more modules out of the two entry scripts.
- **L22** T14 (next increment): `static/modules/threads.js` owns thread
  persistence and normalization (`int`, `isThread`, `normalizeMessage`,
  `loadStoredThreads`, `saveStoredThreads`, `threadTitle`, `STORAGE_KEY`,
  `TITLE_LIMIT`); app.js keeps only the state-bound `loadThreads`/`saveThreads`
  wrappers. Verified with `node --check` and the DOM-stub harness
  (`OK app.js`, `OK voice.js`) plus the gateway asset tests. 467 tests:
  466 passed; the reranker latency check is load-sensitive. `mypy` clean,
  `ael` 0 findings.
- **L23** T14 (next increment): `modules/threads.js` also owns the thread sync
  helpers (`fetchThread(threadId, universeId)`, `syncThreadToServer`,
  `deleteThreadOnServer`) and `groupThreads(threads)`; app.js keeps no thread
  storage or sync code, only its call sites. Verified with `node --check` and
  the DOM-stub harness on both entries. 467 tests: 466 passed (the reranker
  latency check is load-sensitive); `mypy` clean, `ael` 0 findings.
- **L24** T14 (next increment): `modules/rendering.js` owns `renderMath(root)`
  and `enhanceCodeBlocks(root)`; app.js imports them. The gateway asset test
  now covers every extracted module (markdown, rendering, speech, threads).
  Verified with `node --check` and the DOM-stub harness on both entries.
  467 tests: 466 passed; the live gateway health latency check is
  load-sensitive. `mypy` clean, `ael` 0 findings.
- **L25** T14 (next increment): `modules/display.js` owns the display
  formatting (`TOOL_ICONS`, `toolIcon`, `formatBytes`, `highlightText`; it
  imports `escapeHtml` from markdown.js). The gateway asset test covers it.
  Verified with `node --check` and the DOM-stub harness on both entries.
  467 tests: 466 passed; the reranker latency check is load-sensitive.
  `mypy` clean, `ael` 0 findings.
- **L26** T14 (next increment): `modules/streaming.js` owns `detectLoop`;
  app.js imports it and the gateway asset test covers it. Verified with
  `node --check`, inline Node assertions on the moved function (empty, short
  and normal text false; repeated lines and a periodic tail true) and the
  DOM-stub harness on both entries. 467 passed, `mypy` clean, `ael` 0 findings.
- **L27** T14 (next increment): `modules/attachments.js` owns the attachment
  lifecycle through a `createAttachmentController({state, el, escapeHtml,
  formatBytes, autoGrow})` factory (chip rendering, upload, quick OCR); app.js
  only instantiates it, wires its listeners and calls
  `renderAttachmentPreview()` after sending. This is the first extraction that
  needed explicit dependency injection instead of a pure function. Verified
  with `node --check` and the DOM-stub harness on both entries. 467 tests:
  466 passed (the reranker latency check is load-sensitive). `mypy` clean,
  `ael` 0 findings.
- **L28** T14 (next increment): `modules/emerging.js` owns
  `extractEmergingData` (the links and code blocks of a reply); voice.js
  imports it. Verified with `node --check`, inline Node assertions (markdown
  link, bare-URL dedupe, code-block language/content, full text) and the
  DOM-stub harness on both entries. 467 passed, `mypy` clean, `ael` 0 findings.
- **L29** T14 (next increment): `modules/emerging.js` also exports
  `createEmergingCardsRenderer({emergingBody, emergingCards, escapeHtml})`,
  which owns the card rendering and the copy buttons; voice.js instantiates it
  and keeps the call site. Verified with `node --check`, an inline Node
  assertion under a minimal document stub (two cards appended and the panel
  shown; an empty payload hides it) and the DOM-stub harness on both entries.
  467 passed, `mypy` clean, `ael` 0 findings.
- **L30** T14 (next increment): `modules/clipboard.js` owns `copyToClipboard`
  and its private `fallbackCopy`; app.js imports it. Verified with
  `node --check`, an inline Node assertion under a document stub (fallback
  writes the text, runs `execCommand("copy")` and marks the button) and the
  DOM-stub harness on both entries. 467 tests: 466 passed (the reranker
  latency check is load-sensitive). `mypy` clean, `ael` 0 findings.
- **L31** T14 (next increment): `modules/message-meta.js` owns
  `renderDeadEnds(container, warnings)` and
  `renderTelemetry(container, meta, universeId)` (the universe is now a
  parameter, not global state); app.js imports them. Verified with
  `node --check`, an inline Node assertion under a document stub (telemetry
  appended, empty dead ends a no-op, a dead-end panel inserted) and the
  DOM-stub harness on both entries. 467 tests: 465 passed; the two live
  latency checks (gateway health, reranker) are load-sensitive. `mypy` clean,
  `ael` 0 findings.
- **L32** T14 (next increment): `modules/slash-menu.js` owns the command
  catalogue and a `createSlashMenu({menu, prompt, commands, escapeHtml,
  autoGrow})` controller (`update`, `move`, `select`, `visible`, `count`,
  `hide`). app.js instantiates it and the keydown handler no longer touches the
  menu's internal index. Verified with `node --check`, inline Node assertions
  (filtering, cycling, selection fills the template and hides the menu and runs
  autoGrow, plain text hides it) and the DOM-stub harness on both entries.
  467 tests: 466 passed (the reranker latency check is load-sensitive).
  `mypy` clean, `ael` 0 findings.
- **L33** T14 (next increment): `modules/status.js` owns the gateway status
  pills (`refreshHealth`, `refreshUniverses`, `refreshStats`) behind
  `createStatusRefresher({el, renderUniverses})`; app.js only instantiates it
  and forwards the boot and interval calls. The gateway asset test covers it.
  Verified with `node --check`, inline Node assertions under a fetch stub
  (online/offline pill, model name, universe list, stat counters) and the
  DOM-stub harness on both entries. 467 tests: 466 passed; the live gateway
  health latency check is load-sensitive. `mypy` clean, `ael` 0 findings.
- **L34** T14 (next increment): `modules/command-cards.js` owns the
  slash-command result cards (`showClusterStatus`, `showGraphStats`,
  `showHelpCard`) behind `createCommandCards({marked, saveThreads,
  slashCommands})`; app.js only instantiates it and dispatches. The gateway
  asset test covers it. Verified with `node --check`, inline Node assertions
  (help card renders and persists; graph stats renders with a fetch stub and
  persists) and the DOM-stub harness on both entries. 467 tests: 466 passed
  (the reranker latency check is load-sensitive). `mypy` clean, `ael` 0
  findings.
- **L35** T14 (next increment): `modules/stream-view.js` owns the stream
  viewport (`isNearBottom`, `scrollToBottom`, `scheduleRender`) behind
  `createStreamView({state, stream, renderMath, enhanceCodeBlocks})`; app.js
  passes the element and the renderers explicitly. The gateway asset test
  covers it. Verified with `node --check`, inline Node assertions (near/far
  detection, no scroll when far, forced scroll, coalesced render calling both
  renderers and clearing the frame) and the DOM-stub harness on both entries.
  467 tests: 466 passed; the live gateway health latency check is
  load-sensitive. `mypy` clean, `ael` 0 findings.
- **L36** T14 (next increment): `modules/universe-list.js` owns the universe
  switcher list behind `createUniverseList({el, state, setUniverse,
  toggleSidebar})`; the status refresher receives
  `universeList.renderUniverses`. The gateway asset test covers it. Verified
  with `node --check`, inline Node assertions (list cleared, buttons appended,
  the active universe is re-tagged silently, a click switches and closes the
  sidebar on a narrow viewport, an unknown active universe falls back to the
  first) and the DOM-stub harness on both entries. 467 passed, `mypy` clean,
  `ael` 0 findings.
- **L37** T14 (next increment, the biggest so far): `modules/thread-list.js`
  owns the thread list rendering behind `createThreadList({el, state,
  escapeHtml, highlightText, groupThreads, searchThreads, selectThread,
  deleteThread})` (161 lines); app.js keeps the instantiation and the call
  sites. The gateway asset test covers it. Verified with `node --check`,
  inline Node assertions (list cleared, empty-state message, search branch
  with its count and empty message, clear-button visibility) and the DOM-stub
  harness on both entries. 467 tests: 466 passed (the reranker latency check
  is load-sensitive). `mypy` clean, `ael` 0 findings.
- **L38** T14 (next increment): `modules/voice-settings.js` owns the persisted
  voice/language preferences (`VOICE_KEY`, `LANGUAGE_KEY`, `speechLanguage`,
  `loadSelectedVoice`, `saveSelectedVoice`); voice.js imports them and reuses
  the markdown module's `escapeHtml` instead of its own copy. The gateway asset
  test covers the module. Verified with `node --check`, inline Node assertions
  (stored language wins, browser fallback, voice round-trip) and the DOM-stub
  harness - which caught a real ReferenceError (`escapeHtml` was still passed
  to the emerging cards renderer) that `node --check` could not see.
  467 passed, `mypy` clean, `ael` 0 findings.
- **L39** T14 (next increment): `modules/orb-renderer.js` owns the canvas orb
  drawing (`createOrbRenderer({canvas, getState, getAnalyser, isContinuous,
  onVolume})`); the VAD state machine stays in voice.js as
  `handleVoiceActivity(volume)`, which the renderer calls with the measured
  volume. voice.js lost its canvas context, audio buffer and phase. The gateway
  asset test covers it. Verified with `node --check`, inline Node assertions
  under a recording canvas-context proxy and a frame stub (clears the canvas,
  reads the analyser, forwards the volume only while listening/speaking and
  continuous) and the DOM-stub harness on both entries. 467 passed, `mypy`
  clean, `ael` 0 findings.
- **L40** T14 (next increment): `refreshClusterStatus` joined the status
  module (`createStatusRefresher` now returns it too), so all gateway status
  polling lives in one place; app.js keeps the interval wiring. Verified with
  `node --check`, an inline Node assertion under a fetch stub (offline GPU dot,
  busy and idle CPU dots) and the DOM-stub harness on both entries. 467 passed,
  `mypy` clean, `ael` 0 findings.
- **L41** T14 (next increment): `modules/composer.js` owns the composer state
  (`createComposer({state, el})` returning `autoGrow` and `setStreaming`, with
  the send/stop icons); app.js passes it to the slash menu and the attachment
  controller too. The gateway asset test covers it. Verified with
  `node --check`, inline Node assertions (input height capped at 210px,
  streaming pill and stop icon, original icon restored) and the DOM-stub
  harness - which caught a bare `autoGrow` reference that `node --check` cannot
  see; it was fixed before committing. 467 passed, `mypy` clean, `ael` 0
  findings.
- **L42** T14 (next increment): `modules/tool-render.js` owns
  `renderToolCall(container, payload)` and `updateToolCall(block, payload)`
  (58 lines), importing `toolIcon` from the display module; app.js imports
  them. The gateway asset test covers it. Verified with `node --check`, inline
  Node assertions under an element stub (block class/dataset/container wiring;
  status, duration and output updates) and the DOM-stub harness on both
  entries. 467 passed, `mypy` clean, `ael` 0 findings.
- **L43** T14 (next increment): `modules/sse-frames.js` owns the SSE frame
  handling (`createFrameHandler({scheduleRender})` returning `handleFrame`),
  importing the markdown, dead-end and tool renderers; app.js instantiates it
  and keeps the call site. The gateway asset test covers it. Verified with
  `node --check`, inline Node assertions under a window/document stub ([DONE]
  and invalid JSON ignored, delta accumulation and reset, scheduled renders,
  telemetry and finish callbacks, tool_call_start wiring) and the DOM-stub
  harness on both entries. 467 passed, `mypy` clean, `ael` 0 findings. Note:
  the first move left a `streamView.scheduleRender` reference inside the
  module that `node --check` accepted; the behavioral assertion caught it.
- **L44** T14 (next increment): `modules/audio-session.js` owns the voice audio
  wiring (`createAudioSession({onRecordingReady, onError})` with
  `startRecording`, `stopRecording`, `attachPlayback`, `getAnalyser`),
  including the microphone stream, the recorder and the analyser; voice.js lost
  its audio context/mic/recorder/buffer globals, and the two duplicated
  analyser-wiring blocks for playback collapsed into `attachPlayback`.
  `processSpeechInput` now receives the recorded blob. The gateway asset test
  covers it (the tuple is sorted again). Verified with `node --check`, inline
  Node assertions under AudioContext/MediaRecorder/navigator stubs (record,
  blob delivery, track stop, playback rewire, denied mic reported) and the
  DOM-stub harness on both entries. 467 tests: 466 passed; the live gateway
  health latency check is load-sensitive. `mypy` clean, `ael` 0 findings.
- **L45** T14 (next increment, 105 lines): `modules/vision-scanner.js`
  owns the camera capture, the identify loop and the face registration
  (`createVisionScanner({video, badge, box, button})` exposing `getStream`,
  `getActiveUser`, `scan`, `toggleCamera`); voice.js keeps only the readers for
  the scene capture and the chat header. The gateway asset test covers it.
  Verified with `node --check`, inline Node assertions under
  navigator/document/fetch stubs (camera start/stop, badge states,
  recognized/unknown user, registration only with a name, success alert,
  interval cleared) and the DOM-stub harness on both entries. 467 tests:
  466 passed; the reranker latency check is load-sensitive. `mypy` clean,
  `ael` 0 findings.
- **L46** T14 (next increment): `loadVoices(select)` joined
  `modules/voice-settings.js` (it reads the persisted voice, the server
  default and builds the options); voice.js only keeps the call and the change
  listener. Verified with `node --check`, inline Node assertions (select
  cleared, options built, the persisted voice wins over the default) and the
  DOM-stub harness on both entries. 467 passed, `mypy` clean, `ael` 0 findings.
- **L47** T14 (next increment, 176 lines - the biggest): `modules/message-actions.js`
  owns `startEditingUserMessage`, `retryAssistantResponse` and
  `executeEditUserMessage` behind `createMessageActions({activeThread, el,
  renderConversation, saveThreads, state, streamAssistantTurn,
  syncThreadToServer})`; app.js keeps the instantiation and two call sites.
  The gateway asset test covers it. Verified with `node --check`, inline Node
  assertions (edit rewrites the thread, pushes the user and assistant turns,
  syncs state and persists, respects the streaming and index guards) and the
  DOM-stub harness on both entries. 467 passed, `mypy` clean, `ael` 0 findings.
  Note: the first factory missed `state`/`el` used inside the moved bodies;
  the smoke harness cannot see free variables in uncalled functions, so it was
  caught by reviewing the module before writing the assertion.
- **L48** T14 (next increment): `modules/presence-briefing.js` owns the
  proactive briefing (`createPresenceBriefing({button, caption, setState,
  getUser, audio, isContinuous, startListening})`, wiring its own button);
  voice.js passes its audio accessors and keeps nothing of the briefing body.
  The gateway asset test covers it. Verified with `node --check`, inline Node
  assertions under Audio/fetch/URL stubs (button wired, thinking -> speaking,
  audio played and attached, release on end -> idle, failure path shows the
  message and returns to idle) and the DOM-stub harness on both entries.
  467 tests: 466 passed; the reranker latency check is load-sensitive.
  `mypy` clean, `ael` 0 findings.
- **L49** T14 (next increment, 133 lines): `modules/message-node.js` owns the
  message bubble rendering (`createMessageNodeRenderer({activeThread,
  continueGeneration, messageActions, renderConversation, renderFinishNote,
  speakText, state})`) and the user/assistant avatar constants; app.js
  instantiates it and calls it from the conversation and streaming paths. The
  gateway asset test covers it. Verified with `node --check`, inline Node
  assertions under an element stub (a user node carries the user class with
  avatar and bubble, an assistant node the assistant class) and the DOM-stub
  harness on both entries. 467 tests: 466 passed; the reranker latency check is
  load-sensitive. `mypy` clean, `ael` 0 findings.
- **L50** T14 (next increment): `modules/voice-state.js` owns the voice state
  machine (`createVoiceState({statePill, stateLabel, ambientGlow, micToggleBtn,
  captionUser, captionSynap})` exposing `getState`/`setState`); voice.js reads
  through `getState()` everywhere, so the mutable state variable is gone from
  the entry. The gateway asset test covers it. Verified with `node --check`,
  inline Node assertions (initial idle, pill reset before each class, labels,
  captions, mic toggling) and the DOM-stub harness on both entries.
  467 passed, `mypy` clean, `ael` 0 findings.
- **L51** T14 (next increment): `modules/conversation.js` owns the conversation
  rendering (`createConversationRenderer({el, state, messageNodeRenderer,
  streamView})`); the two earlier factories receive a lazy
  `renderConversation` reference because they are instantiated before it. The
  DOM-stub harness now prints the failing stack (it located a wrongly cut
  `createComposer` line and a double-prefixed lambda). The gateway asset test
  covers the module. Verified with `node --check`, inline Node assertions
  (empty state shown, view cleared, one node per message, empty state hidden,
  one scroll) and the harness on both entries. 467 tests: 466 passed (the
  reranker latency check is load-sensitive). `mypy` clean, `ael` 0 findings.
- **L52** T14 (next increment): `modules/shell.js` owns `setUniverse` and
  `toggleSidebar` (plus the menu/scrim wiring) behind
  `createShellController({el, state, activeThread, saveThreads,
  syncThreadToServer, speakText, renderThreads})`; the universe list receives
  its methods. While moving it, a latent ReferenceError was fixed: the TTS
  branch read an undefined `assistant` and now speaks the last assistant
  message of the thread. Verified with `node --check`, inline Node assertions
  (re-tag and persist, silent mode, TTS only when enabled, sidebar open/close
  via the API and via the menu/scrim) and the DOM-stub harness on both
  entries. 467 tests: 466 passed; the reranker latency check is
  load-sensitive. `mypy` clean, `ael` 0 findings.
- **L53** T14 (next increment): `renderFinishNote` joined
  `modules/message-meta.js` (per-message UI state like the telemetry and
  dead-end renderers); app.js imports it and keeps its two call sites and the
  factory dependency. Verified with `node --check`, inline Node assertions
  (note appended with its class and label, no continue button without a
  callback, callback wired when present) and the DOM-stub harness on both
  entries. 467 tests: 466 passed; the reranker latency check is
  load-sensitive. `mypy` clean, `ael` 0 findings.
- **L54** T14 (next increment, 212 lines - the biggest): `modules/goal-stream.js`
  owns `streamGoalTurn` behind `createGoalStream({composer, marked,
  saveThreads, state, streamView})`; app.js instantiates it and forwards the
  goal command. The gateway asset test covers it. Verified with `node --check`,
  an inline Node assertion on the usage path (message rendered and persisted,
  no streaming touched) and the DOM-stub harness on both entries. 467 tests:
  466 passed; the reranker latency check is load-sensitive. `mypy` clean,
  `ael` 0 findings.
- **L55** T14 (next increment): `modules/speech-output.js` owns the browser TTS
  (`createSpeechOutput()` returning `speak(text, voice)` and `stop()`),
  including the markdown cleanup and the single-player reuse; app.js
  instantiates it at the top because the message and shell factories receive
  `speakText: speechOutput.speak`. The gateway asset test covers it. Verified
  with `node --check`, inline Node assertions under Audio/fetch/URL stubs
  (code fences stripped, text sent with lang es, one playback, blank text
  ignored) and the DOM-stub harness on both entries. 467 passed, `mypy` clean,
  `ael` 0 findings.
- **L56** T14 (next increment, 85 lines): `modules/turn-sender.js` owns `send`
  behind `createTurnSender({...})` with the command dispatch, thread
  bookkeeping and streaming; app.js instantiates it and forwards the four call
  sites. The behavioral assertion surfaced two real regressions left by earlier
  global renames inside `send`: `attachments.renderAttachmentPreview()` was
  called on the array (a TypeError on every turn) and
  `threadList.renderThreads()` / `commandCards.*` / `conversationRenderer.*`
  leaked into the function. Both fixed before committing; the factory receives
  `renderAttachmentPreview` explicitly. The gateway asset test covers the
  module. Verified with `node --check`, the inline Node assertion (no-op on
  empty and while streaming, /help dispatch without chat streaming,
  bookkeeping, menu hide, preview refresh, /clear re-render, a normal turn
  streams) and the DOM-stub harness on both entries. 467 tests: 466 passed;
  the reranker latency check is load-sensitive. `mypy` clean, `ael` 0 findings.
