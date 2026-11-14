# Synap Cognitive Gateway: Embedded Chat UI

Status: **implemented** — `src/gateway/` serves the OpenAI-compatible API
and the embedded single page application.

---

## 1. Surfaces

| Route | Purpose |
| --- | --- |
| `GET /` | The embedded ChatGPT-style SPA (`src/gateway/static/index.html`). |
| `GET /static/*` | Static assets of the SPA. |
| `GET /health` | Gateway status, active universes, target inference server. |
| `GET /api/universes` | Universes the gateway can serve. |
| `POST /api/universes` | Create a universe (`{"universe_id": "..."}`). |
| `POST /api/universes/{universe_id}/reset` | Clear the rolling buffer of a universe (new conversation). |
| `GET /api/threads` | Summaries of the persisted conversations. |
| `POST /api/threads` | Create or update a conversation (upsert). |
| `GET /api/threads/{thread_id}` | Full conversation with its messages and telemetry. |
| `DELETE /api/threads/{thread_id}` | Remove a conversation. |
| `GET /api/graph/stats` | Concept/edge/event/decision counters. |
| `GET /api/graph/dead-ends` | Recorded dead ends with their origin universe. |
| `POST /v1/chat/completions` | OpenAI chat completions (streaming and non-streaming). |
| `GET /v1/models` | Model catalogue. |

```bash
PYTHONPATH=src .venv/bin/python -m uvicorn gateway.server:create_app --factory \
    --host 127.0.0.1 --port 8000
```

## 2. The Single Page Application

`src/gateway/static/index.html` is self-contained: HTML, CSS and vanilla JS in
one document, no build step and no npm dependency. `marked` (Markdown) and
`highlight.js` (code highlighting, `github-dark`) are loaded from a CDN; when
the CDN is unreachable the SPA falls back to a built-in Markdown renderer, so
the interface stays fully functional offline.

* **Sidebar** — brand banner with the cognitive icon, a prominent **+ New Chat**
  button, the conversation history grouped by *Today / Yesterday / Previous*,
  the universe switcher (existing universes plus a create field), the gateway
  status pill and the graph counters. Collapses into an overlay below 860 px.
* **Conversation threads** — every chat is persisted in `localStorage` under
  `synap_chat_threads` as `{ id, universe_id, title, messages, created_at, updated_at }`
  with `messages: [{ role, content, telemetry }]`. The title is derived from the first
  user message (28 chars). Selecting a thread reloads its full history, including the
  per-message telemetry and finish notice; the hover delete button asks for confirmation
  and removes the thread.
* **Multi-universe** — the Universes drawer below the chat history is
  collapsible; switching the universe keeps the active conversation and
  re-tags it with the new universe, so a thread can continue under another
  universe. The active universe is shown in the top bar and as a tag on every
  thread.
* **Top bar** — active model (`synap-reasoning-engine`), the active universe
  badge and the connection state.
* **Message stream** — right-aligned user bubbles with a user avatar,
  left-aligned assistant bubbles with the Synap glyph, live Markdown
  rendering, syntax-highlighted code blocks with a *Copy Code* button,
  dead-end alert panels and the turn telemetry bar.
* **Input dock** — auto-expanding textarea, send button that turns into a
  stop button while streaming (`AbortController`), `Enter` to send and
  `Shift+Enter` for a newline.
* **Smart scroll lock** — the view follows the generation only while the user
  is already near the bottom; scrolling up to read earlier text is never
  interrupted.

### The autonomous ReAct (tool-calling) loop

`POST /v1/chat/completions` runs an iterative reason-and-act loop:

1. the model streams its answer;
2. a tool call is detected either in the inline Qwen/Llama dialect
   (`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`) or in the
   OpenAI standard `choices[].delta.tool_calls` array;
3. the gateway emits the telemetry frame
   `{"type": "tool_call_start", "tool": ..., "arguments": {...}}`;
4. the tool runs through `default_registry.execute(name, args, universe_id, session)`
   (the registry records the outcome in KùzuDB: a `Decision` for a success, a `FAILED_DEAD_END` for a failure);
5. the gateway emits `{"type": "tool_call_result", "tool": ..., "status": ..., "output": ..., "duration_ms": ...}`;
6. the observation is injected into the rolling buffer as a `TOOL` turn and
   the generation resumes so the model can synthesise the final answer from
   the evidence — at most **5** tool rounds per request.

Before a tool runs, the gateway emits a `delta.reset` frame so the client
drops the speculative text streamed before the call (the answer is
synthesised again from the observation). The reset is only emitted for
rounds that actually execute a tool: the safety round (`iteration ==
max_iterations`, where the tool catalogue is withheld) never resets the
client buffer, and when the model answers that round with a dead tool call
only, the gateway streams `SAFETY_VALVE_FALLBACK` and records it as the
`ASSISTANT` turn. The user never ends up with an empty answer bubble.

The tool catalogue is injected into the ChatML system section of the prompt
(the raw `/v1/completions` endpoint ignores the OpenAI `tools` field); the
block is constant for a given tool set, so the cached prefix stays stable.

### Tool visualizer

A tool call renders as a collapsible block above the answer:

* header: the tool icon (🔍 `web_search`, 💻 `host_cli`, 🐳 `docker_sandbox`),
  the tool name, the status (`running` / `success` / `error`) and the duration
  in milliseconds;
* body (collapsed by default): the input arguments and the structured output
  (`stdout` / `stderr` / snippets) as monospaced panels.

The final answer is rendered below the block, with the Markdown + KaTeX
pipeline and the telemetry bar.

### Thread persistence and dual-sync

The browser keeps the conversations in `localStorage` as an instant,
optimistic cache, while the gateway owns the authoritative copy under
`./data/threads/{id}.json` (atomic writes, identifiers validated against
`[A-Za-z0-9_-]{1,128}` so a thread can never escape the directory).

* On load the SPA fetches `/api/threads`, merges the remote conversations with
  the local ones and pulls the full records it does not know yet.
* On creation, update or deletion the change is pushed to
  `POST /api/threads` / `DELETE /api/threads/{id}` in the background.
* An empty conversation is a local scratch pad and is not pushed, so the
  shared store only holds real conversations.

The result is that a conversation survives a page reload, a cleared
`localStorage` and a different browser or device on the local network.

### CLI ↔ gateway fallback

KùzuDB takes an exclusive `fcntl` lock on the database, so a read-only CLI
command (`synap session list`, `synap graph stats`, `synap graph dead-ends`)
would fail with *Could not set lock on file* while `synap api` serves the same
database. The CLI therefore probes `http://127.0.0.1:8000/health` first and
queries `/api/universes`, `/api/graph/stats` and `/api/graph/dead-ends` over
HTTP when the gateway answers; only when no gateway is running does it open
the database directly.

### Pluggable embedder

`src/cli/chat_session.py` defines the `BaseEmbedder` protocol
(`embed(text) -> np.ndarray`). `LocalHashEmbedder` (384 dimensions, stopword
filtered) is the offline default; `FastEmbedder` loads the optional
`sentence-transformers` model lazily and raises an actionable error when the
dependency or the weights are missing. `build_embedder("local" | "fast")`
selects the implementation and `ChatSession(embedder=...)` injects it.

### Unbounded generation, loop guard and finish reasons

* **Unbounded generation** — the request field `max_tokens` accepts a
  negative budget (`-1`): the server then forwards it unchanged and the model
  stops on its end-of-sequence token instead of a token limit. The dock offers
  a length preset (`128`, `2048`, `8192`, **Unbounded**); the API clamps a
  positive budget to 32,768 tokens.
* **Repetition circuit breaker** — the browser watches the accumulated text
  with a sliding window: three consecutive identical sentences, or a
  32+ character fragment repeated three times, aborts the stream through the
  `AbortController` and renders the amber notice
  *⚠️ Loop detected: generation automatically stopped to prevent token burn.*
* **Finish reason** — the final SSE chunk carries `finish_reason` (`stop` or
  `length`) and the interface renders *✓ complete* for a clean stop or
  *⚠️ Token limit reached — click to continue* for a truncated answer; the
  notice continues the generation with the conversation history.

### LaTeX rendering

KaTeX (`katex@0.16.10`) is loaded from the CDN and applied through
`renderMathInElement` with the delimiters `$$…$$` and `\[…\]` (display) and
`$…$` and `\(…\)` (inline). Because Markdown parsers consume backslash
escapes (`\[` would become `[`), the math segments are masked before the
Markdown pass and restored afterwards; the renderer therefore also works
while the answer is still streaming.

## 3. Streaming Protocol

The browser posts to `/v1/chat/completions` with the
`X-Synap-Universe: <universe-id>` header; the turn is routed to that
universe. The response is a standard OpenAI SSE stream:

```
data: {"choices":[{"delta":{"role":"assistant","content":""}}],"synap":{...}}
data: {"choices":[{"delta":{"content":"..."}}]}
data: {"choices":[{"delta":{},"finish_reason":"stop"}],"synap":{...}}
data: [DONE]
```

Every chunk may carry an additional `synap` object with the cognitive
telemetry of the turn:

| Field | Meaning |
| --- | --- |
| `universe_id` | The universe that served the turn. |
| `warnings` | Cross-universe dead ends (rendered as alert panels). |
| `zone_counts` | Token accounting per context zone. |
| `fast_path_ms` | Latency of the synchronous fast path. |
| `ttft_ms`, `tokens_per_sec`, `total_tokens`, `prefix_cached` | Inference telemetry (final chunk). |

Standard OpenAI clients ignore the extra key, so the endpoint stays
compatible with OpenWebUI, LibreChat and browser clients.

## 4. Verification

`tests/test_gateway.py` drives the ASGI application directly through a
minimal harness (no `httpx`/`requests` dependency) and verifies:

* `GET /` returns **200** with `text/html` and the SPA markers;
* the static mount serves the document;
* `/health`, `/api/universes`, `/api/graph/stats` and the universe creation
  endpoint behave as documented;
* the SSE stream carries the OpenAI chunks, terminates with `[DONE]` and
  includes the Synap telemetry with the routed universe;
* the non-streaming mode returns a complete OpenAI response;
* an empty message list is rejected with 400.

The UI itself was verified in a real browser: streaming turn, telemetry bar
(`TTFT 55 ms | Speed 78.2 tok/s | Tokens 104 | Prefix cache miss | Universe
univ-gamma-lab`), dead-end warning panel, universe switching, universe
creation and the responsive (mobile) sidebar.

```bash
.venv/bin/python -m pytest tests/ -q      # 37 passed
.venv/bin/python -m mypy --strict src tests
```
