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
| `GET /api/graph/stats` | Concept/edge/event/decision counters. |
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
  `synap_chat_threads` as `{ id, universe_id, title, messages, created_at,
  updated_at }` with `messages: [{ role, content, telemetry }]`. The title is
  derived from the first user message (28 chars). Selecting a thread reloads
  its full history, including the per-message telemetry and finish notice;
  the hover delete button asks for confirmation and removes the thread.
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
