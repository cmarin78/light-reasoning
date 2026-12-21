/* One streaming assistant turn: SSE frames, loop guard, finish notes. */

import { escapeHtml } from "../markdown.js";
import { renderFinishNote, renderTelemetry } from "../message-meta.js";
import { enhanceCodeBlocks, renderMath } from "../rendering.js";
import { detectLoop } from "../streaming.js";
import { syncThreadToServer } from "../threads.js";

export function createChatStreamer(app) {
  function generationBudget() {
    const value = parseInt(app.el.lengthPreset.value, 10);
    return Number.isFinite(value) && value !== 0 ? value : -1;
  }

  function continueGeneration(thread) {
    if (app.state.streaming) return;
    app.turnSender.send("Continue exactly where you stopped, without repeating the text you already produced.");
  }

  async function streamAssistantTurn(thread, assistant, node) {
    const content = node.querySelector(".content");
    const bubble = node.querySelector(".bubble");
    let toolHost = node.querySelector(".tool-host");
    if (!toolHost) {
      toolHost = document.createElement("div");
      toolHost.className = "tool-host";
      bubble.insertBefore(toolHost, content);
    }

    node.classList.add("streaming");
    app.composer.setStreaming(true);
    app.streamView.scrollToBottom(true);

    const controller = new AbortController();
    app.state.controller = controller;
    let loopDetected = false;

    try {
      const response = await fetch("/v1/chat/completions", {
        method: "POST",
        signal: controller.signal,
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
          "X-Synap-Universe": app.state.universe,
        },
        body: JSON.stringify({
          model: "synap-reasoning-engine",
          messages: thread.messages
            .filter(function (message) { return message.role === "user" || message.role === "assistant"; })
            .map(function (message) { return { role: message.role, content: message.content }; }),
          stream: true,
          temperature: 0.2,
          max_tokens: generationBudget(),
        }),
      });

      if (!response.ok || !response.body) {
        throw new Error("gateway responded with " + response.status);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let pending = "";
      const keepBottom = app.streamView.isNearBottom();

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        pending += decoder.decode(value, { stream: true });

        let boundary = pending.indexOf("\n\n");
        while (boundary !== -1) {
          const frame = pending.slice(0, boundary);
          pending = pending.slice(boundary + 2);
          const payload = frame
            .split("\n")
            .filter(function (line) { return line.startsWith("data:"); })
            .map(function (line) { return line.slice(5).trim(); })
            .join("");
          if (payload) {
            app.frameHandler.handleFrame(
              payload,
              content,
              bubble,
              function (meta) { assistant.telemetry = meta; },
              function (reason, meta) {
                assistant.finish_reason = reason;
                assistant.telemetry = meta;
              },
              toolHost
            );
          }
          boundary = pending.indexOf("\n\n");
        }
        if (!loopDetected && detectLoop(content.dataset.raw || "")) {
          loopDetected = true;
          assistant.stopped_reason = "loop";
          if (app.state.controller) app.state.controller.abort();
          break;
        }
        app.streamView.scrollToBottom(keepBottom);
      }
    } catch (error) {
      if (error && error.name === "AbortError") {
        if (!loopDetected) {
          assistant.stopped_reason = "user";
        }
      } else {
        content.innerHTML =
          '<p style="color:#fca5a5">The gateway is unreachable: ' +
          escapeHtml(error && error.message ? error.message : "unknown error") +
          "</p>";
      }
    } finally {
      node.classList.remove("streaming");
      app.state.controller = null;
      app.composer.setStreaming(false);
      assistant.content = content.dataset.raw || "";
      thread.updated_at = Date.now();
      app.saveThreads();
      syncThreadToServer(thread);
      if (app.state.ttsEnabled && assistant.content) {
        app.speechOutput.speak(assistant.content);
      }
      if (assistant.telemetry) {
        const bar = bubble.querySelector(".telemetry");
        if (!bar) renderTelemetry(bubble, assistant.telemetry, app.state.universe);
      }
      if (assistant.stopped_reason === "loop") {
        renderFinishNote(
          bubble,
          "loop",
          "⚠️ Loop detected: generation automatically stopped to prevent token burn."
        );
      } else if (assistant.finish_reason === "length") {
        renderFinishNote(
          bubble,
          "length",
          "⚠️ Token limit reached — ",
          function () { continueGeneration(thread); }
        );
      } else if (assistant.finish_reason === "stop") {
        const done = document.createElement("div");
        done.className = "finish-note";
        done.innerHTML = '<span class="done">✓ complete</span>';
        bubble.appendChild(done);
      }
      renderMath(content);
      enhanceCodeBlocks(content);
      app.streamView.scrollToBottom(false);
      app.statusRefresher.refreshStats();
      app.statusRefresher.refreshUniverses();
    }
  }

  return { streamAssistantTurn, generationBudget, continueGeneration };
}
