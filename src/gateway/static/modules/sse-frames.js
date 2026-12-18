/* Server-sent-event frame handling of the web UI chat stream. */

import { renderMarkdown } from "./markdown.js";
import { renderDeadEnds } from "./message-meta.js";
import { renderToolCall, updateToolCall } from "./tool-render.js";

export function createFrameHandler({ scheduleRender }) {
  function handleFrame(payload, content, bubble, onTelemetry, onFinish, toolHost) {
    if (payload === "[DONE]") return;
    let event;
    try {
      event = JSON.parse(payload);
    } catch (error) {
      return;
    }
    // Tool telemetry: the ReAct loop announces and resolves tool calls.
    if (event.type === "tool_call_start") {
      if (toolHost) {
        const block = renderToolCall(toolHost, event);
        toolHost.dataset.lastTool = String(event.tool || "");
        toolHost._synapBlocks = toolHost._synapBlocks || {};
        toolHost._synapBlocks[String(event.tool || "")] = block;
      }
      // When a tool call is executed, clear any speculative pre-tool text
      // so the post-observation synthesis starts with a clean slate.
      content.dataset.raw = "";
      content.innerHTML = "";
      return;
    }
    if (event.type === "tool_call_result") {
      if (toolHost) {
        const blocks = toolHost._synapBlocks || {};
        const block = blocks[String(event.tool || "")];
        updateToolCall(block, event);
      }
      return;
    }
    if (event.synap) {
      const meta = event.synap;
      if (meta.warnings && meta.warnings.length) {
        renderDeadEnds(bubble, meta.warnings);
      }
      if (meta.finish_reason) onFinish(meta.finish_reason, meta);
      else if (meta.ttft_ms !== undefined) onTelemetry(meta);
    }
    const choice = (event.choices || [])[0];
    if (!choice) return;
    const delta = choice.delta || {};
    if (delta.reset) {
      const raw = delta.content || "";
      content.dataset.raw = raw;
      content.innerHTML = renderMarkdown(raw);
      scheduleRender(content);
      return;
    }
    if (typeof delta.content === "string" && delta.content.length) {
      // The accumulated text lives on the node so every frame sees the
      // running total (a string parameter would be copied by value).
      const raw = (content.dataset.raw || "") + delta.content;
      content.dataset.raw = raw;
      content.innerHTML = renderMarkdown(raw);
      scheduleRender(content);
    }
  }

  return { handleFrame };
}
