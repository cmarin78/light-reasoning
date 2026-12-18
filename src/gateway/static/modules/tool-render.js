/* Tool-call block rendering of the web UI. */

import { toolIcon } from "./display.js";

export function renderToolCall(container, payload) {
  const tool = String(payload.tool || "tool");
  const block = document.createElement("div");
  block.className = "tool-block";
  block.dataset.tool = tool;

  const head = document.createElement("div");
  head.className = "tool-head";
  head.innerHTML =
    '<span class="tool-icon"></span>' +
    '<span class="tool-name"></span>' +
    '<span class="tool-status">running</span>' +
    '<span class="tool-ms"></span>' +
    '<span class="tool-caret">▶</span>';
  head.querySelector(".tool-icon").textContent = toolIcon(tool);
  head.querySelector(".tool-name").textContent = tool;
  head.addEventListener("click", function () { block.classList.toggle("open"); });
  block.appendChild(head);

  const body = document.createElement("div");
  body.className = "tool-body";
  body.innerHTML =
    '<div class="tool-section-title">Arguments</div><div class="tool-args"></div>' +
    '<div class="tool-section-title">Output</div><div class="tool-output">running…</div>';
  body.querySelector(".tool-args").textContent = JSON.stringify(payload.arguments || {}, null, 2);
  block.appendChild(body);

  container.appendChild(block);
  return block;
}

export function updateToolCall(block, payload) {
  if (!block) return;
  const status = String(payload.status || "unknown");
  const statusNode = block.querySelector(".tool-status");
  if (statusNode) {
    statusNode.textContent = status;
    statusNode.className = "tool-status " + status;
  }
  const duration = block.querySelector(".tool-ms");
  if (duration && payload.duration_ms !== undefined) {
    duration.textContent = Number(payload.duration_ms).toFixed(0) + " ms";
  }
  const output = block.querySelector(".tool-output");
  if (output) {
    const value = payload.output !== undefined ? payload.output : payload.error;
    output.textContent =
      typeof value === "string" ? value : JSON.stringify(value ?? {}, null, 2);
    output.className = "tool-output" + (status === "error" ? " error" : "");
    if (payload.stderr) {
      const stderr = document.createElement("div");
      stderr.className = "tool-output stderr";
      stderr.textContent = String(payload.stderr);
      output.parentNode.insertBefore(stderr, output.nextSibling);
    }
  }
}
