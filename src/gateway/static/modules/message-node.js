/* Rendering of one message bubble in the web UI conversation. */

import { copyToClipboard } from "./clipboard.js";
import { escapeHtml, renderMarkdown } from "./markdown.js";
import { renderDeadEnds, renderTelemetry } from "./message-meta.js";

  const USER_AVATAR =
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>';
  const ASSISTANT_AVATAR =
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="2.6" fill="#22d3ee"/><circle cx="12" cy="4.2" r="1.9" fill="#52525b"/><circle cx="19" cy="16.5" r="1.9" fill="#52525b"/><circle cx="5" cy="16.5" r="1.9" fill="#52525b"/><path d="M12 6.1v3.3M14.3 13.4l3 2M9.7 13.4l-3 2" stroke="#3f3f46" stroke-width="1.2" stroke-linecap="round"/></svg>';

export function createMessageNodeRenderer({
  activeThread,
  continueGeneration,
  messageActions,
  renderConversation,
  renderFinishNote,
  speakText,
  state,
}) {
  function messageNode(message, idx) {
    const node = document.createElement("div");
    node.className = "msg " + (message.role === "user" ? "user" : "assistant");
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.innerHTML = message.role === "user" ? USER_AVATAR : ASSISTANT_AVATAR;
    node.appendChild(avatar);

    const bubble = document.createElement("div");
    bubble.className = "bubble";

    if (message.attachments && message.attachments.length) {
      const attsContainer = document.createElement("div");
      attsContainer.className = "bubble-attachments";
      message.attachments.forEach(function (att) {
        const item = document.createElement("div");
        item.className = "bubble-att-item " + (att.file_type === "image" ? "is-image" : "");
        if (att.file_type === "image") {
          item.innerHTML = '<a href="' + escapeHtml(att.url) + '" target="_blank" rel="noopener"><img src="' + escapeHtml(att.url) + '" alt="' + escapeHtml(att.filename) + '" title="' + escapeHtml(att.filename) + '"></a>';
        } else {
          item.innerHTML = '📄 <b>' + escapeHtml(att.filename) + '</b> <span class="att-meta">(' + formatBytes(att.size_bytes) + ')</span>';
        }
        attsContainer.appendChild(item);
      });
      bubble.appendChild(attsContainer);
    }

    if (message.role === "assistant") {
      const toolHost = document.createElement("div");
      toolHost.className = "tool-host";
      bubble.appendChild(toolHost);
    }

    const content = document.createElement("div");
    content.className = "content";
    if (message.role === "user") {
      const paragraph = document.createElement("p");
      paragraph.textContent = message.display_content || message.content || "";
      content.appendChild(paragraph);
    } else {
      content.innerHTML = renderMarkdown(message.content || "");
      if (message.warnings && message.warnings.length) {
        renderDeadEnds(bubble, message.warnings);
      }
      if (message.telemetry) renderTelemetry(bubble, message.telemetry, state.universe);
      if (message.stopped_reason === "loop") {
        renderFinishNote(
          bubble,
          "loop",
          "⚠️ Loop detected: generation automatically stopped to prevent token burn."
        );
      } else if (message.finish_reason === "length") {
        renderFinishNote(
          bubble,
          "length",
          "⚠️ Token limit reached — ",
          function () { continueGeneration(activeThread()); }
        );
      } else if (message.finish_reason === "stop") {
        const done = document.createElement("div");
        done.className = "finish-note";
        done.innerHTML = '<span class="done">✓ complete</span>';
        bubble.appendChild(done);
      }
    }
    bubble.appendChild(content);

    // Actions toolbar (Copy, Edit, Retry)
    const actions = document.createElement("div");
    actions.className = "msg-actions";
    const msgIdx = typeof idx === "number" ? idx : (state.messages ? state.messages.indexOf(message) : -1);

    if (message.role === "user") {
      const editBtn = document.createElement("button");
      editBtn.className = "msg-action-btn edit-btn";
      editBtn.type = "button";
      editBtn.title = "Editar mensaje";
      editBtn.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"></path><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"></path></svg> <span>Editar</span>';
      editBtn.addEventListener("click", function () {
        const currentIdx = state.messages.indexOf(message);
        messageActions.startEditingUserMessage(node, message, currentIdx >= 0 ? currentIdx : msgIdx);
      });
      actions.appendChild(editBtn);

      const copyBtn = document.createElement("button");
      copyBtn.className = "msg-action-btn copy-btn";
      copyBtn.type = "button";
      copyBtn.title = "Copiar texto";
      copyBtn.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg> <span>Copiar</span>';
      copyBtn.addEventListener("click", function () {
        copyToClipboard(message.display_content || message.content || "", copyBtn);
      });
      actions.appendChild(copyBtn);
    } else {
      const copyBtn = document.createElement("button");
      copyBtn.className = "msg-action-btn copy-btn";
      copyBtn.type = "button";
      copyBtn.title = "Copiar respuesta";
      copyBtn.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg> <span>Copiar</span>';
      copyBtn.addEventListener("click", function () {
        const raw = content.dataset.raw || message.content || "";
        copyToClipboard(raw, copyBtn);
      });
      actions.appendChild(copyBtn);

      const retryBtn = document.createElement("button");
      retryBtn.className = "msg-action-btn retry-btn";
      retryBtn.type = "button";
      retryBtn.title = "Reintentar respuesta";
      retryBtn.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 2v6h-6"></path><path d="M3 12a9 9 0 0 1 15-6.7L21 8"></path><path d="M3 22v-6h6"></path><path d="M21 12a9 9 0 0 1-15 6.7L3 16"></path></svg> <span>Reintentar</span>';
      retryBtn.addEventListener("click", function () {
        const currentIdx = state.messages.indexOf(message);
        messageActions.retryAssistantResponse(currentIdx >= 0 ? currentIdx : msgIdx);
      });
      actions.appendChild(retryBtn);

      const speakBtn = document.createElement("button");
      speakBtn.className = "msg-action-btn speak-btn";
      speakBtn.type = "button";
      speakBtn.title = "Escuchar con voz Kokoro";
      speakBtn.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon><path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path></svg> <span>Escuchar</span>';
      speakBtn.addEventListener("click", function () {
        const raw = content.dataset.raw || message.content || "";
        speakText(raw);
      });
      actions.appendChild(speakBtn);
    }
    bubble.appendChild(actions);

    node.appendChild(bubble);
    return node;
  }

  return { messageNode };
}
