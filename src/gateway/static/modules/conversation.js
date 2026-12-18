/* Rendering of the web UI conversation list. */

import { enhanceCodeBlocks, renderMath } from "./rendering.js";

export function createConversationRenderer({ el, state, messageNodeRenderer, streamView }) {
function renderConversation() {
  el.threadView.innerHTML = "";
  if (!state.messages.length) {
    el.empty.style.display = "";
    return;
  }
  el.empty.style.display = "none";
  state.messages.forEach(function (message, idx) {
    const node = messageNodeRenderer.messageNode(message, idx);
    el.threadView.appendChild(node);
    const content = node.querySelector(".content");
    renderMath(content);
    enhanceCodeBlocks(content);
  });
  streamView.scrollToBottom(true);
}


  return { renderConversation };
}
