/* Sidebar, universe switching and shell navigation of the web UI. */

import { escapeHtml } from "./markdown.js";

export function createShellController({
  el,
  state,
  activeThread,
  saveThreads,
  syncThreadToServer,
  speakText,
  renderThreads,
}) {
  function setUniverse(universe, options) {
    const opts = options || {};
    state.universe = universe;
    el.activeUniverse.innerHTML = '<i class="dot"></i>' + escapeHtml(universe);
    Array.prototype.forEach.call(el.universeList.children, function (node) {
      node.classList.toggle("active", node.dataset.universe === universe);
    });
    // The active conversation continues under the new universe.
    const thread = activeThread();
    if (thread && !opts.silentTag) {
      thread.universe_id = universe;
      thread.updated_at = Date.now();
      saveThreads();
      syncThreadToServer(thread);
      const lastAssistant = (thread.messages || [])
        .filter(function (message) {
          return message.role === "assistant";
        })
        .slice(-1)[0];
      if (state.ttsEnabled && lastAssistant && lastAssistant.content) {
        speakText(lastAssistant.content);
      }
      renderThreads();
    }
  }

  function toggleSidebar(open) {
    const isOpen = open === undefined ? !el.sidebar.classList.contains("open") : open;
    el.sidebar.classList.toggle("open", isOpen);
    el.scrim.classList.toggle("open", isOpen);
  }

  el.menuBtn.addEventListener("click", function () { toggleSidebar(); });
  el.scrim.addEventListener("click", function () { toggleSidebar(false); });

  return { setUniverse, toggleSidebar };
}
