/* Sidebar, universe switching, identity and shell navigation of the web UI. */

import { escapeHtml } from "./markdown.js";

/*
 * Local, opt-in identity of the web UI.
 *
 * Nothing identifies a visitor by default: the UI stays anonymous until the
 * person answers the optional name prompt. The answer lives only in this
 * browser's localStorage, and `clearStoredUserName()` forgets it (the voice UI
 * exposes that by clicking the user caption).
 */
export const USER_NAME_KEY = "synap.user.name";

export function loadStoredUserName(storage = window.localStorage) {
  try {
    const stored = storage.getItem(USER_NAME_KEY);
    return stored ? String(stored).trim() : "";
  } catch (error) {
    return "";
  }
}

export function saveStoredUserName(name, storage = window.localStorage) {
  const clean = String(name || "").trim();
  // An empty or skipped answer stores nothing: anonymity is the default.
  if (!clean) return "";
  try {
    storage.setItem(USER_NAME_KEY, clean);
  } catch (error) {
    /* storage may be unavailable (private mode) */
  }
  return clean;
}

export function clearStoredUserName(storage = window.localStorage) {
  try {
    storage.removeItem(USER_NAME_KEY);
    return true;
  } catch (error) {
    return false;
  }
}

/** Ask once for an optional name; cancelling keeps the visitor anonymous. */
export function askForUserName({
  storage = window.localStorage,
  promptFn = null,
} = {}) {
  const ask =
    promptFn ||
    (typeof window !== "undefined" ? window.prompt.bind(window) : null);
  if (typeof ask !== "function") return "";
  const answer = ask(
    "¿Cómo te llamás? (opcional: Cancelar para seguir como usuario anónimo)"
  );
  if (answer === null || answer === undefined) return "";
  return saveStoredUserName(answer, storage);
}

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
