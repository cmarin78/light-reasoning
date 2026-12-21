/* Sidebar and universe controls: search, presets, new chat, universe add. */

import { fetchJson } from "../api.js";
import { syncThreadToServer } from "../threads.js";

export function wireSidebar(app) {
  const el = app.el;

  el.universesToggle.addEventListener("click", function () {
    const collapsed = el.universesBody.classList.toggle("collapsed");
    el.universesToggle.textContent = collapsed ? "▸" : "▾";
    el.universesToggle.title = collapsed ? "Expand universes" : "Collapse universes";
  });

  el.newChat.addEventListener("click", function () {
    app.createThread();
    resetServerBuffer();
  });

  if (el.threadSearchInput) {
    el.threadSearchInput.addEventListener("input", function () {
      app.state.searchQuery = el.threadSearchInput.value;
      app.threadList.renderThreads();
    });

    el.threadSearchInput.addEventListener("keydown", function (event) {
      if (event.key === "Escape") {
        el.threadSearchInput.value = "";
        app.state.searchQuery = "";
        app.threadList.renderThreads();
        el.threadSearchInput.blur();
      }
    });
  }

  if (el.threadSearchClear) {
    el.threadSearchClear.addEventListener("click", function () {
      el.threadSearchInput.value = "";
      app.state.searchQuery = "";
      app.threadList.renderThreads();
      el.threadSearchInput.focus();
    });
  }

  window.addEventListener("keydown", function (event) {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      if (window.innerWidth <= 860) app.shell.toggleSidebar(true);
      if (el.threadSearchInput) {
        el.threadSearchInput.focus();
        el.threadSearchInput.select();
      }
    }
  });

  el.lengthPreset.addEventListener("change", function () {
    const thread = app.activeThread();
    if (thread) {
      thread.max_tokens = parseInt(el.lengthPreset.value, 10);
      app.saveThreads();
      syncThreadToServer(thread);
    }
  });

  async function resetServerBuffer() {
    try {
      await fetch("/api/universes/" + encodeURIComponent(app.state.universe) + "/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });
    } catch (error) {
      /* the buffer reset is advisory */
    }
  }

  el.universeAdd.addEventListener("click", async function () {
    const value = el.universeInput.value.trim();
    if (!value) return;
    const universe = value.startsWith("univ-") ? value : "univ-" + value;
    el.universeInput.value = "";
    try {
      const payload = await fetchJson("/api/universes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ universe_id: universe }),
      });
      app.universeList.renderUniverses(payload.universes || []);
      app.shell.setUniverse(universe);
    } catch (error) {
      app.shell.setUniverse(universe);
      app.statusRefresher.refreshUniverses();
    }
  });

  el.universeInput.addEventListener("keydown", function (event) {
    if (event.key === "Enter") {
      event.preventDefault();
      el.universeAdd.click();
    }
  });
}
