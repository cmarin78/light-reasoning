/* Thread lifecycle: local cache, server sync, selection and search. */

import { fetchJson } from "../api.js";
import { deleteThreadOnServer, fetchThread, int, loadStoredThreads, saveStoredThreads, syncThreadToServer } from "../threads.js";

export function createThreadManager(app) {
  function loadThreads() {
    app.state.threads = loadStoredThreads();
  }

  function saveThreads() {
    saveStoredThreads(app.state.threads);
  }

  // localStorage is the instant, optimistic cache; the gateway keeps the
  // authoritative copy so conversations survive a reload and are shared
  // between tabs and devices on the local network.
  async function syncThreadsFromServer() {
    try {
      const payload = await fetchJson("/api/threads");
      const remote = Array.isArray(payload.threads) ? payload.threads : [];
      if (!remote.length) return;
      let changed = false;
      remote.forEach(function (summary) {
        const local = app.state.threads.find(function (thread) { return thread.id === summary.id; });
        if (local) {
          if (int(summary.updated_at) > int(local.updated_at)) {
            changed = true;
          }
          return;
        }
        changed = true;
      });
      if (!changed) return;
      // Pull the full records of the threads that are unknown locally.
      for (const summary of remote) {
        const known = app.state.threads.some(function (thread) { return thread.id === summary.id; });
        if (known) continue;
        const full = await fetchThread(summary.id, app.state.universe);
        if (full) {
          app.state.threads.push(full);
        } else {
          app.state.threads.push({
            id: summary.id,
            universe_id: summary.universe_id || app.state.universe,
            title: summary.title || "New chat",
            messages: [],
            created_at: int(summary.created_at),
            updated_at: int(summary.updated_at),
          });
        }
      }
      app.state.threads.sort(function (a, b) { return int(b.updated_at) - int(a.updated_at); });
      saveThreads();
      app.threadList.renderThreads();
    } catch (error) {
      /* the local cache stays authoritative while the gateway is unreachable */
    }
  }

  function activeThread() {
    for (let index = 0; index < app.state.threads.length; index += 1) {
      if (app.state.threads[index].id === app.state.activeThreadId) return app.state.threads[index];
    }
    return null;
  }

  function createThread() {
    const now = Date.now();
    const thread = {
      id: "chat-" + now,
      universe_id: app.state.universe,
      title: "New chat",
      messages: [],
      max_tokens: -1,
      created_at: now,
      updated_at: now,
    };
    app.state.threads.unshift(thread);
    app.state.activeThreadId = thread.id;
    app.state.messages = thread.messages;
    app.el.lengthPreset.value = "-1";
    saveThreads();
    syncThreadToServer(thread);
    app.threadList.renderThreads();
    app.conversationRenderer.renderConversation();
    app.el.prompt.value = "";
    app.composer.autoGrow();
    app.el.prompt.focus();
    return thread;
  }

  function deleteThread(threadId) {
    const thread = app.state.threads.find(function (item) { return item.id === threadId; });
    if (!thread) return;
    if (!window.confirm('Delete "' + thread.title + '"?')) return;
    app.state.threads = app.state.threads.filter(function (item) { return item.id !== threadId; });
    if (app.state.activeThreadId === threadId) {
      const next = app.state.threads[0];
      app.state.activeThreadId = next ? next.id : null;
      app.state.messages = next ? next.messages : [];
      if (next) {
        app.el.lengthPreset.value = next.max_tokens !== undefined ? String(next.max_tokens) : "-1";
      }
    }
    saveThreads();
    deleteThreadOnServer(threadId);
    app.threadList.renderThreads();
    app.conversationRenderer.renderConversation();
  }

  function selectThread(threadId) {
    const thread = app.state.threads.find(function (item) { return item.id === threadId; });
    if (!thread) return;
    app.state.activeThreadId = thread.id;
    app.state.messages = thread.messages;
    if (thread.universe_id && thread.universe_id !== app.state.universe) {
      app.shell.setUniverse(thread.universe_id, { silent: true });
    }
    app.el.lengthPreset.value = thread.max_tokens !== undefined ? String(thread.max_tokens) : "-1";
    app.threadList.renderThreads();
    app.conversationRenderer.renderConversation();
    if (window.innerWidth <= 860) app.shell.toggleSidebar(false);
  }

  function searchThreads(query) {
    const clean = query.trim().toLowerCase();
    if (!clean) return [];

    const matches = [];
    app.state.threads.forEach(function (thread) {
      const title = String(thread.title || "");
      const univ = String(thread.universe_id || "");
      const messages = Array.isArray(thread.messages) ? thread.messages : [];
      let score = 0;
      let snippet = "";

      const titleIdx = title.toLowerCase().indexOf(clean);
      if (titleIdx !== -1) {
        score += 10;
      }
      if (univ.toLowerCase().indexOf(clean) !== -1) {
        score += 5;
      }

      for (let i = 0; i < messages.length; i += 1) {
        const msg = messages[i];
        const content = String(msg.display_content || msg.content || "");
        const idx = content.toLowerCase().indexOf(clean);
        if (idx !== -1) {
          score += 2;
          if (!snippet || score <= 2) {
            const start = Math.max(0, idx - 25);
            const end = Math.min(content.length, idx + clean.length + 35);
            let s = content.slice(start, end).replace(/\s+/g, " ");
            if (start > 0) s = "…" + s;
            if (end < content.length) s = s + "…";
            snippet = s;
          }
        }
      }

      if (score > 0) {
        matches.push({
          thread: thread,
          score: score,
          snippet: snippet,
        });
      }
    });

    matches.sort(function (a, b) {
      if (b.score !== a.score) return b.score - a.score;
      return (b.thread.updated_at || 0) - (a.thread.updated_at || 0);
    });

    return matches;
  }

  return {
    loadThreads,
    saveThreads,
    syncThreadsFromServer,
    activeThread,
    createThread,
    deleteThread,
    selectThread,
    searchThreads,
  };
}
