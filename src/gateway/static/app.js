(function () {
  "use strict";

  const STORAGE_KEY = "synap_chat_threads";
  const TITLE_LIMIT = 28;

  const state = {
    universe: "univ-default",
    threads: [],
    activeThreadId: null,
    messages: [],
    streaming: false,
    controller: null,
    frame: null,
    pendingAttachments: [],
    searchQuery: "",
    ttsEnabled: false,
  };

  const el = {
    sidebar: document.getElementById("sidebar"),
    scrim: document.getElementById("scrim"),
    menuBtn: document.getElementById("menu-btn"),
    newChat: document.getElementById("new-chat"),
    threadGroups: document.getElementById("thread-groups"),
    threadSearchInput: document.getElementById("thread-search-input"),
    threadSearchClear: document.getElementById("thread-search-clear"),
    threadCount: document.getElementById("thread-count"),
    universeList: document.getElementById("universe-list"),
    universeInput: document.getElementById("universe-input"),
    universeAdd: document.getElementById("universe-add"),
    activeUniverse: document.getElementById("active-universe"),
    gwStatus: document.getElementById("gw-status"),
    gwModel: document.getElementById("gw-model"),
    connStatus: document.getElementById("conn-status"),
    statConcepts: document.getElementById("stat-concepts"),
    statEdges: document.getElementById("stat-edges"),
    statEvents: document.getElementById("stat-events"),
    statDecisions: document.getElementById("stat-decisions"),
    stream: document.getElementById("stream"),
    threadView: document.getElementById("thread-view"),
    empty: document.getElementById("empty-state"),
    chips: document.getElementById("chips"),
    prompt: document.getElementById("prompt"),
    sendBtn: document.getElementById("send-btn"),
    lengthPreset: document.getElementById("length-preset"),
    universesToggle: document.getElementById("universes-toggle"),
    universesBody: document.getElementById("universes-body"),
    attachBtn: document.getElementById("attach-btn"),
    micBtn: document.getElementById("mic-btn"),
    ttsToggleBtn: document.getElementById("tts-toggle-btn"),
    fileInput: document.getElementById("file-input"),
    attachmentsPreview: document.getElementById("attachments-preview"),
    composer: document.querySelector(".composer"),
    slashMenu: document.getElementById("slash-menu"),
    pillGpu: document.getElementById("pill-gpu"),
    pillCpu: document.getElementById("pill-cpu"),
  };

  const STOP_ICON =
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>';
  const SEND_ICON = el.sendBtn.innerHTML;

  const USER_AVATAR =
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>';
  const ASSISTANT_AVATAR =
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="2.6" fill="#22d3ee"/><circle cx="12" cy="4.2" r="1.9" fill="#52525b"/><circle cx="19" cy="16.5" r="1.9" fill="#52525b"/><circle cx="5" cy="16.5" r="1.9" fill="#52525b"/><path d="M12 6.1v3.3M14.3 13.4l3 2M9.7 13.4l-3 2" stroke="#3f3f46" stroke-width="1.2" stroke-linecap="round"/></svg>';

  /* ---------------------------------------------------------------- utils */
  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  if (window.marked) {
    marked.setOptions({ gfm: true, breaks: true });
    marked.use({
      renderer: {
        html(token) {
          const text = typeof token === "string" ? token : (token && token.text) || "";
          return escapeHtml(text);
        },
        link(arg1, arg2, arg3) {
          let href = "";
          let title = "";
          let text = "";
          if (typeof arg1 === "object" && arg1 !== null) {
            href = String(arg1.href || "").trim();
            title = String(arg1.title || "").trim();
            text = String(arg1.text || arg1.raw || href).trim();
          } else {
            href = String(arg1 || "").trim();
            title = String(arg2 || "").trim();
            text = String(arg3 || href).trim();
          }
          const safe = /^(https?:|mailto:|#|\/)/i.test(href) ? href : "#";
          return '<a href="' + escapeHtml(safe) + '" target="_blank" rel="noopener noreferrer"' +
            (title ? ' title="' + escapeHtml(title) + '"' : "") + ">" + escapeHtml(text || href || "link") + "</a>";
        },
      },
    });
  }

  function inlineMarkdown(text) {
    let value = escapeHtml(text);
    value = value.replace(/`([^`]+)`/g, "<code>$1</code>");
    value = value.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    value = value.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    value = value.replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, function (_, label, url) {
      return '<a href="' + escapeHtml(url) + '" target="_blank" rel="noopener noreferrer">' + escapeHtml(label) + '</a>';
    });
    return value;
  }

  function fallbackMarkdown(text) {
    const lines = String(text || "").split("\n");
    const out = [];
    let inCode = false;
    let codeLang = "";
    let codeBuffer = [];
    let listType = null;

    const flushList = function () {
      if (listType) {
        out.push("</" + listType + ">");
        listType = null;
      }
    };

    lines.forEach(function (line) {
      const fence = line.match(/^```(\w*)\s*$/);
      if (fence) {
        if (inCode) {
          out.push(
            '<pre><code class="language-' + escapeHtml(codeLang) + '">' +
              escapeHtml(codeBuffer.join("\n")) + "</code></pre>"
          );
          inCode = false;
          codeBuffer = [];
          codeLang = "";
        } else {
          flushList();
          inCode = true;
          codeLang = fence[1] || "";
        }
        return;
      }
      if (inCode) {
        codeBuffer.push(line);
        return;
      }
      const heading = line.match(/^(#{1,4})\s+(.*)$/);
      if (heading) {
        flushList();
        const level = heading[1].length + 1;
        out.push("<h" + level + ">" + inlineMarkdown(heading[2]) + "</h" + level + ">");
        return;
      }
      const bullet = line.match(/^\s*[-*]\s+(.*)$/);
      const numbered = line.match(/^\s*\d+\.\s+(.*)$/);
      if (bullet || numbered) {
        const wanted = bullet ? "ul" : "ol";
        if (listType !== wanted) {
          flushList();
          listType = wanted;
          out.push("<" + wanted + ">");
        }
        out.push("<li>" + inlineMarkdown((bullet || numbered)[1]) + "</li>");
        return;
      }
      if (!line.trim()) {
        flushList();
        return;
      }
      flushList();
      out.push("<p>" + inlineMarkdown(line) + "</p>");
    });

    if (inCode) {
      out.push("<pre><code>" + escapeHtml(codeBuffer.join("\n")) + "</code></pre>");
    }
    flushList();
    return out.join("\n");
  }

  /* ---------------------------------------------------------------- math */
  // Markdown parsers consume backslash escapes (``\[`` becomes ``[``), which
  // would destroy the LaTeX delimiters. The math segments are therefore
  // masked before the Markdown pass and restored afterwards.
  const MATH_PATTERN = /\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$[^$\n]+?\$/g;
  const MATH_MARK = "\uE000";

  function maskMath(text) {
    const store = [];
    const masked = String(text || "").replace(MATH_PATTERN, function (match) {
      store.push(match);
      return MATH_MARK + "SYNAPMATH" + (store.length - 1) + MATH_MARK;
    });
    return { masked: masked, store: store };
  }

  function restoreMath(html, store) {
    if (!store.length) return html;
    const pattern = new RegExp(MATH_MARK + "SYNAPMATH(\\d+)" + MATH_MARK, "g");
    return html.replace(pattern, function (_, index) {
      const value = store[Number(index)];
      return value === undefined ? "" : escapeHtml(value);
    });
  }

  function renderMarkdown(text) {
    const extracted = maskMath(text || "");
    const html = window.marked
      ? marked.parse(extracted.masked)
      : fallbackMarkdown(extracted.masked);
    return restoreMath(html, extracted.store);
  }

  /* ---------------------------------------------------------------- math */
  function renderMath(root) {
    if (!root || !window.renderMathInElement) return;
    try {
      window.renderMathInElement(root, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\[", right: "\\]", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\(", right: "\\)", display: false },
        ],
        throwOnError: false,
        ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code", "option"],
      });
    } catch (error) {
      /* math rendering is best effort */
    }
  }

  /* ---------------------------------------------------------------- code */
  function enhanceCodeBlocks(root) {
    if (window.hljs) {
      root.querySelectorAll("pre code").forEach(function (block) {
        if (!block.classList.contains("hljs")) {
          try {
            window.hljs.highlightElement(block);
          } catch (error) {
            /* highlighting is best effort */
          }
        }
      });
    }

    root.querySelectorAll("pre").forEach(function (pre) {
      if (pre.parentElement && pre.parentElement.classList.contains("code-block-wrapper")) {
        return;
      }
      const code = pre.querySelector("code");
      let lang = "code";
      if (code) {
        const match = (code.className || "").match(/language-([a-zA-Z0-9_+-]+)/);
        if (match && match[1]) {
          lang = match[1];
        }
      }

      const wrapper = document.createElement("div");
      wrapper.className = "code-block-wrapper";

      const header = document.createElement("div");
      header.className = "code-block-header";

      const badge = document.createElement("span");
      badge.className = "code-lang-tag";
      badge.textContent = lang;

      const copyBtn = document.createElement("button");
      copyBtn.className = "code-copy-btn";
      copyBtn.type = "button";
      copyBtn.innerHTML = '📋 <span>Copy</span>';

      copyBtn.addEventListener("click", function () {
        const val = code ? code.innerText : pre.innerText;
        const setCopied = function () {
          copyBtn.innerHTML = '✓ <span style="color:var(--ok);">Copied</span>';
          setTimeout(function () {
            copyBtn.innerHTML = '📋 <span>Copy</span>';
          }, 1500);
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(val).then(setCopied).catch(function () {});
        } else {
          const area = document.createElement("textarea");
          area.value = val;
          document.body.appendChild(area);
          area.select();
          try { document.execCommand("copy"); setCopied(); } catch (e) {}
          document.body.removeChild(area);
        }
      });

      header.appendChild(badge);
      header.appendChild(copyBtn);

      pre.parentNode.insertBefore(wrapper, pre);
      wrapper.appendChild(header);
      wrapper.appendChild(pre);
    });
  }

  /* ---------------------------------------------------------------- scroll */
  function isNearBottom() {
    const gap = el.stream.scrollHeight - el.stream.scrollTop - el.stream.clientHeight;
    return gap < 120;
  }

  function scrollToBottom(force) {
    if (force || isNearBottom()) {
      el.stream.scrollTop = el.stream.scrollHeight;
    }
  }

  /* ---------------------------------------------------------------- threads */
  function loadThreads() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      state.threads = Array.isArray(parsed) ? parsed.filter(isThread) : [];
      state.threads.forEach(function (thread) {
        thread.messages = (thread.messages || []).map(normalizeMessage);
        if (!thread.title) thread.title = "New chat";
      });
    } catch (error) {
      state.threads = [];
    }
  }

  function isThread(candidate) {
    return (
      candidate &&
      typeof candidate.id === "string" &&
      typeof candidate.universe_id === "string" &&
      Array.isArray(candidate.messages)
    );
  }

  function normalizeMessage(message) {
    const normalized = {
      role: message && message.role === "user" ? "user" : "assistant",
      content: message && typeof message.content === "string" ? message.content : "",
      telemetry: null,
    };
    if (!message) return normalized;
    if (message.telemetry) normalized.telemetry = message.telemetry;
    if (Array.isArray(message.warnings)) normalized.warnings = message.warnings;
    if (typeof message.finish_reason === "string") normalized.finish_reason = message.finish_reason;
    if (typeof message.stopped_reason === "string") normalized.stopped_reason = message.stopped_reason;
    return normalized;
  }

  function saveThreads() {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state.threads));
    } catch (error) {
      /* storage may be unavailable (private mode) */
    }
  }

  /* ---------------------------------------------------------------- sync */
  // localStorage is the instant, optimistic cache; the gateway keeps the
  // authoritative copy so conversations survive a reload and are shared
  // between tabs and devices on the local network.
  async function syncThreadsFromServer() {
    try {
      const response = await fetch("/api/threads", { headers: { Accept: "application/json" } });
      if (!response.ok) return;
      const payload = await response.json();
      const remote = Array.isArray(payload.threads) ? payload.threads : [];
      if (!remote.length) return;
      let changed = false;
      remote.forEach(function (summary) {
        const local = state.threads.find(function (thread) { return thread.id === summary.id; });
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
        const known = state.threads.some(function (thread) { return thread.id === summary.id; });
        if (known) continue;
        const full = await fetchThread(summary.id);
        if (full) {
          state.threads.push(full);
        } else {
          state.threads.push({
            id: summary.id,
            universe_id: summary.universe_id || state.universe,
            title: summary.title || "New chat",
            messages: [],
            created_at: int(summary.created_at),
            updated_at: int(summary.updated_at),
          });
        }
      }
      state.threads.sort(function (a, b) { return int(b.updated_at) - int(a.updated_at); });
      saveThreads();
      renderThreads();
    } catch (error) {
      /* the local cache stays authoritative while the gateway is unreachable */
    }
  }

  function int(value) {
    const parsed = parseInt(value, 10);
    return Number.isFinite(parsed) ? parsed : 0;
  }

  async function fetchThread(threadId) {
    try {
      const response = await fetch("/api/threads/" + encodeURIComponent(threadId), {
        headers: { Accept: "application/json" },
      });
      if (!response.ok) return null;
      const payload = await response.json();
      if (!payload || !Array.isArray(payload.messages)) return null;
      return {
        id: String(payload.id || threadId),
        universe_id: String(payload.universe_id || state.universe),
        title: String(payload.title || "New chat"),
        messages: payload.messages.map(normalizeMessage),
        created_at: int(payload.created_at),
        updated_at: int(payload.updated_at),
      };
    } catch (error) {
      return null;
    }
  }

  async function syncThreadToServer(thread) {
    // An empty conversation is a local scratch pad: it is not pushed to the
    // shared store, so the server keeps only real conversations.
    if (!thread || !Array.isArray(thread.messages) || !thread.messages.length) return;
    try {
      await fetch("/api/threads", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          id: thread.id,
          universe_id: thread.universe_id,
          title: thread.title,
          messages: thread.messages,
          created_at: thread.created_at,
          updated_at: thread.updated_at,
        }),
      });
    } catch (error) {
      /* the local cache keeps the conversation until the gateway returns */
    }
  }

  async function deleteThreadOnServer(threadId) {
    try {
      await fetch("/api/threads/" + encodeURIComponent(threadId), {
        method: "DELETE",
        headers: { Accept: "application/json" },
      });
    } catch (error) {
      /* the deletion is retried on the next synchronisation */
    }
  }

  function activeThread() {
    for (let index = 0; index < state.threads.length; index += 1) {
      if (state.threads[index].id === state.activeThreadId) return state.threads[index];
    }
    return null;
  }

  function threadTitle(text) {
    const clean = String(text || "").replace(/\s+/g, " ").trim();
    if (!clean) return "New chat";
    return clean.length > TITLE_LIMIT ? clean.slice(0, TITLE_LIMIT) + "…" : clean;
  }

  function createThread() {
    const now = Date.now();
    const thread = {
      id: "chat-" + now,
      universe_id: state.universe,
      title: "New chat",
      messages: [],
      max_tokens: -1,
      created_at: now,
      updated_at: now,
    };
    state.threads.unshift(thread);
    state.activeThreadId = thread.id;
    state.messages = thread.messages;
    el.lengthPreset.value = "-1";
    saveThreads();
    syncThreadToServer(thread);
    renderThreads();
    renderConversation();
    el.prompt.value = "";
    autoGrow();
    el.prompt.focus();
    return thread;
  }

  function deleteThread(threadId) {
    const thread = state.threads.find(function (item) { return item.id === threadId; });
    if (!thread) return;
    if (!window.confirm('Delete "' + thread.title + '"?')) return;
    state.threads = state.threads.filter(function (item) { return item.id !== threadId; });
    if (state.activeThreadId === threadId) {
      const next = state.threads[0];
      state.activeThreadId = next ? next.id : null;
      state.messages = next ? next.messages : [];
      if (next) {
        el.lengthPreset.value = next.max_tokens !== undefined ? String(next.max_tokens) : "-1";
      }
    }
    saveThreads();
    deleteThreadOnServer(threadId);
    renderThreads();
    renderConversation();
  }

  function selectThread(threadId) {
    const thread = state.threads.find(function (item) { return item.id === threadId; });
    if (!thread) return;
    state.activeThreadId = thread.id;
    state.messages = thread.messages;
    if (thread.universe_id && thread.universe_id !== state.universe) {
      setUniverse(thread.universe_id, { silent: true });
    }
    el.lengthPreset.value = thread.max_tokens !== undefined ? String(thread.max_tokens) : "-1";
    renderThreads();
    renderConversation();
    if (window.innerWidth <= 860) toggleSidebar(false);
  }

  function groupThreads() {
    const now = new Date();
    const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const startOfYesterday = startOfToday - 86400000;
    const groups = { Today: [], Yesterday: [], Previous: [] };
    state.threads.forEach(function (thread) {
      const stamp = thread.updated_at || thread.created_at || 0;
      if (stamp >= startOfToday) groups.Today.push(thread);
      else if (stamp >= startOfYesterday) groups.Yesterday.push(thread);
      else groups.Previous.push(thread);
    });
    return groups;
  }

  function highlightText(text, query) {
    if (!query) return escapeHtml(text);
    const escapedText = escapeHtml(text);
    const escapedQuery = escapeHtml(query.trim());
    if (!escapedQuery) return escapedText;
    const regex = new RegExp("(" + escapedQuery.replace(/[-/\\^$*+?.()|[\]{}]/g, "\\$&") + ")", "gi");
    return escapedText.replace(regex, '<mark class="thread-highlight">$1</mark>');
  }

  function searchThreads(query) {
    const clean = query.trim().toLowerCase();
    if (!clean) return [];

    const matches = [];
    state.threads.forEach(function (thread) {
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

  function renderThreads() {
    el.threadGroups.innerHTML = "";
    const query = (state.searchQuery || "").trim();

    if (el.threadSearchClear) {
      el.threadSearchClear.style.display = query ? "block" : "none";
    }

    if (query) {
      const results = searchThreads(query);
      if (el.threadCount) {
        el.threadCount.textContent = results.length + " found";
      }

      if (!results.length) {
        const empty = document.createElement("div");
        empty.style.cssText = "font-size:12px;color:var(--fg-dim);padding:14px 6px;text-align:center;";
        empty.innerHTML = 'No chats found matching "<b style="color:var(--fg-muted);">' + escapeHtml(query) + '</b>".';
        el.threadGroups.appendChild(empty);
        return;
      }

      const group = document.createElement("div");
      group.className = "thread-group";
      const title = document.createElement("div");
      title.className = "thread-group-title";
      title.textContent = "Matching chats (" + results.length + ")";
      group.appendChild(title);

      const list = document.createElement("div");
      list.className = "thread-list";

      results.forEach(function (res) {
        const thread = res.thread;
        const item = document.createElement("div");
        item.className = "thread-item" + (thread.id === state.activeThreadId ? " active" : "") + (res.snippet ? " has-snippet" : "");
        item.setAttribute("role", "button");
        item.tabIndex = 0;

        const contentCol = document.createElement("div");
        contentCol.className = "thread-content-col";

        const topRow = document.createElement("div");
        topRow.className = "thread-top-row";

        const titleNode = document.createElement("span");
        titleNode.className = "thread-title";
        titleNode.innerHTML = highlightText(thread.title || "New chat", query);
        topRow.appendChild(titleNode);

        const tag = document.createElement("span");
        tag.className = "thread-tag";
        tag.textContent = (thread.universe_id || "").replace(/^univ-/, "");
        tag.title = thread.universe_id || "";
        topRow.appendChild(tag);

        contentCol.appendChild(topRow);

        if (res.snippet) {
          const snipNode = document.createElement("span");
          snipNode.className = "thread-snippet";
          snipNode.innerHTML = highlightText(res.snippet, query);
          contentCol.appendChild(snipNode);
        }

        item.appendChild(contentCol);

        const del = document.createElement("button");
        del.className = "thread-del";
        del.title = "Delete conversation";
        del.innerHTML =
          '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/></svg>';
        del.addEventListener("click", function (event) {
          event.stopPropagation();
          deleteThread(thread.id);
        });
        item.appendChild(del);

        item.addEventListener("click", function () { selectThread(thread.id); });
        item.addEventListener("keydown", function (event) {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            selectThread(thread.id);
          }
        });
        list.appendChild(item);
      });

      group.appendChild(list);
      el.threadGroups.appendChild(group);
      return;
    }

    if (el.threadCount) {
      const count = state.threads.length;
      el.threadCount.textContent = count ? count + (count === 1 ? " chat" : " chats") : "";
    }

    const groups = groupThreads();
    let rendered = 0;
    ["Today", "Yesterday", "Previous"].forEach(function (label) {
      const items = groups[label];
      if (!items.length) return;
      rendered += items.length;
      const group = document.createElement("div");
      group.className = "thread-group";
      const title = document.createElement("div");
      title.className = "thread-group-title";
      title.textContent = label;
      group.appendChild(title);
      const list = document.createElement("div");
      list.className = "thread-list";
      items.forEach(function (thread) {
        const item = document.createElement("div");
        item.className = "thread-item" + (thread.id === state.activeThreadId ? " active" : "");
        item.setAttribute("role", "button");
        item.tabIndex = 0;

        const titleNode = document.createElement("span");
        titleNode.className = "thread-title";
        titleNode.textContent = thread.title || "New chat";
        item.appendChild(titleNode);

        const tag = document.createElement("span");
        tag.className = "thread-tag";
        tag.textContent = (thread.universe_id || "").replace(/^univ-/, "");
        tag.title = thread.universe_id || "";
        item.appendChild(tag);

        const del = document.createElement("button");
        del.className = "thread-del";
        del.title = "Delete conversation";
        del.innerHTML =
          '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/></svg>';
        del.addEventListener("click", function (event) {
          event.stopPropagation();
          deleteThread(thread.id);
        });
        item.appendChild(del);

        item.addEventListener("click", function () { selectThread(thread.id); });
        item.addEventListener("keydown", function (event) {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            selectThread(thread.id);
          }
        });
        list.appendChild(item);
      });
      group.appendChild(list);
      el.threadGroups.appendChild(group);
    });

    if (!rendered) {
      const empty = document.createElement("div");
      empty.style.cssText = "font-size:12.5px;color:var(--fg-dim);padding:2px 4px;";
      empty.textContent = "No conversations yet.";
      el.threadGroups.appendChild(empty);
    }
  }

  function formatBytes(bytes) {
    if (!bytes || bytes < 1024) return (bytes || 0) + " B";
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / 1048576).toFixed(1) + " MB";
  }

  /* ---------------------------------------------------------------- render */
  function copyToClipboard(text, btn) {
    if (!text) return;
    function markCopied() {
      if (!btn) return;
      const origHtml = btn.innerHTML;
      btn.classList.add("copied");
      btn.innerHTML =
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#22d3ee" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg> <span>Copiado</span>';
      setTimeout(function () {
        btn.classList.remove("copied");
        btn.innerHTML = origHtml;
      }, 2000);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(markCopied).catch(function () {
        fallbackCopy(text, markCopied);
      });
    } else {
      fallbackCopy(text, markCopied);
    }
  }

  function fallbackCopy(text, callback) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      if (callback) callback();
    } catch (_) {}
    document.body.removeChild(ta);
  }

  function startEditingUserMessage(msgNode, message, msgIdx) {
    if (state.streaming) return;
    const bubble = msgNode.querySelector(".bubble");
    const content = msgNode.querySelector(".content");
    const actions = msgNode.querySelector(".msg-actions");

    if (bubble.querySelector(".msg-edit-box")) return;

    content.style.display = "none";
    if (actions) actions.style.display = "none";

    const editBox = document.createElement("div");
    editBox.className = "msg-edit-box";

    const textarea = document.createElement("textarea");
    textarea.className = "msg-edit-textarea";
    const initialText = message.display_content || message.content || "";
    textarea.value = initialText;

    const footer = document.createElement("div");
    footer.className = "msg-edit-footer";

    const cancelBtn = document.createElement("button");
    cancelBtn.className = "msg-edit-btn cancel";
    cancelBtn.type = "button";
    cancelBtn.textContent = "Cancelar";

    const saveBtn = document.createElement("button");
    saveBtn.className = "msg-edit-btn submit";
    saveBtn.type = "button";
    saveBtn.textContent = "Guardar y Reenviar";

    footer.appendChild(cancelBtn);
    footer.appendChild(saveBtn);
    editBox.appendChild(textarea);
    editBox.appendChild(footer);
    bubble.appendChild(editBox);

    textarea.focus();
    textarea.style.height = "auto";
    textarea.style.height = Math.max(72, textarea.scrollHeight + 4) + "px";

    textarea.addEventListener("input", function () {
      textarea.style.height = "auto";
      textarea.style.height = Math.max(72, textarea.scrollHeight + 4) + "px";
    });

    function cancel() {
      editBox.remove();
      content.style.display = "";
      if (actions) actions.style.display = "";
    }

    function submit() {
      const newText = textarea.value.trim();
      if (!newText) return;
      executeEditUserMessage(msgIdx, newText);
    }

    cancelBtn.addEventListener("click", cancel);
    saveBtn.addEventListener("click", submit);

    textarea.addEventListener("keydown", function (e) {
      if (e.key === "Escape") {
        e.preventDefault();
        cancel();
      } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        submit();
      }
    });
  }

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
      if (message.telemetry) renderTelemetry(bubble, message.telemetry);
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
        startEditingUserMessage(node, message, currentIdx >= 0 ? currentIdx : msgIdx);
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
        retryAssistantResponse(currentIdx >= 0 ? currentIdx : msgIdx);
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

  function renderConversation() {
    el.threadView.innerHTML = "";
    if (!state.messages.length) {
      el.empty.style.display = "";
      return;
    }
    el.empty.style.display = "none";
    state.messages.forEach(function (message, idx) {
      const node = messageNode(message, idx);
      el.threadView.appendChild(node);
      const content = node.querySelector(".content");
      renderMath(content);
      enhanceCodeBlocks(content);
    });
    scrollToBottom(true);
  }

  function renderDeadEnds(container, warnings) {
    if (!warnings || !warnings.length) return;
    const panel = document.createElement("div");
    panel.className = "deadend-alert";
    panel.innerHTML =
      '<div class="title">⚠️ KNOWN DEAD-ENDS — CROSS-UNIVERSE TRANSFER</div><ul></ul>';
    const list = panel.querySelector("ul");
    warnings.forEach(function (warning) {
      const item = document.createElement("li");
      const concept = document.createElement("strong");
      concept.textContent = warning.concept_id || "";
      item.appendChild(concept);
      const origin = document.createElement("span");
      origin.className = "origin";
      origin.textContent =
        "  " + (warning.origin_universe_id || "?") +
        " · penalty " + Number(warning.penalty_weight || 0).toFixed(2);
      item.appendChild(origin);
      if (warning.rationale) {
        item.appendChild(document.createTextNode(" — " + warning.rationale));
      }
      list.appendChild(item);
    });
    container.insertBefore(panel, container.firstChild);
  }

  function renderTelemetry(container, meta) {
    if (!meta) return;
    const bar = document.createElement("div");
    bar.className = "telemetry";
    const cache = meta.prefix_cached ? "hit" : "miss";
    const rows = [
      ["TTFT", (meta.ttft_ms || 0).toFixed(0) + " ms"],
      ["Speed", (meta.tokens_per_sec || 0).toFixed(1) + " tok/s"],
      ["Tokens", String(meta.total_tokens || 0)],
      ["Prefix cache", cache],
      ["Universe", meta.universe_id || state.universe],
    ];
    rows.forEach(function (row) {
      const span = document.createElement("span");
      span.innerHTML = "<b>" + row[0] + "</b> ";
      const value = document.createElement("span");
      value.textContent = row[1];
      if (row[0] === "Prefix cache") value.className = cache;
      span.appendChild(value);
      bar.appendChild(span);
    });
    container.appendChild(bar);
  }

  function setStreaming(streaming) {
    state.streaming = streaming;
    el.sendBtn.disabled = false;
    el.sendBtn.classList.toggle("stop", streaming);
    el.sendBtn.innerHTML = streaming ? STOP_ICON : SEND_ICON;
    el.connStatus.innerHTML = streaming
      ? '<i class="dot"></i>STREAMING'
      : '<i class="dot"></i>READY';
    el.connStatus.className = streaming ? "pill" : "pill online";
  }

  /* ---------------------------------------------------------------- loop guard */
  // Precise consecutive repetition detector: flags true autoregressive loops
  // without tripping on structured tables or JSON arrays with repetitive schema keys.
  function detectLoop(text) {
    if (!text || text.length < 60) return false;

    // 1. Check 3 consecutive identical non-trivial lines (>= 12 chars)
    const lines = text.split("\n").map(function (l) { return l.trim(); }).filter(function (l) { return l.length >= 12; });
    for (let i = 2; i < lines.length; i += 1) {
      if (lines[i] === lines[i - 1] && lines[i - 1] === lines[i - 2]) {
        return true;
      }
    }

    // 2. Check strict consecutive periodic repetition (P + P + P with NO intervening text)
    // Only true generative collapse repeats a 20-256 char block 3 times consecutively.
    const tail = text.slice(-1024);
    for (let pLen = 20; pLen <= 256; pLen += 1) {
      if (tail.length < pLen * 3) continue;
      const period = tail.slice(-pLen);
      if (tail.endsWith(period + period + period)) {
        return true;
      }
    }

    // 3. Check 3 consecutive identical sentences (>= 25 chars)
    const sentences = text.split(/(?<=[.!?])\s+/).map(function (s) { return s.trim(); }).filter(function (s) { return s.length >= 25; });
    for (let index = 2; index < sentences.length; index += 1) {
      const a = sentences[index - 2];
      const b = sentences[index - 1];
      const c = sentences[index];
      if (a && a === b && b === c) return true;
    }

    return false;
  }

  const TOOL_ICONS = {
    web_search: "🔍",
    host_cli: "💻",
    docker_sandbox: "🐳",
    ocr: "👁️",
  };

  function toolIcon(name) {
    return TOOL_ICONS[name] || "🛠️";
  }

  function renderToolCall(container, payload) {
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

  function updateToolCall(block, payload) {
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

  function renderFinishNote(container, kind, text, onContinue) {
    const note = document.createElement("div");
    note.className = "finish-note " + kind;
    const label = document.createElement("span");
    label.textContent = text;
    note.appendChild(label);
    if (onContinue) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = "click to continue";
      button.addEventListener("click", onContinue);
      note.appendChild(button);
    }
    container.appendChild(note);
    return note;
  }

  /* ---------------------------------------------------------------- sidebar */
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
      if (state.ttsEnabled && assistant.content) {
        speakText(assistant.content);
      }
      renderThreads();
    }
  }

  function renderUniverses(universes) {
    el.universeList.innerHTML = "";
    universes.forEach(function (universe) {
      const button = document.createElement("button");
      button.className = "universe-item";
      button.dataset.universe = universe;
      button.innerHTML = '<i class="universe-dot"></i><span class="universe-name"></span>';
      button.querySelector(".universe-name").textContent = universe;
      button.addEventListener("click", function () {
        setUniverse(universe);
        if (window.innerWidth <= 860) toggleSidebar(false);
      });
      el.universeList.appendChild(button);
    });
    if (!universes.includes(state.universe)) setUniverse(universes[0] || "univ-default");
    else setUniverse(state.universe, { silentTag: true });
  }

  function toggleSidebar(open) {
    const isOpen = open === undefined ? !el.sidebar.classList.contains("open") : open;
    el.sidebar.classList.toggle("open", isOpen);
    el.scrim.classList.toggle("open", isOpen);
  }

  el.menuBtn.addEventListener("click", function () { toggleSidebar(); });
  el.scrim.addEventListener("click", function () { toggleSidebar(false); });

  el.universesToggle.addEventListener("click", function () {
    const collapsed = el.universesBody.classList.toggle("collapsed");
    el.universesToggle.textContent = collapsed ? "▸" : "▾";
    el.universesToggle.title = collapsed ? "Expand universes" : "Collapse universes";
  });

  el.newChat.addEventListener("click", function () {
    createThread();
    resetServerBuffer();
  });

  if (el.threadSearchInput) {
    el.threadSearchInput.addEventListener("input", function () {
      state.searchQuery = el.threadSearchInput.value;
      renderThreads();
    });

    el.threadSearchInput.addEventListener("keydown", function (event) {
      if (event.key === "Escape") {
        el.threadSearchInput.value = "";
        state.searchQuery = "";
        renderThreads();
        el.threadSearchInput.blur();
      }
    });
  }

  if (el.threadSearchClear) {
    el.threadSearchClear.addEventListener("click", function () {
      el.threadSearchInput.value = "";
      state.searchQuery = "";
      renderThreads();
      el.threadSearchInput.focus();
    });
  }

  window.addEventListener("keydown", function (event) {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      if (window.innerWidth <= 860) toggleSidebar(true);
      if (el.threadSearchInput) {
        el.threadSearchInput.focus();
        el.threadSearchInput.select();
      }
    }
  });

  el.lengthPreset.addEventListener("change", function () {
    const thread = activeThread();
    if (thread) {
      thread.max_tokens = parseInt(el.lengthPreset.value, 10);
      saveThreads();
      syncThreadToServer(thread);
    }
  });

  async function resetServerBuffer() {
    try {
      await fetch("/api/universes/" + encodeURIComponent(state.universe) + "/reset", {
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
      const response = await fetch("/api/universes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ universe_id: universe }),
      });
      if (!response.ok) throw new Error("creation failed");
      const payload = await response.json();
      renderUniverses(payload.universes || []);
      setUniverse(universe);
    } catch (error) {
      setUniverse(universe);
      refreshUniverses();
    }
  });

  el.universeInput.addEventListener("keydown", function (event) {
    if (event.key === "Enter") {
      event.preventDefault();
      el.universeAdd.click();
    }
  });

  /* ---------------------------------------------------------------- uploads & attachments */
  function renderAttachmentPreview() {
    if (!state.pendingAttachments.length) {
      el.attachmentsPreview.innerHTML = "";
      el.attachmentsPreview.style.display = "none";
      return;
    }
    el.attachmentsPreview.innerHTML = "";
    el.attachmentsPreview.style.display = "flex";

    state.pendingAttachments.forEach(function (att, idx) {
      const chip = document.createElement("div");
      chip.className = "att-chip " + (att.file_type === "image" ? "is-image" : "");

      if (att.file_type === "image") {
        const thumb = document.createElement("img");
        thumb.className = "att-thumb";
        thumb.src = att.url;
        thumb.alt = att.filename;
        chip.appendChild(thumb);
      } else {
        const icon = document.createElement("span");
        icon.textContent = "📄";
        chip.appendChild(icon);
      }

      const info = document.createElement("div");
      info.className = "att-info";
      info.innerHTML = '<span class="att-title">' + escapeHtml(att.filename) + '</span>' +
        '<span class="att-meta"><span>' + formatBytes(att.size_bytes) + '</span>' +
        (att.ocr_available ? '<span class="att-badge">OCR Ready</span>' : '') + '</span>';
      chip.appendChild(info);

      if (att.ocr_available) {
        const ocrBtn = document.createElement("button");
        ocrBtn.className = "att-ocr-btn";
        ocrBtn.type = "button";
        ocrBtn.title = att.content_snippet ? "Text automatically extracted via OCR" : "Extract text from image using local Tesseract OCR";
        ocrBtn.textContent = att.content_snippet ? "✓ Extracted" : "⚡ OCR";
        ocrBtn.addEventListener("click", function () {
          executeQuickOcr(att, ocrBtn);
        });
        chip.appendChild(ocrBtn);
      }

      const closeBtn = document.createElement("button");
      closeBtn.className = "att-close-btn";
      closeBtn.type = "button";
      closeBtn.title = "Remove attachment";
      closeBtn.textContent = "×";
      closeBtn.addEventListener("click", function () {
        state.pendingAttachments.splice(idx, 1);
        renderAttachmentPreview();
      });
      chip.appendChild(closeBtn);

      el.attachmentsPreview.appendChild(chip);
    });
  }

  async function uploadFile(file) {
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        let detail = "HTTP " + response.status;
        try {
          const errData = await response.json();
          if (errData && errData.detail) detail = errData.detail;
        } catch (_) {}
        throw new Error(detail);
      }
      const data = await response.json();
      state.pendingAttachments.push(data);
      renderAttachmentPreview();
    } catch (error) {
      console.error("Upload error:", error);
      alert("Error uploading " + file.name + ": " + error.message);
    }
  }

  async function executeQuickOcr(att, btn) {
    btn.disabled = true;
    btn.textContent = "OCR...";
    try {
      const response = await fetch("/api/tools/execute", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "ocr",
          arguments: { image_path: att.file_path, language: "eng+spa" },
          universe_id: state.universe,
        }),
      });
      const res = await response.json();
      if (res.status === "success" && res.text) {
        att.content_snippet = res.text;
        const current = el.prompt.value.trim();
        const extractedHeader = `[OCR ${att.filename}]:\n${res.text}`;
        el.prompt.value = current ? current + "\n\n" + extractedHeader : extractedHeader;
        autoGrow();
        btn.textContent = "✓ Extracted";
      } else {
        alert("OCR error: " + (res.error || "No text detected"));
        btn.textContent = "⚡ OCR";
        btn.disabled = false;
      }
    } catch (err) {
      alert("OCR request failed: " + err.message);
      btn.textContent = "⚡ OCR";
      btn.disabled = false;
    }
  }

  el.attachBtn.addEventListener("click", function () {
    el.fileInput.click();
  });

  el.fileInput.addEventListener("change", function (e) {
    const files = Array.from(e.target.files || []);
    files.forEach(uploadFile);
    el.fileInput.value = "";
  });

  ["dragenter", "dragover"].forEach(function (eventName) {
    el.composer.addEventListener(eventName, function (e) {
      e.preventDefault();
      e.stopPropagation();
      el.composer.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach(function (eventName) {
    el.composer.addEventListener(eventName, function (e) {
      e.preventDefault();
      e.stopPropagation();
      el.composer.classList.remove("drag-over");
    });
  });

  el.composer.addEventListener("drop", function (e) {
    if (e.dataTransfer && e.dataTransfer.files) {
      Array.from(e.dataTransfer.files).forEach(uploadFile);
    }
  });

  el.prompt.addEventListener("paste", function (e) {
    const items = (e.clipboardData || window.clipboardData).items || [];
    for (let i = 0; i < items.length; i += 1) {
      if (items[i].kind === "file") {
        const file = items[i].getAsFile();
        if (file) {
          uploadFile(file);
          e.preventDefault();
        }
      }
    }
  });

  /* ---------------------------------------------------------------- health */
  async function refreshHealth() {
    try {
      const response = await fetch("/health", { headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error("health check failed");
      const payload = await response.json();
      el.gwStatus.className = "pill online";
      el.gwStatus.innerHTML = '<i class="dot"></i>ONLINE';
      if (payload.model) el.gwModel.textContent = payload.model;
    } catch (error) {
      el.gwStatus.className = "pill offline";
      el.gwStatus.innerHTML = '<i class="dot"></i>OFFLINE';
    }
  }

  async function refreshUniverses() {
    try {
      const response = await fetch("/api/universes", { headers: { Accept: "application/json" } });
      if (!response.ok) return;
      const payload = await response.json();
      renderUniverses(payload.universes || []);
    } catch (error) {
      /* the sidebar keeps the last known list */
    }
  }

  async function refreshStats() {
    try {
      const response = await fetch("/api/graph/stats", { headers: { Accept: "application/json" } });
      if (!response.ok) return;
      const payload = await response.json();
      el.statConcepts.textContent = payload.concepts ?? "—";
      el.statEdges.textContent = payload.correlation_edges ?? "—";
      el.statEvents.textContent = payload.episodic_events ?? "—";
      el.statDecisions.textContent = payload.decisions ?? "—";
    } catch (error) {
      /* stats are advisory */
    }
  }

  /* ---------------------------------------------------------------- chat */
  function scheduleRender(content) {
    if (state.frame) return;
    state.frame = window.requestAnimationFrame(function () {
      state.frame = null;
      renderMath(content);
      enhanceCodeBlocks(content);
      scrollToBottom(false);
    });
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
    setStreaming(true);
    scrollToBottom(true);

    const controller = new AbortController();
    state.controller = controller;
    let loopDetected = false;

    try {
      const response = await fetch("/v1/chat/completions", {
        method: "POST",
        signal: controller.signal,
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
          "X-Synap-Universe": state.universe,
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
      const keepBottom = isNearBottom();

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
            handleFrame(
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
          if (state.controller) state.controller.abort();
          break;
        }
        scrollToBottom(keepBottom);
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
      state.controller = null;
      setStreaming(false);
      assistant.content = content.dataset.raw || "";
      thread.updated_at = Date.now();
      saveThreads();
      syncThreadToServer(thread);
      if (state.ttsEnabled && assistant.content) {
        speakText(assistant.content);
      }
      if (assistant.telemetry) {
        const bar = bubble.querySelector(".telemetry");
        if (!bar) renderTelemetry(bubble, assistant.telemetry);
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
      scrollToBottom(false);
      refreshStats();
      refreshUniverses();
    }
  }

  async function retryAssistantResponse(msgIdx) {
    if (state.streaming) return;
    const thread = activeThread();
    if (!thread || !thread.messages.length) return;

    let targetIdx = typeof msgIdx === "number" ? msgIdx : -1;
    if (targetIdx < 0 || targetIdx >= thread.messages.length) {
      for (let i = thread.messages.length - 1; i >= 0; i--) {
        if (thread.messages[i].role === "assistant") {
          targetIdx = i;
          break;
        }
      }
    }
    if (targetIdx < 0) return;

    // Truncate thread to targetIdx
    thread.messages = thread.messages.slice(0, targetIdx);

    const assistant = {
      role: "assistant",
      content: "",
      warnings: [],
      telemetry: null,
      finish_reason: null,
      stopped_reason: null,
    };
    thread.messages.push(assistant);
    thread.updated_at = Date.now();
    state.messages = thread.messages;
    saveThreads();
    syncThreadToServer(thread);

    renderConversation();

    const nodes = el.threadView.querySelectorAll(".msg.assistant");
    const node = nodes[nodes.length - 1];
    if (node) {
      await streamAssistantTurn(thread, assistant, node);
    }
  }

  async function executeEditUserMessage(msgIdx, newText) {
    if (state.streaming) return;
    const thread = activeThread();
    if (!thread || msgIdx < 0 || msgIdx >= thread.messages.length) return;

    const oldMsg = thread.messages[msgIdx];
    thread.messages = thread.messages.slice(0, msgIdx);

    let promptWithAttachments = newText.trim();
    if (oldMsg.attachments && oldMsg.attachments.length) {
      const parts = [];
      oldMsg.attachments.forEach(function (att) {
        if (att.file_type === "image") {
          let imgBlock = "[Attached Image: " + att.file_path + " (" + att.filename + ")]";
          if (att.content_snippet && att.content_snippet.trim()) {
            imgBlock += "\n[Extracted Text via OCR]:\n```\n" + att.content_snippet.trim() + "\n```";
          }
          parts.push(imgBlock);
        } else if (att.file_type === "text") {
          parts.push("[Attached File: " + att.filename + "]\n```\n" + (att.content_snippet || "") + "\n```");
        } else {
          parts.push("[Attached File: " + att.file_path + " (" + att.filename + ")]");
        }
      });
      const defaultInstruction = "Por favor analiza y describe detalladamente el contenido de los archivos adjuntos.";
      promptWithAttachments = parts.join("\n\n") + "\n\n" + (newText.trim() || defaultInstruction);
    }

    const userMessage = {
      role: "user",
      content: promptWithAttachments,
      display_content: newText.trim() || (oldMsg.attachments && oldMsg.attachments.length ? "Analizar archivo(s) adjunto(s)" : ""),
      attachments: oldMsg.attachments || [],
      telemetry: null,
    };
    thread.messages.push(userMessage);

    const assistant = {
      role: "assistant",
      content: "",
      warnings: [],
      telemetry: null,
      finish_reason: null,
      stopped_reason: null,
    };
    thread.messages.push(assistant);
    thread.updated_at = Date.now();
    state.messages = thread.messages;
    saveThreads();
    syncThreadToServer(thread);

    renderConversation();

    const nodes = el.threadView.querySelectorAll(".msg.assistant");
    const node = nodes[nodes.length - 1];
    if (node) {
      await streamAssistantTurn(thread, assistant, node);
    }
  }

  /* ---------------------------------------------------------------- slash commands */
  const SLASH_COMMANDS = [
    {
      cmd: "/goal",
      args: "<objetivo>",
      desc: "Despachar objetivo autónomo con auditoría en disco y workers",
      template: "/goal ",
    },
    {
      cmd: "/cluster",
      args: "",
      desc: "Diagnóstico en vivo de GPU Master (:8081), CPU Pool (:8082) y VRAM",
      template: "/cluster",
    },
    {
      cmd: "/stats",
      args: "",
      desc: "Métricas del grafo cognitivo (conceptos, edges, decisiones)",
      template: "/stats",
    },
    {
      cmd: "/fork",
      args: "[nombre]",
      desc: "Bifurcar el universo de razonamiento actual",
      template: "/fork ",
    },
    {
      cmd: "/clear",
      args: "",
      desc: "Limpiar la conversación activa del hilo actual",
      template: "/clear",
    },
    {
      cmd: "/help",
      args: "",
      desc: "Mostrar la lista de comandos disponibles y sintaxis",
      template: "/help",
    },
  ];

  let slashSelectedIndex = 0;
  let activeSlashFiltered = [];

  function updateSlashMenu() {
    if (!el.slashMenu || !el.prompt) return;
    const val = el.prompt.value;
    if (val.startsWith("/") && !val.includes(" ")) {
      const query = val.toLowerCase();
      activeSlashFiltered = SLASH_COMMANDS.filter(function (item) {
        return item.cmd.toLowerCase().startsWith(query);
      });
      if (!activeSlashFiltered.length) {
        el.slashMenu.style.display = "none";
        return;
      }
      slashSelectedIndex = Math.min(slashSelectedIndex, activeSlashFiltered.length - 1);
      if (slashSelectedIndex < 0) slashSelectedIndex = 0;

      let html = '<div class="slash-menu-header"><span>Comandos Synap</span><span class="slash-hint">↑↓ navegar · Tab/Enter autocompletar</span></div>';
      html += activeSlashFiltered.map(function (item, idx) {
        const isSel = idx === slashSelectedIndex ? "selected" : "";
        return (
          '<div class="slash-item ' + isSel + '" data-index="' + idx + '">' +
          '<span class="slash-cmd">' + escapeHtml(item.cmd) + '</span>' +
          '<span class="slash-desc">' + escapeHtml(item.desc) + '</span>' +
          '<span class="slash-hint">' + escapeHtml(item.args) + '</span>' +
          '</div>'
        );
      }).join("");
      el.slashMenu.innerHTML = html;
      el.slashMenu.style.display = "block";

      Array.prototype.forEach.call(el.slashMenu.querySelectorAll(".slash-item"), function (itemNode) {
        itemNode.addEventListener("click", function () {
          const idx = parseInt(itemNode.dataset.index, 10);
          selectSlashItem(idx);
        });
      });
    } else {
      el.slashMenu.style.display = "none";
    }
  }

  function selectSlashItem(idx) {
    if (!activeSlashFiltered[idx]) return;
    const item = activeSlashFiltered[idx];
    el.prompt.value = item.template;
    el.slashMenu.style.display = "none";
    el.prompt.focus();
    autoGrow();
  }

  async function showClusterStatus(thread, assistant, node) {
    const content = node.querySelector(".content");
    content.innerHTML = '<div style="font-family:var(--mono);font-size:12px;color:var(--accent)">Consultando estado del cluster...</div>';
    try {
      const resp = await fetch("/api/cluster/status");
      const data = await resp.json();
      const gpu = data.gpu_master || {};
      const cpu = data.cpu_pool || {};
      let md = "### 🖥️ Synap Cognitive Cluster Status\n\n";
      md += "| Componente | Dispositivo | Estado | Detalles |\n";
      md += "| :--- | :--- | :--- | :--- |\n";
      md += "| **GPU Master** | " + (gpu.device || "RTX 4060 Ti") + " | " + (gpu.online ? "🟢 ONLINE" : "🔴 OFFLINE") + " | " + gpu.model + " (" + gpu.endpoint + ") |\n";
      md += "| **CPU Worker Pool** | " + (cpu.device || "Ryzen 9 9950X") + " | " + (cpu.online ? "🟢 ONLINE" : "🔴 OFFLINE") + " | " + cpu.model + " (" + (cpu.slots ? cpu.slots.length : 4) + " slots, " + cpu.endpoint + ") |\n\n";
      if (cpu.slots && cpu.slots.length) {
        md += "#### Slots de CPU en Ejecución\n";
        cpu.slots.forEach(function(s) {
          md += "- **Slot " + s.id + ":** " + (s.is_processing ? "⚡ *Procesando tokens*" : "💤 *Inactivo*") + " (Contexto: " + (s.n_ctx || 8192) + " tokens)\n";
        });
      }
      assistant.content = md;
      content.innerHTML = marked.parse(md);
    } catch (err) {
      assistant.content = "❌ Error consultando el cluster: " + err.message;
      content.innerHTML = marked.parse(assistant.content);
    }
    saveThreads();
  }

  async function showGraphStats(thread, assistant, node) {
    const content = node.querySelector(".content");
    try {
      const resp = await fetch("/api/graph/stats");
      const data = await resp.json();
      let md = "### 🧠 Estadísticas del Grafo Cognitivo (KùzuDB)\n\n";
      md += "- **Conceptos activos:** `" + (data.concepts || 0) + "`\n";
      md += "- **Relaciones y Edges:** `" + (data.correlation_edges || 0) + "`\n";
      md += "- **Eventos episódicos:** `" + (data.episodic_events || 0) + "`\n";
      md += "- **Decisiones arquitectónicas:** `" + (data.decisions || 0) + "`\n";
      assistant.content = md;
      content.innerHTML = marked.parse(md);
    } catch (err) {
      assistant.content = "❌ Error obteniendo estadísticas del grafo: " + err.message;
      content.innerHTML = marked.parse(assistant.content);
    }
    saveThreads();
  }

  function showHelpCard(thread, assistant, node) {
    const content = node.querySelector(".content");
    let md = "### ⚡ Comandos Disponibles en Synap\n\n";
    md += "| Comando | Sintaxis | Descripción |\n";
    md += "| :--- | :--- | :--- |\n";
    SLASH_COMMANDS.forEach(function(c) {
      md += "| `" + c.cmd + "` | `" + c.cmd + (c.args ? " " + c.args : "") + "` | " + c.desc + " |\n";
    });
    md += "\n*Tip: Podés tipear `/` en cualquier momento en el campo de texto para ver el menú desplegable interactivo.*";
    assistant.content = md;
    content.innerHTML = marked.parse(md);
    saveThreads();
  }

  async function streamGoalTurn(thread, assistant, node, fullCmd) {
    const objective = fullCmd.slice(5).trim();
    const content = node.querySelector(".content");

    if (!objective) {
      assistant.content = "⚠️ **Uso incorrecto:** Debes especificar un objetivo.\n\nEjemplo: `/goal escribir en ~/Documents/Calculo1 una guia de estudio de calculo de 10 capitulos`";
      content.innerHTML = marked.parse(assistant.content);
      saveThreads();
      return;
    }

    node.classList.add("streaming");
    setStreaming(true);
    scrollToBottom(true);

    const controller = new AbortController();
    state.controller = controller;

    const card = document.createElement("div");
    card.className = "goal-card";
    card.innerHTML = `
      <div class="goal-header">
        <div>
          <div class="goal-title">🎯 Synap Autonomous Goal Orchestrator</div>
          <div style="font-size:12.5px;color:var(--fg-muted);margin-top:2px;">${escapeHtml(objective)}</div>
        </div>
        <span class="goal-badge active" id="goal-status-badge">DISPATCHING</span>
      </div>
      <div class="goal-progress-container">
        <div class="goal-progress-header">
          <span id="goal-tasks-ratio">Iniciando descomposición...</span>
          <span id="goal-pct-val" style="font-family:var(--mono);font-weight:600">0%</span>
        </div>
        <div class="goal-progress-bar">
          <div class="goal-progress-fill" id="goal-bar-fill" style="width:0%"></div>
        </div>
      </div>
      <div class="goal-telemetry-row">
        <div class="goal-telemetry-item">
          <div class="goal-telemetry-label">Palabras</div>
          <div class="goal-telemetry-val" id="telemetry-words">0</div>
        </div>
        <div class="goal-telemetry-item">
          <div class="goal-telemetry-label">Páginas Est.</div>
          <div class="goal-telemetry-val" id="telemetry-pages">0.0</div>
        </div>
        <div class="goal-telemetry-item">
          <div class="goal-telemetry-label">Velocidad</div>
          <div class="goal-telemetry-val" id="telemetry-speed">0.0 t/s</div>
        </div>
        <div class="goal-telemetry-item">
          <div class="goal-telemetry-label">Tokens</div>
          <div class="goal-telemetry-val" id="telemetry-tokens">0</div>
        </div>
      </div>
      <div style="font-size:11px;font-weight:600;color:var(--fg-dim);text-transform:uppercase;letter-spacing:0.5px;margin:10px 0 4px">Stack Híbrido Cooperativo (GPU Master + CPU Pool)</div>
      <div class="goal-slots-grid" id="goal-slots-container"></div>
      <div class="goal-event-ticker" id="goal-ticker">
        <i class="dot working"></i> <span id="goal-ticker-text">Descomponiendo objetivo en plan de tareas...</span>
      </div>
      <div id="goal-verification-container" style="display:none">
        <div style="font-size:11.5px;font-weight:600;color:var(--fg-dim);text-transform:uppercase;margin:14px 0 6px">Auditoría Determinística de Evidencia en Disco</div>
        <table class="goal-verification-table">
          <thead>
            <tr>
              <th>Archivo</th>
              <th>Estado</th>
              <th>Palabras</th>
              <th>Bytes</th>
              <th>Páginas</th>
            </tr>
          </thead>
          <tbody id="goal-verification-body"></tbody>
        </table>
      </div>
    `;

    content.innerHTML = "";
    content.appendChild(card);

    const badge = card.querySelector("#goal-status-badge");
    const tasksRatio = card.querySelector("#goal-tasks-ratio");
    const pctVal = card.querySelector("#goal-pct-val");
    const barFill = card.querySelector("#goal-bar-fill");
    const telWords = card.querySelector("#telemetry-words");
    const telPages = card.querySelector("#telemetry-pages");
    const telSpeed = card.querySelector("#telemetry-speed");
    const telTokens = card.querySelector("#telemetry-tokens");
    const slotsContainer = card.querySelector("#goal-slots-container");
    const tickerText = card.querySelector("#goal-ticker-text");
    const verifContainer = card.querySelector("#goal-verification-container");
    const verifBody = card.querySelector("#goal-verification-body");

    try {
      const response = await fetch("/api/goal", {
        method: "POST",
        signal: controller.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ objective }),
      });

      if (!response.ok) {
        throw new Error("HTTP " + response.status + ": " + (await response.text()));
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith("data:")) continue;
          const jsonStr = trimmed.slice(5).trim();
          if (!jsonStr) continue;

          let evt;
          try { evt = JSON.parse(jsonStr); } catch (e) { continue; }

          if (evt.type === "plan") {
            badge.textContent = "RUNNING";
            tasksRatio.textContent = "Plan: " + evt.plan.tasks.length + " tareas (" + evt.plan.topic + ")";
            tickerText.textContent = "Plan generado: " + evt.plan.min_total_files + " capítulos requeridos en " + evt.plan.target_dir;
          } else if (evt.type === "snapshot") {
            const pct = Math.min(100, Math.max(0, evt.percent_complete || 0));
            barFill.style.width = pct + "%";
            pctVal.textContent = pct.toFixed(1) + "%";
            tasksRatio.textContent = evt.completed_tasks + " / " + evt.total_tasks + " tareas completadas";
            telWords.textContent = (evt.total_words_written || 0).toLocaleString();
            telPages.textContent = ((evt.total_words_written || 0) / 250).toFixed(1);
            telSpeed.textContent = (evt.current_speed_tok_s || 0).toFixed(1) + " t/s";
            telTokens.textContent = (evt.total_tokens_consumed || 0).toLocaleString();
            if (evt.latest_event) tickerText.textContent = evt.latest_event;

            if (evt.worker_slots && evt.worker_slots.length) {
              slotsContainer.innerHTML = evt.worker_slots.map(function (s) {
                const isWorking = s.state === "working";
                const isDone = s.state === "completed";
                const isErr = s.state === "error";
                const dotClass = isWorking ? "working" : (isDone ? "ok" : (isErr ? "err" : ""));
                const cardClass = isWorking ? "working" : (isDone ? "done" : "");
                return (
                  '<div class="goal-slot-card ' + cardClass + '">' +
                  '<div class="goal-slot-head">' +
                  '<span class="goal-slot-name">' + escapeHtml(s.name) + '</span>' +
                  '<span class="pill" style="font-size:10px"><i class="dot ' + dotClass + '"></i>' + escapeHtml(s.state.toUpperCase()) + '</span>' +
                  '</div>' +
                  '<div class="goal-slot-task" title="' + escapeHtml(s.current_task) + '">' + escapeHtml(s.current_task) + '</div>' +
                  '<div style="font-size:10px;color:var(--fg-dim);margin-top:3px;font-family:var(--mono)">' +
                  s.tokens_processed.toLocaleString() + ' tok · ' + (s.speed_tok_s ? s.speed_tok_s.toFixed(1) + ' t/s' : '—') +
                  '</div>' +
                  '</div>'
                );
              }).join("");
            }
          } else if (evt.type === "complete") {
            barFill.style.width = "100%";
            pctVal.textContent = "100%";
            if (evt.success) {
              badge.textContent = "ACCOMPLISHED";
              badge.className = "goal-badge success";
              tickerText.textContent = "✓ Objetivo completado exitosamente: todas las aserciones determinísticas verificadas en disco.";
            } else {
              badge.textContent = "INCOMPLETE";
              badge.className = "goal-badge";
              tickerText.textContent = "Auditoría finalizada: volumen alcanzado (" + evt.total_words.toLocaleString() + " palabras / " + evt.estimated_pages + " págs).";
            }

            if (evt.verification && evt.verification.details) {
              verifContainer.style.display = "block";
              verifBody.innerHTML = evt.verification.details.map(function (d) {
                const isOk = d.status === "ok";
                const pill = isOk ? '<span class="pill-pass">PASS</span>' : '<span class="pill-warn">UNDER_LENGTH</span>';
                const estP = (d.words / 250).toFixed(1);
                return (
                  '<tr>' +
                  '<td>' + escapeHtml(d.filename) + '</td>' +
                  '<td>' + pill + '</td>' +
                  '<td>' + d.words.toLocaleString() + '</td>' +
                  '<td>' + d.bytes.toLocaleString() + ' B</td>' +
                  '<td>' + estP + '</td>' +
                  '</tr>'
                );
              }).join("");
            }
          } else if (evt.type === "error") {
            badge.textContent = "ERROR";
            badge.className = "goal-badge pill-err";
            tickerText.textContent = "Error durante ejecución: " + evt.error;
          }
          scrollToBottom(false);
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        badge.textContent = "ERROR";
        tickerText.textContent = "Falla de conexión: " + err.message;
      }
    } finally {
      node.classList.remove("streaming");
      setStreaming(false);
      assistant.content = "🎯 **Objetivo ejecutado:** `" + objective + "` (Ver tarjeta de telemetría arriba)";
      saveThreads();
    }
  }

  async function refreshClusterStatus() {
    try {
      const resp = await fetch("/api/cluster/status");
      if (!resp.ok) return;
      const data = await resp.json();
      if (el.pillGpu && data.gpu_master) {
        const dot = el.pillGpu.querySelector(".dot");
        if (dot) dot.className = "dot " + (data.gpu_master.online ? "ok" : "err");
      }
      if (el.pillCpu && data.cpu_pool) {
        const dot = el.pillCpu.querySelector(".dot");
        const anyBusy = data.cpu_pool.slots && data.cpu_pool.slots.some(function (s) { return s.is_processing; });
        if (dot) dot.className = "dot " + (anyBusy ? "working" : (data.cpu_pool.online ? "ok" : "err"));
      }
    } catch (e) {
      /* ignore */
    }
  }
  setInterval(refreshClusterStatus, 8000);

  async function send(text) {
    if (state.streaming || (!text.trim() && !state.pendingAttachments.length)) return;

    const attachments = state.pendingAttachments.slice();
    state.pendingAttachments = [];
    renderAttachmentPreview();

    let thread = activeThread();
    if (!thread) {
      thread = createThread();
    }

    let promptWithAttachments = text.trim();
    if (attachments.length) {
      const parts = [];
      attachments.forEach(function (att) {
        if (att.file_type === "image") {
          let imgBlock = "[Attached Image: " + att.file_path + " (" + att.filename + ")]";
          if (att.content_snippet && att.content_snippet.trim()) {
            imgBlock += "\n[Extracted Text via OCR]:\n```\n" + att.content_snippet.trim() + "\n```";
          }
          parts.push(imgBlock);
        } else if (att.file_type === "text") {
          parts.push("[Attached File: " + att.filename + "]\n```\n" + (att.content_snippet || "") + "\n```");
        } else {
          parts.push("[Attached File: " + att.file_path + " (" + att.filename + ")]");
        }
      });
      const defaultInstruction = "Por favor analiza y describe detalladamente el contenido de los archivos adjuntos.";
      promptWithAttachments = parts.join("\n\n") + "\n\n" + (text.trim() || defaultInstruction);
    }

    const userMessage = {
      role: "user",
      content: promptWithAttachments,
      display_content: text.trim() || (attachments.length ? "Analizar archivo(s) adjunto(s)" : ""),
      attachments: attachments,
      telemetry: null,
    };
    thread.messages.push(userMessage);
    const initialTitle = text || (attachments[0] && attachments[0].filename) || "Attached file";
    thread.title = thread.title === "New chat" ? threadTitle(initialTitle) : thread.title;
    thread.updated_at = Date.now();
    state.messages = thread.messages;
    saveThreads();
    syncThreadToServer(thread);
    renderThreads();

    el.empty.style.display = "none";
    const userNode = messageNode(userMessage, thread.messages.length - 1);
    el.threadView.appendChild(userNode);

    const assistant = {
      role: "assistant",
      content: "",
      warnings: [],
      telemetry: null,
      finish_reason: null,
      stopped_reason: null,
    };
    thread.messages.push(assistant);
    const node = messageNode(assistant, thread.messages.length - 1);
    el.threadView.appendChild(node);

    el.prompt.value = "";
    autoGrow();
    if (el.slashMenu) el.slashMenu.style.display = "none";

    const trimmedCmd = text.trim();
    if (trimmedCmd.startsWith("/goal")) {
      await streamGoalTurn(thread, assistant, node, trimmedCmd);
    } else if (trimmedCmd.startsWith("/cluster")) {
      await showClusterStatus(thread, assistant, node);
    } else if (trimmedCmd.startsWith("/stats")) {
      await showGraphStats(thread, assistant, node);
    } else if (trimmedCmd.startsWith("/help")) {
      showHelpCard(thread, assistant, node);
    } else if (trimmedCmd.startsWith("/clear")) {
      thread.messages = [];
      saveThreads();
      renderConversation();
    } else {
      await streamAssistantTurn(thread, assistant, node);
    }
  }

  function generationBudget() {
    const value = parseInt(el.lengthPreset.value, 10);
    return Number.isFinite(value) && value !== 0 ? value : -1;
  }

  function continueGeneration(thread) {
    if (state.streaming) return;
    send("Continue exactly where you stopped, without repeating the text you already produced.");
  }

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

  /* ---------------------------------------------------------------- input */
  function autoGrow() {
    el.prompt.style.height = "auto";
    el.prompt.style.height = Math.min(el.prompt.scrollHeight, 210) + "px";
  }

  el.prompt.addEventListener("input", function () {
    autoGrow();
    updateSlashMenu();
  });
  el.prompt.addEventListener("keydown", function (event) {
    if (el.slashMenu && el.slashMenu.style.display !== "none" && activeSlashFiltered.length > 0) {
      if (event.key === "ArrowDown") {
        event.preventDefault();
        slashSelectedIndex = (slashSelectedIndex + 1) % activeSlashFiltered.length;
        updateSlashMenu();
        return;
      }
      if (event.key === "ArrowUp") {
        event.preventDefault();
        slashSelectedIndex = (slashSelectedIndex - 1 + activeSlashFiltered.length) % activeSlashFiltered.length;
        updateSlashMenu();
        return;
      }
      if (event.key === "Tab" || (event.key === "Enter" && !event.shiftKey)) {
        if (el.prompt.value.startsWith("/") && !el.prompt.value.includes(" ")) {
          event.preventDefault();
          selectSlashItem(slashSelectedIndex);
          return;
        }
      }
      if (event.key === "Escape") {
        el.slashMenu.style.display = "none";
        return;
      }
    }
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      send(el.prompt.value);
    }
  });

  document.addEventListener("click", function (e) {
    if (el.slashMenu && el.composer && !el.composer.contains(e.target)) {
      el.slashMenu.style.display = "none";
    }
  });

  el.sendBtn.addEventListener("click", function () {
    if (state.streaming) {
      if (state.controller) state.controller.abort();
      return;
    }
    send(el.prompt.value);
  });

  Array.prototype.forEach.call(el.chips.children, function (chip) {
    chip.addEventListener("click", function () {
      el.prompt.value = chip.textContent;
      autoGrow();
      send(chip.textContent);
    });
  });

  /* ---------------------------------------------------------------- sensory audio (STT / TTS) */
  let audioPlayer = null;
  let mediaRecorder = null;
  let audioChunks = [];
  let isRecording = false;

  async function speakText(text, voice = "af_heart") {
    if (!text || !text.trim()) return;
    const cleanText = text
      .replace(/```[\s\S]*?```/g, "")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/[#*_~>│─╭╰]/g, "")
      .trim();
    if (!cleanText) return;

    try {
      if (audioPlayer) {
        audioPlayer.pause();
        audioPlayer = null;
      }
      const resp = await fetch("/api/audio/synthesize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: cleanText.slice(0, 600), voice: voice, lang: "es" })
      });
      if (!resp.ok) return;
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      audioPlayer = new Audio(url);
      audioPlayer.play();
    } catch (err) {
      console.warn("Speech synthesis error:", err);
    }
  }

  async function toggleRecording() {
    if (isRecording) {
      if (mediaRecorder && mediaRecorder.state !== "inactive") {
        mediaRecorder.stop();
      }
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioChunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = function (e) {
        if (e.data.size > 0) audioChunks.push(e.data);
      };
      mediaRecorder.onstop = async function () {
        stream.getTracks().forEach(function (t) { t.stop(); });
        isRecording = false;
        if (el.micBtn) {
          el.micBtn.classList.remove("recording");
          el.micBtn.title = "Speak to Synap (Faster-Whisper STT)";
        }
        if (!audioChunks.length) return;

        const audioBlob = new Blob(audioChunks, { type: "audio/webm" });
        el.connStatus.innerHTML = '<i class="dot"></i>TRANSCRIBING';
        el.connStatus.className = "pill";

        try {
          const resp = await fetch("/api/audio/transcribe", {
            method: "POST",
            headers: { "Content-Type": "audio/webm" },
            body: audioBlob
          });
          const data = await resp.json();
          if (data && data.text) {
            el.prompt.value = (el.prompt.value ? el.prompt.value + " " : "") + data.text;
            autoGrow();
            el.prompt.focus();
          }
        } catch (err) {
          console.error("Transcription error:", err);
        } finally {
          setStreaming(false);
        }
      };

      mediaRecorder.start();
      isRecording = true;
      if (el.micBtn) {
        el.micBtn.classList.add("recording");
        el.micBtn.title = "Listening... Click to stop";
      }
      el.connStatus.innerHTML = '<i class="dot"></i>LISTENING';
      el.connStatus.className = "pill";
    } catch (err) {
      alert("Microphone access denied or not available: " + (err && err.message ? err.message : err));
    }
  }

  if (el.micBtn) {
    el.micBtn.addEventListener("click", toggleRecording);
  }

  if (el.ttsToggleBtn) {
    el.ttsToggleBtn.addEventListener("click", function () {
      state.ttsEnabled = !state.ttsEnabled;
      el.ttsToggleBtn.classList.toggle("active", state.ttsEnabled);
      el.ttsToggleBtn.title = state.ttsEnabled
        ? "Voice Output Active (Kokoro-82M) — Click to Mute"
        : "Voice Output Muted — Click to Enable (Kokoro-82M)";
    });
  }

  /* ---------------------------------------------------------------- boot */
  loadThreads();
  if (state.threads.length) {
    const latest = state.threads[0];
    state.activeThreadId = latest.id;
    state.messages = latest.messages;
    if (latest.universe_id) state.universe = latest.universe_id;
    el.lengthPreset.value = latest.max_tokens !== undefined ? String(latest.max_tokens) : "-1";
  } else {
    createThread();
  }
  renderThreads();
  renderConversation();
  syncThreadsFromServer();
  refreshHealth();
  refreshUniverses();
  refreshStats();
  refreshClusterStatus();
  setInterval(refreshHealth, 15000);
  setInterval(refreshStats, 10000);
  setInterval(refreshClusterStatus, 8000);
  el.prompt.focus();
})();
