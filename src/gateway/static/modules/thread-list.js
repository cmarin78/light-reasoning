/* Thread list rendering of the web UI. */

export function createThreadList({
  el,
  state,
  escapeHtml,
  highlightText,
  groupThreads,
  searchThreads,
  selectThread,
  deleteThread,
}) {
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

    const groups = groupThreads(state.threads);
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

  return { renderThreads };
}
