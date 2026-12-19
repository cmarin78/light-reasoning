/* Thread persistence and message normalization for the web UI. */

export const STORAGE_KEY = "synap_chat_threads";
export const TITLE_LIMIT = 28;

export function int(value) {
  const parsed = parseInt(value, 10);
  return Number.isFinite(parsed) ? parsed : 0;
}

export function isThread(candidate) {
  return (
    candidate &&
    typeof candidate.id === "string" &&
    typeof candidate.universe_id === "string" &&
    Array.isArray(candidate.messages)
  );
}

export function normalizeMessage(message) {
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

export function loadStoredThreads(storage = window.localStorage) {
  try {
    const raw = storage.getItem(STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    const threads = Array.isArray(parsed) ? parsed.filter(isThread) : [];
    threads.forEach(function (thread) {
      thread.messages = (thread.messages || []).map(normalizeMessage);
      if (!thread.title) thread.title = "New chat";
    });
    return threads;
  } catch (error) {
    return [];
  }
}

export function saveStoredThreads(threads, storage = window.localStorage) {
  try {
    storage.setItem(STORAGE_KEY, JSON.stringify(threads));
  } catch (error) {
    /* storage may be unavailable (private mode) */
  }
}

export function threadTitle(text) {
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (!clean) return "New chat";
  return clean.length > TITLE_LIMIT ? clean.slice(0, TITLE_LIMIT) + "…" : clean;
}

export async function fetchThread(threadId, universeId) {
  try {
    const response = await fetch("/api/threads/" + encodeURIComponent(threadId), {
      headers: { Accept: "application/json" },
    });
    if (!response.ok) return null;
    const payload = await response.json();
    if (!payload || !Array.isArray(payload.messages)) return null;
    return {
      id: String(payload.id || threadId),
      universe_id: String(payload.universe_id || universeId),
      title: String(payload.title || "New chat"),
      messages: payload.messages.map(normalizeMessage),
      created_at: int(payload.created_at),
      updated_at: int(payload.updated_at),
    };
  } catch (error) {
    return null;
  }
}

export async function syncThreadToServer(thread) {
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

export async function deleteThreadOnServer(threadId) {
  try {
    await fetch("/api/threads/" + encodeURIComponent(threadId), {
      method: "DELETE",
      headers: { Accept: "application/json" },
    });
  } catch (error) {
    /* the deletion is retried on the next synchronisation */
  }
}

export function groupThreads(threads) {
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startOfYesterday = startOfToday - 86400000;
  const groups = { Today: [], Yesterday: [], Previous: [] };
  threads.forEach(function (thread) {
    const stamp = thread.updated_at || thread.created_at || 0;
    if (stamp >= startOfToday) groups.Today.push(thread);
    else if (stamp >= startOfYesterday) groups.Yesterday.push(thread);
    else groups.Previous.push(thread);
  });
  return groups;
}
