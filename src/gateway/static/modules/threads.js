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
