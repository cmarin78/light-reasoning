/* Display formatting shared by the web UI. */

import { escapeHtml } from "./markdown.js";

export const TOOL_ICONS = {
  web_search: "🔍",
  host_cli: "💻",
  docker_sandbox: "🐳",
  ocr: "👁️",
};

export function toolIcon(name) {
  return TOOL_ICONS[name] || "🛠️";
}

export function formatBytes(bytes) {
  if (!bytes || bytes < 1024) return (bytes || 0) + " B";
  if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / 1048576).toFixed(1) + " MB";
}

export function highlightText(text, query) {
  if (!query) return escapeHtml(text);
  const escapedText = escapeHtml(text);
  const escapedQuery = escapeHtml(query.trim());
  if (!escapedQuery) return escapedText;
  const regex = new RegExp(
    "(" + escapedQuery.replace(/[-/\\^$*+?.()|[\]{}]/g, "\\$&") + ")",
    "gi"
  );
  return escapedText.replace(regex, '<mark class="thread-highlight">$1</mark>');
}
