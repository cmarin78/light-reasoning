/* Per-message metadata renderers (dead ends and telemetry) of the web UI. */

export function renderDeadEnds(container, warnings) {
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

export function renderTelemetry(container, meta, universeId) {
  if (!meta) return;
  const bar = document.createElement("div");
  bar.className = "telemetry";
  const cache = meta.prefix_cached ? "hit" : "miss";
  const rows = [
    ["TTFT", (meta.ttft_ms || 0).toFixed(0) + " ms"],
    ["Speed", (meta.tokens_per_sec || 0).toFixed(1) + " tok/s"],
    ["Tokens", String(meta.total_tokens || 0)],
    ["Prefix cache", cache],
    ["Universe", meta.universe_id || universeId],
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
