/* Gateway status pills refreshed from the live endpoints. */

export function createStatusRefresher({ el, renderUniverses }) {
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

  return { refreshClusterStatus, refreshHealth, refreshUniverses, refreshStats };
}
