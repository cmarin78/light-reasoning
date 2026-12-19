/* Slash-command result cards (cluster status, graph stats, help) of the web UI. */

export function createCommandCards({ marked, saveThreads, slashCommands }) {
  async function showClusterStatus(thread, assistant, node) {
    const content = node.querySelector(".content");
    content.innerHTML = '<div style="font-family:var(--mono);font-size:12px;color:var(--accent)">Consultando estado del cluster...</div>';
    try {
      const resp = await fetch("/api/cluster/status");
      const data = await resp.json();
      const gpu = data.gpu_master || {};
      const cpu = data.cpu_pool || {};
      // The gateway reports configured labels or measured values; a missing
      // field is unknown, never a specific machine.
      const gpuDevice = gpu.device || "dispositivo desconocido";
      const cpuDevice = cpu.device || "dispositivo desconocido";
      const gpuModel = gpu.model || "modelo desconocido";
      const cpuModel = cpu.model || "modelo desconocido";
      const gpuEndpoint = gpu.endpoint || "sin endpoint";
      const cpuEndpoint = cpu.endpoint || "sin endpoint";
      const cpuSlotCount = cpu.slots ? cpu.slots.length : "desconocido";
      let md = "### 🖥️ Synap Cognitive Cluster Status\n\n";
      md += "| Componente | Dispositivo | Estado | Detalles |\n";
      md += "| :--- | :--- | :--- | :--- |\n";
      md += "| **GPU Master** | " + gpuDevice + " | " + (gpu.online ? "🟢 ONLINE" : "🔴 OFFLINE") + " | " + gpuModel + " (" + gpuEndpoint + ") |\n";
      md += "| **CPU Worker Pool** | " + cpuDevice + " | " + (cpu.online ? "🟢 ONLINE" : "🔴 OFFLINE") + " | " + cpuModel + " (" + cpuSlotCount + " slots, " + cpuEndpoint + ") |\n\n";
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
    slashCommands.forEach(function(c) {
      md += "| `" + c.cmd + "` | `" + c.cmd + (c.args ? " " + c.args : "") + "` | " + c.desc + " |\n";
    });
    md += "\n*Tip: Podés tipear `/` en cualquier momento en el campo de texto para ver el menú desplegable interactivo.*";
    assistant.content = md;
    content.innerHTML = marked.parse(md);
    saveThreads();
  }

  return { showClusterStatus, showGraphStats, showHelpCard };
}
