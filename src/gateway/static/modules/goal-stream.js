/* Streaming of an autonomous goal run into its live card. */

export function createGoalStream({
  composer,
  marked,
  saveThreads,
  state,
  streamView,
}) {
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
  composer.setStreaming(true);
  streamView.scrollToBottom(true);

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
        streamView.scrollToBottom(false);
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      badge.textContent = "ERROR";
      tickerText.textContent = "Falla de conexión: " + err.message;
    }
  } finally {
    node.classList.remove("streaming");
    composer.setStreaming(false);
    assistant.content = "🎯 **Objetivo ejecutado:** `" + objective + "` (Ver tarjeta de telemetría arriba)";
    saveThreads();
  }
}

  return { streamGoalTurn };
}
