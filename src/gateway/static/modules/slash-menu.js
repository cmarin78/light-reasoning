/* Slash-command menu and its command catalogue for the web UI. */

export const SLASH_COMMANDS = [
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


export function createSlashMenu({ menu, prompt, commands, escapeHtml, autoGrow }) {
  let selectedIndex = 0;
  let filtered = [];

  function hide() {
    if (menu) menu.style.display = "none";
  }

  function visible() {
    return !!menu && menu.style.display !== "none" && filtered.length > 0;
  }

  function count() {
    return filtered.length;
  }

  function update() {
    if (!menu || !prompt) return;
    const val = prompt.value;
    if (val.startsWith("/") && !val.includes(" ")) {
      const query = val.toLowerCase();
      filtered = commands.filter(function (item) {
        return item.cmd.toLowerCase().startsWith(query);
      });
      if (!filtered.length) {
        hide();
        return;
      }
      selectedIndex = Math.min(selectedIndex, filtered.length - 1);
      if (selectedIndex < 0) selectedIndex = 0;

      let html = '<div class="slash-menu-header"><span>Comandos Synap</span><span class="slash-hint">↑↓ navegar · Tab/Enter autocompletar</span></div>';
      html += filtered.map(function (item, idx) {
        const isSel = idx === selectedIndex ? "selected" : "";
        return (
          '<div class="slash-item ' + isSel + '" data-index="' + idx + '">' +
          '<span class="slash-cmd">' + escapeHtml(item.cmd) + '</span>' +
          '<span class="slash-desc">' + escapeHtml(item.desc) + '</span>' +
          '<span class="slash-hint">' + escapeHtml(item.args) + '</span>' +
          '</div>'
        );
      }).join("");
      menu.innerHTML = html;
      menu.style.display = "block";

      Array.prototype.forEach.call(menu.querySelectorAll(".slash-item"), function (itemNode) {
        itemNode.addEventListener("click", function () {
          const idx = parseInt(itemNode.dataset.index, 10);
          select(idx);
        });
      });
    } else {
      hide();
    }
  }

  function select(index = selectedIndex) {
    if (!filtered[index]) return;
    const item = filtered[index];
    prompt.value = item.template;
    hide();
    prompt.focus();
    autoGrow();
  }

  function move(delta) {
    if (!filtered.length) return;
    selectedIndex = (selectedIndex + delta + filtered.length) % filtered.length;
    update();
  }

  return { count, hide, move, select, update, visible };
}
