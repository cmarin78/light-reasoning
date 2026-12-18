/* Composer state of the web UI: input growth and streaming indicators. */

const STOP_ICON =
  '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>';

export function createComposer({ state, el }) {
  // The send icon is whatever the page shipped, captured before it changes.
  const sendIcon = el.sendBtn.innerHTML;

  function autoGrow() {
    el.prompt.style.height = "auto";
    el.prompt.style.height = Math.min(el.prompt.scrollHeight, 210) + "px";
  }

  function setStreaming(streaming) {
    state.streaming = streaming;
    el.sendBtn.disabled = false;
    el.sendBtn.classList.toggle("stop", streaming);
    el.sendBtn.innerHTML = streaming ? STOP_ICON : sendIcon;
    el.connStatus.innerHTML = streaming
      ? '<i class="dot"></i>STREAMING'
      : '<i class="dot"></i>READY';
    el.connStatus.className = streaming ? "pill" : "pill online";
  }

  return { autoGrow, setStreaming };
}
