/* Clipboard helpers shared by the web UI. */

export function copyToClipboard(text, btn) {
  if (!text) return;
  function markCopied() {
    if (!btn) return;
    const origHtml = btn.innerHTML;
    btn.classList.add("copied");
    btn.innerHTML =
      '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#22d3ee" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg> <span>Copiado</span>';
    setTimeout(function () {
      btn.classList.remove("copied");
      btn.innerHTML = origHtml;
    }, 2000);
  }
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(markCopied).catch(function () {
      fallbackCopy(text, markCopied);
    });
  } else {
    fallbackCopy(text, markCopied);
  }
}

function fallbackCopy(text, callback) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  try {
    document.execCommand("copy");
    if (callback) callback();
  } catch (_) {}
  document.body.removeChild(ta);
}
