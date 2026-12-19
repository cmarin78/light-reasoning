/* Markdown rendering shared by the web UI. */

export function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function inlineMarkdown(text) {
  let value = escapeHtml(text);
  value = value.replace(/`([^`]+)`/g, "<code>$1</code>");
  value = value.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  value = value.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  value = value.replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, function (_, label, url) {
    return '<a href="' + escapeHtml(url) + '" target="_blank" rel="noopener noreferrer">' + escapeHtml(label) + '</a>';
  });
  return value;
}

function fallbackMarkdown(text) {
  const lines = String(text || "").split("\n");
  const out = [];
  let inCode = false;
  let codeLang = "";
  let codeBuffer = [];
  let listType = null;

  const flushList = function () {
    if (listType) {
      out.push("</" + listType + ">");
      listType = null;
    }
  };

  lines.forEach(function (line) {
    const fence = line.match(/^```(\w*)\s*$/);
    if (fence) {
      if (inCode) {
        out.push(
          '<pre><code class="language-' + escapeHtml(codeLang) + '">' +
            escapeHtml(codeBuffer.join("\n")) + "</code></pre>"
        );
        inCode = false;
        codeBuffer = [];
        codeLang = "";
      } else {
        flushList();
        inCode = true;
        codeLang = fence[1] || "";
      }
      return;
    }
    if (inCode) {
      codeBuffer.push(line);
      return;
    }
    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      flushList();
      const level = heading[1].length + 1;
      out.push("<h" + level + ">" + inlineMarkdown(heading[2]) + "</h" + level + ">");
      return;
    }
    const bullet = line.match(/^\s*[-*]\s+(.*)$/);
    const numbered = line.match(/^\s*\d+\.\s+(.*)$/);
    if (bullet || numbered) {
      const wanted = bullet ? "ul" : "ol";
      if (listType !== wanted) {
        flushList();
        listType = wanted;
        out.push("<" + wanted + ">");
      }
      out.push("<li>" + inlineMarkdown((bullet || numbered)[1]) + "</li>");
      return;
    }
    if (!line.trim()) {
      flushList();
      return;
    }
    flushList();
    out.push("<p>" + inlineMarkdown(line) + "</p>");
  });

  if (inCode) {
    out.push("<pre><code>" + escapeHtml(codeBuffer.join("\n")) + "</code></pre>");
  }
  flushList();
  return out.join("\n");
}

/* ---------------------------------------------------------------- math */
// Markdown parsers consume backslash escapes (``\[`` becomes ``[``), which
// would destroy the LaTeX delimiters. The math segments are therefore
// masked before the Markdown pass and restored afterwards.
const MATH_PATTERN = /\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$[^$\n]+?\$/g;
const MATH_MARK = "\uE000";

function maskMath(text) {
  const store = [];
  const masked = String(text || "").replace(MATH_PATTERN, function (match) {
    store.push(match);
    return MATH_MARK + "SYNAPMATH" + (store.length - 1) + MATH_MARK;
  });
  return { masked: masked, store: store };
}

function restoreMath(html, store) {
  if (!store.length) return html;
  const pattern = new RegExp(MATH_MARK + "SYNAPMATH(\\d+)" + MATH_MARK, "g");
  return html.replace(pattern, function (_, index) {
    const value = store[Number(index)];
    return value === undefined ? "" : escapeHtml(value);
  });
}

export function renderMarkdown(text) {
  const extracted = maskMath(text || "");
  const html = window.marked
    ? marked.parse(extracted.masked)
    : fallbackMarkdown(extracted.masked);
  return restoreMath(html, extracted.store);
}
