/* Marked configuration: escape raw HTML and only allow safe link targets. */

import { escapeHtml } from "../markdown.js";

export function configureMarked() {
  if (window.marked) {
    marked.setOptions({ gfm: true, breaks: true });
    marked.use({
      renderer: {
        html(token) {
          const text = typeof token === "string" ? token : (token && token.text) || "";
          return escapeHtml(text);
        },
        link(arg1, arg2, arg3) {
          let href = "";
          let title = "";
          let text = "";
          if (typeof arg1 === "object" && arg1 !== null) {
            href = String(arg1.href || "").trim();
            title = String(arg1.title || "").trim();
            text = String(arg1.text || arg1.raw || href).trim();
          } else {
            href = String(arg1 || "").trim();
            title = String(arg2 || "").trim();
            text = String(arg3 || href).trim();
          }
          const safe = /^(https?:|mailto:|#|\/)/i.test(href) ? href : "#";
          return '<a href="' + escapeHtml(safe) + '" target="_blank" rel="noopener noreferrer"' +
            (title ? ' title="' + escapeHtml(title) + '"' : "") + ">" + escapeHtml(text || href || "link") + "</a>";
        },
      },
    });
  }
}
