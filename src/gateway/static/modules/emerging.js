/* Extraction of the emerging data (links and code blocks) of a reply. */

export function extractEmergingData(text) {
  const links = [];
  const codeBlocks = [];

  // 1. Markdown links [title](url)
  const mdLinkRegex = /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g;
  let match;
  while ((match = mdLinkRegex.exec(text)) !== null) {
    links.push({ title: match[1], url: match[2] });
  }

  // 2. Bare URLs
  const bareUrlRegex = /(https?:\/\/[^\s<)]+)/g;
  while ((match = bareUrlRegex.exec(text)) !== null) {
    const url = match[1];
    if (!links.some(l => l.url === url)) {
      try {
        const domain = new URL(url).hostname;
        links.push({ title: domain, url: url });
      } catch (_) {
        links.push({ title: url, url: url });
      }
    }
  }

  // 3. Code blocks ```lang\ncode\n```
  const codeRegex = /```([a-zA-Z0-9_\-\.]*)\n([\s\S]*?)```/g;
  while ((match = codeRegex.exec(text)) !== null) {
    codeBlocks.push({ lang: match[1] || "código", code: match[2].trim() });
  }

  return { links, codeBlocks, fullText: text };
}

export function createEmergingCardsRenderer({ emergingBody, emergingCards, escapeHtml }) {
  function renderEmergingCards(data) {
    emergingBody.innerHTML = "";
    const hasContent = data.links.length > 0 || data.codeBlocks.length > 0;
    if (!hasContent) {
      emergingCards.style.display = "none";
      return;
    }

    data.links.forEach(link => {
      const item = document.createElement("div");
      item.className = "emerging-item";
      item.innerHTML = `
        <a href="${link.url}" target="_blank" rel="noopener noreferrer" class="emerging-link">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>
          ${link.title}
        </a>
        <button class="copy-btn" data-copy="${link.url}">Copiar Enlace</button>
      `;
      emergingBody.appendChild(item);
    });

    data.codeBlocks.forEach(block => {
      const item = document.createElement("div");
      item.style.flexDirection = "column";
      item.style.alignItems = "stretch";
      item.className = "emerging-item";
      item.innerHTML = `
        <div style="display: flex; justify-content: space-between; align-items: center; width: 100%;">
          <span style="font-size: 11px; color: #a1a1aa; text-transform: uppercase;">${block.lang}</span>
          <button class="copy-btn" data-copy="${encodeURIComponent(block.code)}">Copiar Código</button>
        </div>
        <pre class="emerging-code-block"><code>${escapeHtml(block.code)}</code></pre>
      `;
      emergingBody.appendChild(item);
    });

    emergingBody.querySelectorAll(".copy-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const toCopy = btn.getAttribute("data-copy");
        const text = toCopy.includes("%") ? decodeURIComponent(toCopy) : toCopy;
        navigator.clipboard.writeText(text);
        const originalText = btn.textContent;
        btn.textContent = "✓ Copiado!";
        btn.classList.add("copied");
        setTimeout(() => {
          btn.textContent = originalText;
          btn.classList.remove("copied");
        }, 1500);
      });
    });

    emergingCards.style.display = "block";
  }

  // Phonetic speech normalizer for natural human cadence

  return { renderEmergingCards };
}
