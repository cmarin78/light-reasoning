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
