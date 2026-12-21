/* Speech text utilities shared by the voice UI. */

export function normalizeForSpeech(raw) {
  if (!raw) return "";
  let t = raw
    .replace(/```[\s\S]*?```/g, "El detalle de código podés verlo en pantalla.")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\[([^\]]+)\]\(https?:\/\/[^\)]+\)/g, "$1");

  // Replace bare URLs with natural names
  t = t.replace(/(?:en\s+(?:el\s+enlace\s+)?)?https?:\/\/([^\s\)]+)/gi, (m, domainPath) => {
    const lower = domainPath.toLowerCase();
    if (lower.includes("smn.gob.ar")) return "en el sitio del Servicio Meteorológico";
    if (lower.includes("open-meteo")) return "en el reporte meteorológico";
    if (lower.includes("github.com")) return "en GitHub";
    const cleanDom = domainPath.split("/")[0].replace(/^www\./, "").split(".")[0];
    return `en la web de ${cleanDom.charAt(0).toUpperCase() + cleanDom.slice(1)}`;
  });
  t = t.replace(/\ben\s+en\b/gi, "en");

  // Units, temperatures & common Argentine acronyms
  t = t.replace(/(\d+(?:\.\d+)?)\s*°\s*C\b/g, "$1 grados");
  t = t.replace(/(\d+)\s*%/g, "$1 por ciento");
  t = t.replace(/\bCABA\b/g, "Caba");
  t = t.replace(/\bSMN\b/g, "Servicio Meteorológico");
  t = t.replace(/\bprob\.\s*/gi, "probabilidad de ");
  t = t.replace(/\bm[ií]n(?:\.|\b)\s*/gi, "mínima de ");
  t = t.replace(/\bm[aá]x(?:\.|\b)\s*/gi, "máxima de ");

  // Punctuation, bullets and breath pauses
  t = t.replace(/[•\*\-]\s*/g, "");
  t = t.replace(/\s*\/\s*/g, ", ");
  t = t.replace(/\(([^)]+)\)/g, ", $1, ");
  t = t.replace(/[\*_#~│─╭╰\[\]\<\>|]/g, "");
  t = t.replace(/,\s*,+/g, ",");
  t = t.replace(/\s+([,\.!?:;])/g, "$1");
  return t.replace(/\s+/g, " ").trim();
}

// Incremental sentence chunker shared by the voice dialogue: the SSE reply
// arrives token by token, so each completed sentence is queued for synthesis
// while the rest streams.
export function createSpeechChunker(maxChars = 220) {
  let buffer = "";

  function lastMatch(pattern, text) {
    let match;
    let last = -1;
    while ((match = pattern.exec(text)) !== null) last = match.index + match[0].length;
    return last;
  }

  function nextChunk() {
    while (buffer) {
      const window = buffer.slice(0, maxChars);
      // A finished sentence is spoken right away; anything shorter than a
      // sentence waits, so the reply is not cut into word-sized requests.
      let cut = lastMatch(/[.!?…][)"'”’]?\s/g, window);
      if (cut <= 0 && buffer.length > maxChars) {
        cut = lastMatch(/[,;:]\s/g, window);
        if (cut <= 0) cut = lastMatch(/\s/g, window);
        if (cut <= 0) cut = maxChars;
      }
      if (cut <= 0) return null;
      const chunk = buffer.slice(0, cut).trim();
      buffer = buffer.slice(cut).trim();
      if (chunk) return chunk;
    }
    return null;
  }

  return {
    push(text) {
      buffer += text;
      const chunks = [];
      let chunk;
      while ((chunk = nextChunk())) chunks.push(chunk);
      return chunks;
    },
    flush() {
      const chunks = [];
      let chunk;
      while ((chunk = nextChunk())) chunks.push(chunk);
      if (buffer.trim()) chunks.push(buffer.trim());
      buffer = "";
      return chunks;
    },
    reset() {
      buffer = "";
    },
  };
}

// Speech Output Playback via Kokoro-82M
export function splitSpeechChunks(rawText, maxChars = 220) {
  let remaining = String(rawText).replace(/\s+/g, " ").trim();
  const chunks = [];
  while (remaining.length > maxChars) {
    const window = remaining.slice(0, maxChars);
    let cut = -1;
    for (const pattern of [/[.!?…]\s/g, /[,;:]\s/g, /\s/g]) {
      let match;
      let last = -1;
      while ((match = pattern.exec(window)) !== null) last = match.index + match[0].length;
      if (last > 0) { cut = last; break; }
    }
    if (cut <= 0) cut = maxChars;
    const chunk = remaining.slice(0, cut).trim();
    if (chunk) chunks.push(chunk);
    remaining = remaining.slice(cut).trim();
  }
  if (remaining) chunks.push(remaining);
  return chunks;
}
