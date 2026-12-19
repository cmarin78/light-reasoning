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
