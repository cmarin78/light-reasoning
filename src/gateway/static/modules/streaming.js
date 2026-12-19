/* Streaming helpers shared by the web UI. */

export function detectLoop(text) {
  if (!text || text.length < 60) return false;

  // 1. Check 3 consecutive identical non-trivial lines (>= 12 chars)
  const lines = text
    .split("\n")
    .map(function (l) {
      return l.trim();
    })
    .filter(function (l) {
      return l.length >= 12;
    });
  for (let i = 2; i < lines.length; i += 1) {
    if (lines[i] === lines[i - 1] && lines[i - 1] === lines[i - 2]) {
      return true;
    }
  }

  // 2. Check strict consecutive periodic repetition (P + P + P with NO intervening text)
  // Only true generative collapse repeats a 20-256 char block 3 times consecutively.
  const tail = text.slice(-1024);
  for (let pLen = 20; pLen <= 256; pLen += 1) {
    if (tail.length < pLen * 3) continue;
    const period = tail.slice(-pLen);
    if (tail.endsWith(period + period + period)) {
      return true;
    }
  }

  // 3. Check 3 consecutive identical sentences (>= 25 chars)
  const sentences = text
    .split(/(?<=[.!?])\s+/)
    .map(function (s) {
      return s.trim();
    })
    .filter(function (s) {
      return s.length >= 25;
    });
  for (let index = 2; index < sentences.length; index += 1) {
    const a = sentences[index - 2];
    const b = sentences[index - 1];
    const c = sentences[index];
    if (a && a === b && b === c) return true;
  }

  return false;
}
