/* Text-to-speech playback of the web UI. */

/**
 * Request synthesized audio from the gateway.
 *
 * Shared by the chat SPA and the voice dialogue so both speak through one
 * implementation. Resolves to `{ ok, status, blob }`; a rejected request keeps
 * its HTTP status instead of throwing, so each caller decides how to report it.
 */
export async function synthesizeSpeech({ text, voice = "af_heart", lang = "es", speed }) {
  const body = { text, voice, lang };
  if (speed !== undefined) body.speed = speed;
  const resp = await fetch("/api/audio/synthesize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) return { ok: false, status: resp.status, blob: null };
  return { ok: true, status: resp.status, blob: await resp.blob() };
}

export function createSpeechOutput() {
  let player = null;

  async function speak(text, voice = "af_heart") {
    if (!text || !text.trim()) return;
    const cleanText = text
      .replace(/```[\s\S]*?```/g, "")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/[#*_~>│─╭╰]/g, "")
      .trim();
    if (!cleanText) return;

    try {
      if (player) {
        player.pause();
        player = null;
      }
      const result = await synthesizeSpeech({
        text: cleanText.slice(0, 600),
        voice: voice,
        lang: "es",
      });
      if (!result.ok) return;
      const url = URL.createObjectURL(result.blob);
      player = new Audio(url);
      player.play();
    } catch (err) {
      console.warn("Speech synthesis error:", err);
    }
  }

  function stop() {
    if (player) {
      player.pause();
      player = null;
    }
  }

  return { speak, stop };
}
