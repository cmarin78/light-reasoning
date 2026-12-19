/* Text-to-speech playback of the web UI. */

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
      const resp = await fetch("/api/audio/synthesize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: cleanText.slice(0, 600), voice: voice, lang: "es" }),
      });
      if (!resp.ok) return;
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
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
