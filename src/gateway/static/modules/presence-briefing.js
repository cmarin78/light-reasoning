/* Proactive presence briefing of the voice UI. */

export function createPresenceBriefing({
  button,
  caption,
  setState,
  getUser,
  audio,
  isContinuous,
  startListening,
}) {
  async function trigger() {
    setState("thinking");
    caption.textContent = "Preparando briefing proactivo...";
    try {
      const targetUser = getUser() || "Cesar";
      const resp = await fetch(
        `/api/presence/briefing?audio=true&user=${encodeURIComponent(targetUser)}`
      );
      if (!resp.ok) throw new Error("Briefing request failed");

      const b64Text = resp.headers.get("X-Synap-Briefing-Text");
      if (b64Text) {
        try {
          caption.textContent = decodeURIComponent(escape(atob(b64Text)));
        } catch (_) {
          caption.textContent = atob(b64Text);
        }
      }

      const wavBlob = await resp.blob();
      const audioUrl = URL.createObjectURL(wavBlob);

      const current = audio.get();
      if (current) {
        current.pause();
        audio.set(null);
      }

      const briefingAudio = new Audio(audioUrl);
      audio.set(briefingAudio);
      audio.attach(briefingAudio);
      setState("speaking");
      briefingAudio.onended = () => {
        audio.set(null);
        setState("idle");
        if (isContinuous()) {
          setTimeout(startListening, 450);
        }
      };
      await briefingAudio.play();
    } catch (err) {
      console.error("Briefing error:", err);
      caption.textContent = "No se pudo generar el briefing.";
      setState("idle");
    }
  }

  if (button) {
    button.addEventListener("click", trigger);
  }

  return { trigger };
}
