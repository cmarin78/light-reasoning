/* Text-to-speech synthesis and playback of the voice dialogue. */

import { synthesizeSpeech } from "../speech-output.js";
import { speechLanguage } from "../voice-settings.js";

/**
 * Own the currently played audio element and speak one chunk at a time.
 *
 * The synthesis request itself is shared with the chat SPA through
 * `synthesizeSpeech`; this module only adds the voice-specific parameters and
 * the playback lifecycle (analyser attachment, autoplay recovery).
 */
export function createSpeaker({ voiceSelect, mic, getState, caption, report }) {
  let currentAudio = null;

  function getAudio() {
    return currentAudio;
  }

  function setAudio(element) {
    currentAudio = element;
  }

  function stop() {
    if (currentAudio) {
      currentAudio.pause();
      currentAudio = null;
    }
  }

  async function speakChunk(text) {
    const result = await synthesizeSpeech({
      text,
      voice: voiceSelect.value || undefined,
      lang: speechLanguage() || "es",
      speed: 1.05,
    });
    if (!result.ok) throw new Error("Synthesis failed (" + result.status + ")");

    const audioUrl = URL.createObjectURL(result.blob);
    const audio = new Audio(audioUrl);
    currentAudio = audio;

    mic.attachPlayback(audio);

    await new Promise((resolve) => {
      audio.onended = resolve;
      audio.onerror = () => {
        report("Speech playback error: the audio could not be decoded or played");
        resolve();
      };
      audio.onpause = () => {
        if (getState() !== "speaking") resolve();
      };
      audio.play().catch((err) => {
        // Autoplay policies reject play() without a user gesture: say so
        // instead of silently pretending the reply was spoken.
        report("Speech autoplay blocked:", err);
        caption.textContent =
          "El navegador bloqueó el audio; tocá la pantalla o el botón de voz para habilitarlo.";
        resolve();
      });
    });
    URL.revokeObjectURL(audioUrl);
    if (currentAudio === audio) currentAudio = null;
  }

  return { getAudio, setAudio, speakChunk, stop };
}
