/* Speech-to-text request of the voice dialogue. */

import { speechLanguage } from "../voice-settings.js";

/**
 * Transcribe a recorded utterance with Faster-Whisper.
 *
 * An empty language hint lets the backend auto-detect. Resolves to
 * `{ ok, status, text }` so the caller can keep showing the exact same
 * messages as before.
 */
export async function transcribeAudio(audioBlob) {
  const languageHint = speechLanguage();
  const transcribeUrl =
    "/api/audio/transcribe" +
    (languageHint ? `?language=${encodeURIComponent(languageHint)}` : "");

  const transResp = await fetch(transcribeUrl, {
    method: "POST",
    headers: { "Content-Type": "audio/webm" },
    body: audioBlob,
  });

  if (!transResp.ok) return { ok: false, status: transResp.status, text: "" };
  const transData = await transResp.json();
  return { ok: true, status: transResp.status, text: transData.text || "" };
}
