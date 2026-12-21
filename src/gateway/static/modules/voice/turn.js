/* One spoken turn of the voice dialogue: listen, perceive, stream, speak. */

import { extractEmergingData } from "../emerging.js";
import { transcribeAudio } from "./stt.js";

function systemPrompt(identityClause) {
  return `Sos Synap en modo voz interactivo${identityClause}. Habla en español rioplatense cálido, fluido, conciso y 100% humano. NUNCA dictes URLs, ni 'hache te te pe', ni 'www', ni barras, ni viñetas, ni listas numeradas. Si mencionas una web o servicio, nombrala naturalmente (ej: 'en la web del Servicio Meteorológico' o 'en GitHub'). Responde en prosa hablada continua de 2 a 3 oraciones sin rodeos.`;
}

export function createTurn({
  setState,
  captionUser,
  captionSynap,
  identity,
  scenePerception,
  chatStream,
  speechQueue,
  emergingCardsRenderer,
  onLastText,
  onFinish,
  report,
}) {
  async function handleAudio(audioBlob) {
    if (!audioBlob || !audioBlob.size) {
      setState("idle");
      return;
    }

    setState("thinking");
    speechQueue.reset();

    try {
      // 1. Transcribe via Faster-Whisper; an empty hint lets it auto-detect
      const transcription = await transcribeAudio(audioBlob);
      if (!transcription.ok) {
        captionUser.textContent =
          "(No pude transcribir el audio: " + transcription.status + ")";
        setState("idle");
        return;
      }
      const userText = transcription.text;

      if (!userText.trim()) {
        captionUser.textContent = "(No se detectó voz clara)";
        setState("idle");
        return;
      }

      let userPrompt = userText;

      // 1.5. Multimodal Scene Perception if user asks about what's visible
      userPrompt = await scenePerception.augmentPrompt(userText, userPrompt);

      captionUser.textContent = `"${userText}"`;

      // 2. Query Synap via Gateway Chat. The SSE reply is consumed frame by
      // frame so the first sentence is spoken while the rest is generated.
      const chatHeaders = {
        "Content-Type": "application/json",
        "X-Synap-Universe": "univ-default",
      };
      const activeUserName = identity.currentUserName();
      if (activeUserName) {
        chatHeaders["X-Synap-User-Name"] = activeUserName;
      }

      // The identity is optional: with no name the assistant simply speaks as
      // Synap, never as a person baked into the prompt.
      const identityClause = activeUserName
        ? ` conversando con ${activeUserName}`
        : "";
      const messages = [
        {
          role: "system",
          content: systemPrompt(identityClause),
        },
        { role: "user", content: userPrompt },
      ];

      const synapReply = await chatStream.streamReply(messages, chatHeaders);
      if (synapReply === null) {
        // The gateway rejected the turn: its HTTP status is already shown.
        onFinish(false);
        return;
      }

      onLastText(synapReply);
      captionSynap.textContent = synapReply;

      // 2.5. Extract and render Emerging Data Cards (Links, Citations, Code)
      emergingCardsRenderer.renderEmergingCards(extractEmergingData(synapReply));

      // 3. The speech queue synthesizes and plays each chunk as it was
      // produced; wait for it before returning to idle.
      await speechQueue.wait();
      onFinish(true);
    } catch (err) {
      if (err && err.name === "AbortError") {
        // interrupt() already reset the UI: do not report it as an error.
        onFinish(true);
        return;
      }
      report("Voice turn error:", err);
      captionSynap.textContent = "Error al procesar: " + err.message;
      onFinish(false);
    }
  }

  return { handleAudio };
}
