/* SSE consumption of the voice dialogue chat stream. */

import { createSpeechChunker, normalizeForSpeech } from "../speech.js";

/**
 * Ask the gateway for an SSE reply and hand each completed sentence to the
 * speech queue while the rest streams in.
 *
 * Returns the full text, or null when the gateway rejected the turn (its HTTP
 * status is already shown in the caption).
 */
export function createChatStream({ speechQueue, caption }) {
  let chatController = null;

  async function streamReply(messages, chatHeaders) {
    const controller = new AbortController();
    chatController = controller;
    const chunker = createSpeechChunker();
    let fullText = "";

    try {
      const chatResp = await fetch("/v1/chat/completions", {
        method: "POST",
        signal: controller.signal,
        headers: Object.assign({}, chatHeaders, { Accept: "text/event-stream" }),
        body: JSON.stringify({
          model: "synap-reasoning-engine",
          messages: messages,
          stream: true,
          temperature: 0.3,
          max_tokens: 220,
        }),
      });

      if (!chatResp.ok) {
        caption.textContent =
          "No pude obtener respuesta del gateway (" + chatResp.status + ").";
        return null;
      }

      const contentType = chatResp.headers.get("content-type") || "";
      if (!chatResp.body || !contentType.includes("text/event-stream")) {
        // Fallback: the gateway (or a proxy) answered with one JSON body.
        const chatData = await chatResp.json();
        const reply =
          chatData.choices && chatData.choices[0] && chatData.choices[0].message
            ? chatData.choices[0].message.content
            : "No pude procesar la respuesta.";
        fullText = reply || "";
        const chunks = chunker.push(fullText).concat(chunker.flush());
        speechQueue.enqueue(chunks.map(normalizeForSpeech).filter(Boolean));
        return fullText;
      }

      const reader = chatResp.body.getReader();
      const decoder = new TextDecoder();
      let pending = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        pending += decoder.decode(value, { stream: true });

        let boundary = pending.indexOf("\n\n");
        while (boundary !== -1) {
          const frame = pending.slice(0, boundary);
          pending = pending.slice(boundary + 2);
          const payload = frame
            .split("\n")
            .filter((line) => line.startsWith("data:"))
            .map((line) => line.slice(5).trim())
            .join("");
          if (payload && payload !== "[DONE]") {
            let event = null;
            try {
              event = JSON.parse(payload);
            } catch (err) {
              event = null;
            }
            const choice = event && event.choices ? event.choices[0] : null;
            const delta = (choice && choice.delta) || {};
            let changed = false;
            if (delta.reset) {
              // A tool call drops the speculative text streamed so far.
              fullText = typeof delta.content === "string" ? delta.content : "";
              chunker.reset();
              changed = true;
            } else if (typeof delta.content === "string" && delta.content.length) {
              fullText += delta.content;
              speechQueue.enqueue(
                chunker.push(delta.content).map(normalizeForSpeech).filter(Boolean)
              );
              changed = true;
            }
            if (changed) caption.textContent = fullText;
          }
          boundary = pending.indexOf("\n\n");
        }
      }

      speechQueue.enqueue(chunker.flush().map(normalizeForSpeech).filter(Boolean));
      return fullText;
    } finally {
      if (chatController === controller) chatController = null;
    }
  }

  function abort() {
    if (chatController) {
      chatController.abort();
      chatController = null;
    }
  }

  return { streamReply, abort };
}
