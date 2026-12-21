import { normalizeForSpeech } from "./modules/speech.js";
import { createEmergingCardsRenderer, extractEmergingData } from "./modules/emerging.js";
import { escapeHtml } from "./modules/markdown.js";
import { loadSelectedVoice, loadVoices, saveSelectedVoice, speechLanguage } from "./modules/voice-settings.js";
import { createAudioSession } from "./modules/audio-session.js";
import { createPresenceBriefing } from "./modules/presence-briefing.js";
import {
  askForUserName,
  clearStoredUserName,
  loadStoredUserName,
} from "./modules/shell.js";
import { createVoiceState } from "./modules/voice-state.js";
import { createVisionScanner } from "./modules/vision-scanner.js";
import { createOrbRenderer } from "./modules/orb-renderer.js";

(function() {
  "use strict";

  // Elements
  const canvas = document.getElementById("orb-canvas");
  const orbTrigger = document.getElementById("orb-trigger");
  const statePill = document.getElementById("state-pill");
  const stateLabel = document.getElementById("state-label");
  const captionUser = document.getElementById("caption-user");
  const captionSynap = document.getElementById("caption-synap");
  const ambientGlow = document.getElementById("ambient-glow");
  const micToggleBtn = document.getElementById("mic-toggle-btn");
  const interruptBtn = document.getElementById("interrupt-btn");
  const voiceSelect = document.getElementById("voice-select");
  const camToggleBtn = document.getElementById("cam-toggle-btn");
  const webcamBox = document.getElementById("webcam-box");
  const webcamVideo = document.getElementById("webcam-video");

  // State: 'idle' | 'listening' | 'thinking' | 'speaking'
  let currentAudio = null;
  let chatController = null;

  const audioSession = createAudioSession({
    onRecordingReady: (blob) => processSpeechInput(blob),
    onError: (err) => {
      alert("No se pudo acceder al micrófono: " + err.message);
      voiceState.setState("idle");
    },
  });

  // Continuous Hands-Free Dialogue State
  let continuousMode = false;
  let userSpokeInCurrentTurn = false;
  let silenceStartTs = null;
  const continuousToggleBtn = document.getElementById("continuous-toggle-btn");
  const briefingBtn = document.getElementById("briefing-btn");
  const emergingCards = document.getElementById("emerging-cards");
  const emergingBody = document.getElementById("emerging-body");
  const emergingCloseBtn = document.getElementById("emerging-close-btn");
  const copyFullBtn = document.getElementById("copy-full-btn");
  let lastSynapFullText = "";
  // The optional identity is asked at most once per page load: a skipped
  // answer is respected instead of nagging on every turn.
  let identityAsked = false;

  function currentUserName() {
    const recognized = (vision.getActiveUser() || "").trim();
    if (recognized) return recognized;
    const stored = loadStoredUserName();
    if (stored || identityAsked) return stored;
    identityAsked = true;
    return askForUserName();
  }

  // The stored name is local and opt-in: clicking the caption forgets it.
  captionUser.title = "Clic para olvidar tu nombre guardado";
  captionUser.addEventListener("click", () => {
    if (clearStoredUserName()) {
      identityAsked = true;
      captionUser.textContent = "(usuario anónimo)";
    }
  });

  // Load Voices from Gateway
  loadVoices(voiceSelect);
  voiceSelect.addEventListener("change", () => saveSelectedVoice(voiceSelect.value));

  // State Transition Manager
  const voiceState = createVoiceState({
    statePill,
    stateLabel,
    ambientGlow,
    micToggleBtn,
    captionUser,
    captionSynap,
  });

  function handleVoiceActivity(volume) {
    const SPEECH_THRESHOLD = 0.045; // energy threshold for human speech
    const SILENCE_TIMEOUT_MS = 1250; // pause threshold to submit question (1.25s)

    if (volume > SPEECH_THRESHOLD) {
      userSpokeInCurrentTurn = true;
      silenceStartTs = null;
    } else if (userSpokeInCurrentTurn) {
      if (silenceStartTs === null) {
        silenceStartTs = Date.now();
      } else if (Date.now() - silenceStartTs > SILENCE_TIMEOUT_MS) {
        silenceStartTs = null;
        userSpokeInCurrentTurn = false;
        stopListening();
      }
    }
  }

  const orb = createOrbRenderer({
    canvas,
    getState: () => voiceState.getState(),
    getAnalyser: () => audioSession.getAnalyser(),
    isContinuous: () => continuousMode,
    onVolume: handleVoiceActivity,
  });
  orb.renderOrb();

  // Audio Recording (Faster-Whisper STT)
  async function startListening() {
    if (currentAudio) {
      currentAudio.pause();
      currentAudio = null;
    }
    if (await audioSession.startRecording()) voiceState.setState("listening");
  }

  function stopListening() {
    audioSession.stopRecording();
  }

  async function processSpeechInput(audioBlob) {
    if (!audioBlob || !audioBlob.size) {
      voiceState.setState("idle");
      return;
    }

    voiceState.setState("thinking");
    speechQueue.reset();

    try {
      // 1. Transcribe via Faster-Whisper; an empty hint lets it auto-detect
      const languageHint = speechLanguage();
      const transcribeUrl = "/api/audio/transcribe" + (languageHint ? `?language=${encodeURIComponent(languageHint)}` : "");
      const transResp = await fetch(transcribeUrl, {
        method: "POST",
        headers: { "Content-Type": "audio/webm" },
        body: audioBlob
      });
      if (!transResp.ok) {
        captionUser.textContent = "(No pude transcribir el audio: " + transResp.status + ")";
        voiceState.setState("idle");
        return;
      }
      const transData = await transResp.json();
      const userText = transData.text || "";

      if (!userText.trim()) {
        captionUser.textContent = "(No se detectó voz clara)";
        voiceState.setState("idle");
        return;
      }

      let userPrompt = userText;

      // 1.5. Multimodal Scene Perception if user asks about what's visible
      const visualKeywords = /(veo|ves|viendo|cámara|pantalla|diagrama|mirá|mira|leé|lee|qué hay|quién está)/i;
      if (vision.getStream() && visualKeywords.test(userText) && webcamVideo.readyState >= 2) {
        try {
          const offCanvas = document.createElement("canvas");
          offCanvas.width = 640;
          offCanvas.height = 480;
          offCanvas.getContext("2d").drawImage(webcamVideo, 0, 0, 640, 480);
          const sceneB64 = offCanvas.toDataURL("image/jpeg", 0.75);
          const sceneResp = await fetch("/api/vision/scene", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image: sceneB64 })
          });
          if (sceneResp.ok) {
            const sceneData = await sceneResp.json();
            if (sceneData.description) {
              userPrompt += `\n[PERCEPCIÓN VISUAL DE ESCENA Y TEXTO OCR: ${sceneData.description}]`;
            }
          }
        } catch (err) {
          console.warn("Scene analysis error:", err);
        }
      }

      captionUser.textContent = `"${userText}"`;

      // 2. Query Synap via Gateway Chat. The SSE reply is consumed frame by
      // frame so the first sentence is spoken while the rest is generated.
      const chatHeaders = {
        "Content-Type": "application/json",
        "X-Synap-Universe": "univ-default"
      };
      const activeUserName = currentUserName();
      if (activeUserName) {
        chatHeaders["X-Synap-User-Name"] = activeUserName;
      }

      // The identity is optional: with no name the assistant simply speaks as
      // Synap, never as a person baked into the prompt.
      const identityClause = activeUserName ? ` conversando con ${activeUserName}` : "";
      const messages = [
        {
          role: "system",
          content: `Sos Synap en modo voz interactivo${identityClause}. Habla en español rioplatense cálido, fluido, conciso y 100% humano. NUNCA dictes URLs, ni 'hache te te pe', ni 'www', ni barras, ni viñetas, ni listas numeradas. Si mencionas una web o servicio, nombrala naturalmente (ej: 'en la web del Servicio Meteorológico' o 'en GitHub'). Responde en prosa hablada continua de 2 a 3 oraciones sin rodeos.`
        },
        { role: "user", content: userPrompt }
      ];

      const synapReply = await streamChatReply(messages, chatHeaders);
      if (synapReply === null) {
        // The gateway rejected the turn: its HTTP status is already shown.
        finishTurn(false);
        return;
      }

      lastSynapFullText = synapReply;
      captionSynap.textContent = synapReply;

      // 2.5. Extract and render Emerging Data Cards (Links, Citations, Code)
      emergingCardsRenderer.renderEmergingCards(extractEmergingData(synapReply));

      // 3. The speech queue synthesizes and plays each chunk as it was
      // produced; wait for it before returning to idle.
      await speechQueue.wait();
      finishTurn(true);

    } catch (err) {
      if (err && err.name === "AbortError") {
        // interrupt() already reset the UI: do not report it as an error.
        finishTurn(true);
        return;
      }
      console.error(err);
      captionSynap.textContent = "Error al procesar: " + err.message;
      finishTurn(false);
    }
  }

  const emergingCardsRenderer = createEmergingCardsRenderer({
    emergingBody,
    emergingCards,
    escapeHtml,
  });

  /* ---------------------------------------------------------------- speech */

  // Incremental sentence chunker: the SSE reply arrives token by token, so
  // each completed sentence is queued for synthesis while the rest streams.
  const SPEECH_CHUNK_CHARS = 220;

  function createSpeechChunker(maxChars = SPEECH_CHUNK_CHARS) {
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

  // Serial playback queue: one chunk is synthesized and played at a time, in
  // order, while the reply keeps streaming in.
  const speechQueue = {
    chunks: [],
    drain: null,
    cancelled: false,

    enqueue(chunks) {
      if (this.cancelled || !chunks.length) return;
      voiceState.setState("speaking");
      this.chunks.push(...chunks);
      if (!this.drain) this.drain = this.run();
    },

    async run() {
      try {
        while (!this.cancelled && this.chunks.length) {
          // interrupt() flips the state back to idle: stop the queue there.
          if (voiceState.getState() !== "speaking") break;
          try {
            await speakChunk(this.chunks.shift());
          } catch (err) {
            console.warn("Speech playback error:", err);
            break;
          }
        }
      } finally {
        this.chunks = [];
        this.drain = null;
      }
    },

    async wait() {
      while (this.drain) await this.drain;
    },

    cancel() {
      this.cancelled = true;
      this.chunks = [];
    },

    reset() {
      this.cancelled = false;
    },
  };

  async function speakChunk(text) {
    const synthResp = await fetch("/api/audio/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: text,
        voice: voiceSelect.value || undefined,
        lang: speechLanguage() || "es",
        speed: 1.05
      })
    });

    if (!synthResp.ok) throw new Error("Synthesis failed (" + synthResp.status + ")");

    const audioUrl = URL.createObjectURL(await synthResp.blob());
    const audio = new Audio(audioUrl);
    currentAudio = audio;

    audioSession.attachPlayback(audio);

    await new Promise(resolve => {
      audio.onended = resolve;
      audio.onerror = () => {
        console.warn("Speech playback error: the audio could not be decoded or played");
        resolve();
      };
      audio.onpause = () => { if (voiceState.getState() !== "speaking") resolve(); };
      audio.play().catch(err => {
        // Autoplay policies reject play() without a user gesture: say so
        // instead of silently pretending the reply was spoken.
        console.warn("Speech autoplay blocked:", err);
        captionSynap.textContent =
          "El navegador bloqueó el audio; tocá la pantalla o el botón de voz para habilitarlo.";
        resolve();
      });
    });
    URL.revokeObjectURL(audioUrl);
    if (currentAudio === audio) currentAudio = null;
  }

  // Ask the gateway for an SSE reply and speak it incrementally. Returns the
  // full text, or null when the gateway rejected the turn (status shown).
  async function streamChatReply(messages, chatHeaders) {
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
          max_tokens: 220
        })
      });

      if (!chatResp.ok) {
        captionSynap.textContent = "No pude obtener respuesta del gateway (" + chatResp.status + ").";
        return null;
      }

      const contentType = chatResp.headers.get("content-type") || "";
      if (!chatResp.body || !contentType.includes("text/event-stream")) {
        // Fallback: the gateway (or a proxy) answered with one JSON body.
        const chatData = await chatResp.json();
        const reply = (chatData.choices && chatData.choices[0] && chatData.choices[0].message)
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
            .filter(line => line.startsWith("data:"))
            .map(line => line.slice(5).trim())
            .join("");
          if (payload && payload !== "[DONE]") {
            let event = null;
            try { event = JSON.parse(payload); } catch (err) { event = null; }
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
              speechQueue.enqueue(chunker.push(delta.content).map(normalizeForSpeech).filter(Boolean));
              changed = true;
            }
            if (changed) captionSynap.textContent = fullText;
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

  function finishTurn(restart) {
    voiceState.setState("idle");
    if (restart && continuousMode) {
      setTimeout(() => {
        if (continuousMode && voiceState.getState() === "idle") {
          startListening();
        }
      }, 450);
    }
  }

  function interrupt() {
    if (chatController) {
      chatController.abort();
      chatController = null;
    }
    speechQueue.cancel();
    if (currentAudio) {
      currentAudio.pause();
      currentAudio = null;
    }
    if (voiceState.getState() === "listening") {
      stopListening();
    }
    voiceState.setState("idle");
    captionSynap.textContent = "(Interrumpido)";
  }

  // Interactions
  function toggleSpeech() {
    if (voiceState.getState() === "speaking") {
      interrupt();
    } else if (voiceState.getState() === "listening") {
      stopListening();
    } else if (voiceState.getState() === "idle") {
      startListening();
    }
  }

  orbTrigger.addEventListener("click", toggleSpeech);
  micToggleBtn.addEventListener("click", toggleSpeech);
  interruptBtn.addEventListener("click", interrupt);

  continuousToggleBtn.addEventListener("click", () => {
    continuousMode = !continuousMode;
    if (continuousMode) {
      continuousToggleBtn.textContent = "🎙️ Manos Libres: ON";
      continuousToggleBtn.classList.add("active-continuous");
      stateLabel.textContent = "Modo Manos Libres activo · Habla normalmente";
      if (voiceState.getState() === "idle") {
        startListening();
      }
    } else {
      continuousToggleBtn.textContent = "🎙️ Manos Libres: OFF";
      continuousToggleBtn.classList.remove("active-continuous");
      stateLabel.textContent = "Toca la esfera para hablar";
      silenceStartTs = null;
      userSpokeInCurrentTurn = false;
      if (voiceState.getState() === "listening") {
        stopListening();
      }
    }
  });

  copyFullBtn.addEventListener("click", () => {
    if (lastSynapFullText) {
      navigator.clipboard.writeText(lastSynapFullText);
      const prev = copyFullBtn.textContent;
      copyFullBtn.textContent = "✓ Copiado!";
      copyFullBtn.classList.add("copied");
      setTimeout(() => {
        copyFullBtn.textContent = prev;
        copyFullBtn.classList.remove("copied");
      }, 1500);
    }
  });

  emergingCloseBtn.addEventListener("click", () => {
    emergingCards.style.display = "none";
  });

  document.addEventListener("keydown", e => {
    if (e.code === "Space" && e.target.tagName !== "INPUT" && e.target.tagName !== "SELECT") {
      e.preventDefault();
      toggleSpeech();
    } else if (e.code === "Escape") {
      interrupt();
    }
  });

  // Camera PIP toggle and facial recognition scanner
  const vision = createVisionScanner({
    video: webcamVideo,
    badge: webcamBox.querySelector(".webcam-badge"),
    box: webcamBox,
    button: camToggleBtn,
  });

  createPresenceBriefing({
    button: briefingBtn,
    caption: captionSynap,
    setState: voiceState.setState,
    getUser: currentUserName,
    audio: {
      get: () => currentAudio,
      set: (element) => { currentAudio = element; },
      attach: audioSession.attachPlayback,
    },
    isContinuous: () => continuousMode,
    startListening,
  });
})();
