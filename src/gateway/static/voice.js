(function() {
  "use strict";

  // Elements
  const canvas = document.getElementById("orb-canvas");
  const ctx = canvas.getContext("2d");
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
  let currentState = "idle";
  let audioContext = null;
  let micStream = null;
  let analyser = null;
  let mediaRecorder = null;
  let audioChunks = [];
  let currentAudio = null;
  let camStream = null;
  let audioData = new Uint8Array(64);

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

  const VOICE_KEY = "synap.voice.selected";
  const LANGUAGE_KEY = "synap.voice.language";

  function speechLanguage() {
    const stored = localStorage.getItem(LANGUAGE_KEY);
    if (stored !== null) return stored;
    const nav = (navigator.language || "").slice(0, 2).toLowerCase();
    return /^[a-z]{2,3}$/.test(nav) ? nav : "";
  }

  // Load Voices from Gateway
  async function loadVoices() {
    try {
      const resp = await fetch("/api/audio/voices");
      const data = await resp.json();
      if (data && data.voices && data.voices.length) {
        const preferred = localStorage.getItem(VOICE_KEY) || data.default || "af_heart";
        voiceSelect.innerHTML = "";
        data.voices.forEach(v => {
          const opt = document.createElement("option");
          opt.value = v;
          opt.textContent = "Voz: " + v;
          if (v === preferred) opt.selected = true;
          voiceSelect.appendChild(opt);
        });
      }
    } catch (e) {
      console.warn("Could not load voices", e);
    }
  }
  loadVoices();
  voiceSelect.addEventListener("change", () => localStorage.setItem(VOICE_KEY, voiceSelect.value));

  // State Transition Manager
  function setState(newState, text = "") {
    currentState = newState;
    statePill.className = "state-pill";

    if (newState === "idle") {
      stateLabel.textContent = "Toca la esfera para hablar";
      ambientGlow.style.background = "radial-gradient(circle at 50% 50%, rgba(59, 130, 246, 0.08) 0%, transparent 70%)";
      micToggleBtn.classList.remove("active");
    } else if (newState === "listening") {
      statePill.classList.add("state-listening");
      stateLabel.textContent = "Escuchando...";
      ambientGlow.style.background = "radial-gradient(circle at 50% 50%, rgba(34, 211, 238, 0.15) 0%, transparent 70%)";
      micToggleBtn.classList.add("active");
      captionUser.textContent = "Escuchando tu voz...";
    } else if (newState === "thinking") {
      statePill.classList.add("state-thinking");
      stateLabel.textContent = "Razonando...";
      ambientGlow.style.background = "radial-gradient(circle at 50% 50%, rgba(168, 85, 247, 0.18) 0%, transparent 70%)";
      micToggleBtn.classList.remove("active");
      captionSynap.textContent = "Pensando...";
    } else if (newState === "speaking") {
      statePill.classList.add("state-speaking");
      stateLabel.textContent = "Hablando...";
      ambientGlow.style.background = "radial-gradient(circle at 50% 50%, rgba(34, 197, 94, 0.16) 0%, transparent 70%)";
      micToggleBtn.classList.remove("active");
    }
  }

  // Visualizer / Siri Fluid Orb Animation
  let phase = 0;
  function renderOrb() {
    requestAnimationFrame(renderOrb);

    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;

    ctx.clearRect(0, 0, w, h);

    // Audio reactivity amplitude
    let volume = 0;
    if (analyser && (currentState === "listening" || currentState === "speaking")) {
      analyser.getByteFrequencyData(audioData);
      let sum = 0;
      for (let i = 0; i < audioData.length; i++) sum += audioData[i];
      volume = (sum / audioData.length) / 255;

      // Continuous Hands-Free VAD (Voice Activity & Silence Detection)
      if (continuousMode && currentState === "listening") {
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
    }

    phase += (currentState === "thinking" ? 0.08 : 0.02) + (volume * 0.05);

    // Base radius
    const baseRadius = 140 + (volume * 45);

    // 4 Layered Organic Siri Waves
    const layers = [
      { color: "rgba(34, 211, 238, 0.55)", speed: 1.0, freq: 5, amp: 14 + volume * 40 },
      { color: "rgba(168, 85, 247, 0.5)", speed: -1.3, freq: 6, amp: 18 + volume * 50 },
      { color: "rgba(59, 130, 246, 0.45)", speed: 1.7, freq: 4, amp: 12 + volume * 35 },
      { color: "rgba(236, 72, 153, 0.35)", speed: -0.8, freq: 7, amp: 16 + volume * 45 }
    ];

    if (currentState === "thinking") {
      layers[0].color = "rgba(168, 85, 247, 0.8)";
      layers[1].color = "rgba(59, 130, 246, 0.7)";
    } else if (currentState === "speaking") {
      layers[0].color = "rgba(34, 197, 94, 0.7)";
      layers[1].color = "rgba(34, 211, 238, 0.6)";
    }

    layers.forEach(layer => {
      ctx.beginPath();
      for (let angle = 0; angle <= Math.PI * 2; angle += 0.04) {
        const offset = Math.sin(angle * layer.freq + phase * layer.speed) * layer.amp;
        const r = baseRadius + offset;
        const x = cx + Math.cos(angle) * r;
        const y = cy + Math.sin(angle) * r;
        if (angle === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fillStyle = layer.color;
      ctx.globalCompositeOperation = "screen";
      ctx.fill();
    });

    // Central Core Glow
    const coreGrad = ctx.createRadialGradient(cx, cy, 10, cx, cy, baseRadius * 0.85);
    if (currentState === "thinking") {
      coreGrad.addColorStop(0, "rgba(255, 255, 255, 0.95)");
      coreGrad.addColorStop(0.3, "rgba(168, 85, 247, 0.8)");
      coreGrad.addColorStop(1, "rgba(59, 130, 246, 0)");
    } else if (currentState === "speaking") {
      coreGrad.addColorStop(0, "rgba(255, 255, 255, 0.95)");
      coreGrad.addColorStop(0.3, "rgba(34, 211, 238, 0.8)");
      coreGrad.addColorStop(1, "rgba(34, 197, 94, 0)");
    } else {
      coreGrad.addColorStop(0, "rgba(255, 255, 255, 0.9)");
      coreGrad.addColorStop(0.3, "rgba(59, 130, 246, 0.7)");
      coreGrad.addColorStop(1, "rgba(34, 211, 238, 0)");
    }

    ctx.beginPath();
    ctx.arc(cx, cy, baseRadius * 0.85, 0, Math.PI * 2);
    ctx.fillStyle = coreGrad;
    ctx.fill();
    ctx.globalCompositeOperation = "source-over";
  }
  renderOrb();

  // Audio Recording (Faster-Whisper STT)
  async function startListening() {
    if (currentAudio) {
      currentAudio.pause();
      currentAudio = null;
    }

    try {
      if (!audioContext) audioContext = new (window.AudioContext || window.webkitAudioContext)();
      if (audioContext.state === "suspended") await audioContext.resume();

      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const source = audioContext.createMediaStreamSource(micStream);
      analyser = audioContext.createAnalyser();
      analyser.fftSize = 128;
      source.connect(analyser);

      audioChunks = [];
      mediaRecorder = new MediaRecorder(micStream);
      mediaRecorder.ondataavailable = e => { if (e.data.size > 0) audioChunks.push(e.data); };
      mediaRecorder.onstop = processSpeechInput;

      mediaRecorder.start();
      setState("listening");
    } catch (err) {
      alert("No se pudo acceder al micrófono: " + err.message);
      setState("idle");
    }
  }

  function stopListening() {
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
    }
    if (micStream) {
      micStream.getTracks().forEach(t => t.stop());
    }
  }

  async function processSpeechInput() {
    if (!audioChunks.length) {
      setState("idle");
      return;
    }

    setState("thinking");
    const audioBlob = new Blob(audioChunks, { type: "audio/webm" });

    try {
      // 1. Transcribe via Faster-Whisper; an empty hint lets it auto-detect
      const languageHint = speechLanguage();
      const transcribeUrl = "/api/audio/transcribe" + (languageHint ? `?language=${encodeURIComponent(languageHint)}` : "");
      const transResp = await fetch(transcribeUrl, {
        method: "POST",
        headers: { "Content-Type": "audio/webm" },
        body: audioBlob
      });
      const transData = await transResp.json();
      const userText = transData.text || "";

      if (!userText.trim()) {
        captionUser.textContent = "(No se detectó voz clara)";
        setState("idle");
        return;
      }

      let userPrompt = userText;

      // 1.5. Multimodal Scene Perception if user asks about what's visible
      const visualKeywords = /(veo|ves|viendo|cámara|pantalla|diagrama|mirá|mira|leé|lee|qué hay|quién está)/i;
      if (camStream && visualKeywords.test(userText) && webcamVideo.readyState >= 2) {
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

      // 2. Query Synap via Gateway Chat
      const chatHeaders = {
        "Content-Type": "application/json",
        "X-Synap-Universe": "univ-default"
      };
      if (activeUserName) {
        chatHeaders["X-Synap-User-Name"] = activeUserName;
      }

      const chatResp = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: chatHeaders,
        body: JSON.stringify({
          model: "synap-reasoning-engine",
          messages: [
            {
              role: "system",
              content: "Sos Synap en modo voz interactivo conversando con Cesar. Habla en español rioplatense cálido, fluido, conciso y 100% humano. NUNCA dictes URLs, ni 'hache te te pe', ni 'www', ni barras, ni viñetas, ni listas numeradas. Si mencionas una web o servicio, nombrala naturalmente (ej: 'en la web del Servicio Meteorológico' o 'en GitHub'). Responde en prosa hablada continua de 2 a 3 oraciones sin rodeos."
            },
            { role: "user", content: userPrompt }
          ],
          temperature: 0.3,
          max_tokens: 220
        })
      });

      const chatData = await chatResp.json();
      const synapReply = (chatData.choices && chatData.choices[0] && chatData.choices[0].message)
        ? chatData.choices[0].message.content
        : "No pude procesar la respuesta.";

      captionSynap.textContent = synapReply;
      lastSynapFullText = synapReply;

      // 2.5. Extract and render Emerging Data Cards (Links, Citations, Code)
      renderEmergingCards(extractEmergingData(synapReply));

      // 3. Synthesize Speech via Kokoro-82M
      await speakReply(synapReply);

    } catch (err) {
      console.error(err);
      captionSynap.textContent = "Error al procesar: " + err.message;
      setState("idle");
    }
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function extractEmergingData(text) {
    const links = [];
    const codeBlocks = [];

    // 1. Markdown links [title](url)
    const mdLinkRegex = /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g;
    let match;
    while ((match = mdLinkRegex.exec(text)) !== null) {
      links.push({ title: match[1], url: match[2] });
    }

    // 2. Bare URLs
    const bareUrlRegex = /(https?:\/\/[^\s<)]+)/g;
    while ((match = bareUrlRegex.exec(text)) !== null) {
      const url = match[1];
      if (!links.some(l => l.url === url)) {
        try {
          const domain = new URL(url).hostname;
          links.push({ title: domain, url: url });
        } catch (_) {
          links.push({ title: url, url: url });
        }
      }
    }

    // 3. Code blocks ```lang\ncode\n```
    const codeRegex = /```([a-zA-Z0-9_\-\.]*)\n([\s\S]*?)```/g;
    while ((match = codeRegex.exec(text)) !== null) {
      codeBlocks.push({ lang: match[1] || "código", code: match[2].trim() });
    }

    return { links, codeBlocks, fullText: text };
  }

  function renderEmergingCards(data) {
    emergingBody.innerHTML = "";
    const hasContent = data.links.length > 0 || data.codeBlocks.length > 0;
    if (!hasContent) {
      emergingCards.style.display = "none";
      return;
    }

    data.links.forEach(link => {
      const item = document.createElement("div");
      item.className = "emerging-item";
      item.innerHTML = `
        <a href="${link.url}" target="_blank" rel="noopener noreferrer" class="emerging-link">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>
          ${link.title}
        </a>
        <button class="copy-btn" data-copy="${link.url}">Copiar Enlace</button>
      `;
      emergingBody.appendChild(item);
    });

    data.codeBlocks.forEach(block => {
      const item = document.createElement("div");
      item.style.flexDirection = "column";
      item.style.alignItems = "stretch";
      item.className = "emerging-item";
      item.innerHTML = `
        <div style="display: flex; justify-content: space-between; align-items: center; width: 100%;">
          <span style="font-size: 11px; color: #a1a1aa; text-transform: uppercase;">${block.lang}</span>
          <button class="copy-btn" data-copy="${encodeURIComponent(block.code)}">Copiar Código</button>
        </div>
        <pre class="emerging-code-block"><code>${escapeHtml(block.code)}</code></pre>
      `;
      emergingBody.appendChild(item);
    });

    emergingBody.querySelectorAll(".copy-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const toCopy = btn.getAttribute("data-copy");
        const text = toCopy.includes("%") ? decodeURIComponent(toCopy) : toCopy;
        navigator.clipboard.writeText(text);
        const originalText = btn.textContent;
        btn.textContent = "✓ Copiado!";
        btn.classList.add("copied");
        setTimeout(() => {
          btn.textContent = originalText;
          btn.classList.remove("copied");
        }, 1500);
      });
    });

    emergingCards.style.display = "block";
  }

  // Phonetic speech normalizer for natural human cadence
  function normalizeForSpeech(raw) {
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
  function splitSpeechChunks(rawText, maxChars = 220) {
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

  async function speakReply(text) {
    setState("speaking");
    const chunks = splitSpeechChunks(normalizeForSpeech(text));
    if (!chunks.length) {
      setState("idle");
      return;
    }

    // Speak the answer chunk by chunk instead of truncating it to one
    // request: the first sentence starts before the rest is synthesized.
    for (const chunk of chunks) {
      // interrupt() flips the state back to idle: stop the queue there.
      if (currentState !== "speaking") break;
      try {
        const synthResp = await fetch("/api/audio/synthesize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text: chunk,
            voice: voiceSelect.value || "af_heart",
            lang: speechLanguage() || "es",
            speed: 1.05
          })
        });

        if (!synthResp.ok) throw new Error("Synthesis failed");

        const audioUrl = URL.createObjectURL(await synthResp.blob());
        const audio = new Audio(audioUrl);
        currentAudio = audio;

        // Connect the audio to the analyser for the reactive speaking waves
        if (audioContext) {
          const audioSrc = audioContext.createMediaElementSource(audio);
          analyser = audioContext.createAnalyser();
          analyser.fftSize = 128;
          audioSrc.connect(analyser);
          analyser.connect(audioContext.destination);
        }

        await new Promise(resolve => {
          audio.onended = resolve;
          audio.onerror = resolve;
          audio.onpause = () => { if (currentState !== "speaking") resolve(); };
          audio.play().catch(resolve);
        });
        URL.revokeObjectURL(audioUrl);
        currentAudio = null;
      } catch (err) {
        console.warn("Speech playback error:", err);
        break;
      }
    }

    currentAudio = null;
    setState("idle");
    if (continuousMode) {
      setTimeout(() => {
        if (continuousMode && currentState === "idle") {
          startListening();
        }
      }, 450);
    }
  }

  function interrupt() {
    if (currentAudio) {
      currentAudio.pause();
      currentAudio = null;
    }
    if (currentState === "listening") {
      stopListening();
    }
    setState("idle");
    captionSynap.textContent = "(Interrumpido)";
  }

  // Interactions
  function toggleSpeech() {
    if (currentState === "speaking") {
      interrupt();
    } else if (currentState === "listening") {
      stopListening();
    } else if (currentState === "idle") {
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
      if (currentState === "idle") {
        startListening();
      }
    } else {
      continuousToggleBtn.textContent = "🎙️ Manos Libres: OFF";
      continuousToggleBtn.classList.remove("active-continuous");
      stateLabel.textContent = "Toca la esfera para hablar";
      silenceStartTs = null;
      userSpokeInCurrentTurn = false;
      if (currentState === "listening") {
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

  // Camera PIP Toggle & Facial Recognition Scanner
  let activeUserName = null;
  let lastUnknownFrame = null;
  let visionScanInterval = null;
  const webcamBadge = webcamBox.querySelector(".webcam-badge");

  async function scanWebcamFace() {
    if (!camStream || webcamVideo.readyState < 2) return;
    try {
      const offCanvas = document.createElement("canvas");
      offCanvas.width = 320;
      offCanvas.height = 240;
      const ctx = offCanvas.getContext("2d");
      ctx.drawImage(webcamVideo, 0, 0, 320, 240);
      const b64 = offCanvas.toDataURL("image/jpeg", 0.7);

      const resp = await fetch("/api/vision/identify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: b64, threshold: 0.42 })
      });
      if (!resp.ok) return;
      const data = await resp.json();

      if (data.faces && data.faces.length > 0) {
        const topFace = data.faces[0];
        if (topFace.identified && topFace.name) {
          activeUserName = topFace.name;
          lastUnknownFrame = null;
          webcamBadge.textContent = `👤 ${topFace.name} (${Math.round(topFace.confidence * 100)}%)`;
          webcamBadge.className = "webcam-badge recognized";
          webcamBadge.title = "Usuario reconocido por KùzuDB / USearch";
        } else {
          activeUserName = null;
          lastUnknownFrame = b64;
          webcamBadge.textContent = "👤 Desconocido (clic)";
          webcamBadge.className = "webcam-badge unknown";
          webcamBadge.title = "Clic en la cámara para registrar este rostro";
        }
      } else {
        activeUserName = null;
        lastUnknownFrame = null;
        webcamBadge.textContent = "📷 Buscando rostro...";
        webcamBadge.className = "webcam-badge";
        webcamBadge.title = "Cámara activa sin rostros detectados";
      }
    } catch (err) {
      console.warn("Vision scanner error:", err);
    }
  }

  webcamBox.addEventListener("click", async () => {
    if (lastUnknownFrame) {
      const name = prompt("Rostro detectado sin registrar. ¿Cuál es tu nombre para recordarte?");
      if (name && name.trim()) {
        try {
          const resp = await fetch("/api/vision/register", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: name.trim(), image: lastUnknownFrame })
          });
          const res = await resp.json();
          if (resp.ok) {
            alert(`¡Rostro registrado con éxito para "${res.name}"!`);
            scanWebcamFace();
          } else {
            alert("Error al registrar rostro: " + (res.detail || "desconocido"));
          }
        } catch (err) {
          alert("Error de conexión al registrar: " + err.message);
        }
      }
    }
  });

  camToggleBtn.addEventListener("click", async () => {
    if (camStream) {
      if (visionScanInterval) {
        clearInterval(visionScanInterval);
        visionScanInterval = null;
      }
      camStream.getTracks().forEach(t => t.stop());
      camStream = null;
      activeUserName = null;
      lastUnknownFrame = null;
      webcamBox.style.display = "none";
      camToggleBtn.textContent = "📷 Cámara";
      camToggleBtn.classList.remove("active");
    } else {
      try {
        camStream = await navigator.mediaDevices.getUserMedia({ video: true });
        webcamVideo.srcObject = camStream;
        webcamBox.style.display = "block";
        camToggleBtn.textContent = "📷 Cámara Activa";
        camToggleBtn.classList.add("active");
        webcamBadge.textContent = "📷 Iniciando...";
        webcamBadge.className = "webcam-badge";
        visionScanInterval = setInterval(scanWebcamFace, 2500);
        setTimeout(scanWebcamFace, 600);
      } catch (err) {
        alert("No se pudo iniciar la cámara: " + err.message);
      }
    }
  });

  async function triggerProactiveBriefing() {
    setState("thinking");
    captionSynap.textContent = "Preparando briefing proactivo...";
    try {
      const targetUser = activeUserName || "Cesar";
      const resp = await fetch(`/api/presence/briefing?audio=true&user=${encodeURIComponent(targetUser)}`);
      if (!resp.ok) throw new Error("Briefing request failed");

      const b64Text = resp.headers.get("X-Synap-Briefing-Text");
      if (b64Text) {
        try {
          captionSynap.textContent = decodeURIComponent(escape(atob(b64Text)));
        } catch (_) {
          captionSynap.textContent = atob(b64Text);
        }
      }

      const wavBlob = await resp.blob();
      const audioUrl = URL.createObjectURL(wavBlob);

      if (currentAudio) {
        currentAudio.pause();
        currentAudio = null;
      }

      currentAudio = new Audio(audioUrl);
      if (audioContext) {
        const audioSrc = audioContext.createMediaElementSource(currentAudio);
        analyser = audioContext.createAnalyser();
        analyser.fftSize = 128;
        audioSrc.connect(analyser);
        analyser.connect(audioContext.destination);
      }
      setState("speaking");
      currentAudio.onended = () => {
        currentAudio = null;
        setState("idle");
        if (continuousMode) {
          setTimeout(startListening, 450);
        }
      };
      await currentAudio.play();
    } catch (err) {
      console.error("Briefing error:", err);
      captionSynap.textContent = "No se pudo generar el briefing.";
      setState("idle");
    }
  }

  if (briefingBtn) {
    briefingBtn.addEventListener("click", triggerProactiveBriefing);
  }

})();
