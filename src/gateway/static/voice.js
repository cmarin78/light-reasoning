import { createEmergingCardsRenderer } from "./modules/emerging.js";
import { escapeHtml } from "./modules/markdown.js";
import { loadVoices, saveSelectedVoice } from "./modules/voice-settings.js";
import { createPresenceBriefing } from "./modules/presence-briefing.js";
import { createVoiceState } from "./modules/voice/ui-state.js";
import { createVisionScanner } from "./modules/vision-scanner.js";
import { createOrbRenderer } from "./modules/orb-renderer.js";

import { createErrorReporter } from "./modules/voice/errors.js";
import { createDialogueState } from "./modules/voice/state.js";
import { createMic } from "./modules/voice/mic.js";
import { createSpeaker } from "./modules/voice/tts.js";
import { createSpeechQueue } from "./modules/voice/speech-queue.js";
import { createChatStream } from "./modules/voice/chat-stream.js";
import { createIdentity } from "./modules/voice/identity.js";
import { createScenePerception } from "./modules/voice/vision.js";
import { createTurn } from "./modules/voice/turn.js";
import { createControls } from "./modules/voice/controls.js";

(function () {
  "use strict";

  // Elements
  const el = {
    canvas: document.getElementById("orb-canvas"),
    orbTrigger: document.getElementById("orb-trigger"),
    statePill: document.getElementById("state-pill"),
    stateLabel: document.getElementById("state-label"),
    captionUser: document.getElementById("caption-user"),
    captionSynap: document.getElementById("caption-synap"),
    ambientGlow: document.getElementById("ambient-glow"),
    micToggleBtn: document.getElementById("mic-toggle-btn"),
    interruptBtn: document.getElementById("interrupt-btn"),
    voiceSelect: document.getElementById("voice-select"),
    camToggleBtn: document.getElementById("cam-toggle-btn"),
    webcamBox: document.getElementById("webcam-box"),
    webcamVideo: document.getElementById("webcam-video"),
    continuousToggleBtn: document.getElementById("continuous-toggle-btn"),
    briefingBtn: document.getElementById("briefing-btn"),
    emergingCards: document.getElementById("emerging-cards"),
    emergingBody: document.getElementById("emerging-body"),
    emergingCloseBtn: document.getElementById("emerging-close-btn"),
    copyFullBtn: document.getElementById("copy-full-btn"),
  };

  // State machine: 'idle' | 'listening' | 'thinking' | 'speaking'
  const voiceState = createVoiceState({
    statePill: el.statePill,
    stateLabel: el.stateLabel,
    ambientGlow: el.ambientGlow,
    micToggleBtn: el.micToggleBtn,
    captionUser: el.captionUser,
    captionSynap: el.captionSynap,
  });

  const reporter = createErrorReporter({ caption: el.captionSynap });

  // Continuous hands-free dialogue: voice-activity detection submits a turn
  // after a pause, and the turn restarts listening when it finishes.
  const dialogue = createDialogueState({ onSilence: () => stopListening() });

  const mic = createMic({
    onRecordingReady: (blob) => processSpeechInput(blob),
    onError: (err) => {
      alert("No se pudo acceder al micrófono: " + err.message);
      voiceState.setState("idle");
    },
  });

  let lastSynapFullText = "";

  const speaker = createSpeaker({
    voiceSelect: el.voiceSelect,
    mic,
    getState: voiceState.getState,
    caption: el.captionSynap,
    report: reporter.report,
  });

  const speechQueue = createSpeechQueue({
    speak: speaker.speakChunk,
    getState: voiceState.getState,
    setState: voiceState.setState,
    report: reporter.report,
  });

  const chatStream = createChatStream({ speechQueue, caption: el.captionSynap });

  // Camera PIP toggle and facial recognition scanner
  const vision = createVisionScanner({
    video: el.webcamVideo,
    badge: el.webcamBox.querySelector(".webcam-badge"),
    box: el.webcamBox,
    button: el.camToggleBtn,
  });

  const identity = createIdentity({
    captionUser: el.captionUser,
    getRecognizedUser: vision.getActiveUser,
  });

  const scenePerception = createScenePerception({
    vision,
    video: el.webcamVideo,
    report: reporter.report,
  });

  const emergingCardsRenderer = createEmergingCardsRenderer({
    emergingBody: el.emergingBody,
    emergingCards: el.emergingCards,
    escapeHtml,
  });

  const turn = createTurn({
    setState: voiceState.setState,
    captionUser: el.captionUser,
    captionSynap: el.captionSynap,
    identity,
    scenePerception,
    chatStream,
    speechQueue,
    emergingCardsRenderer,
    onLastText: (text) => {
      lastSynapFullText = text;
    },
    onFinish: finishTurn,
    report: reporter.report,
  });

  const orb = createOrbRenderer({
    canvas: el.canvas,
    getState: () => voiceState.getState(),
    getAnalyser: () => mic.getAnalyser(),
    isContinuous: () => dialogue.isContinuous(),
    onVolume: dialogue.handleVoiceActivity,
  });

  createControls({
    el,
    voiceState,
    dialogue,
    startListening,
    stopListening,
    interrupt,
    toggleSpeech,
    getLastText: () => lastSynapFullText,
  });

  async function startListening() {
    speaker.stop();
    if (await mic.start()) voiceState.setState("listening");
  }

  function stopListening() {
    mic.stop();
  }

  function processSpeechInput(audioBlob) {
    turn.handleAudio(audioBlob);
  }

  function finishTurn(restart) {
    voiceState.setState("idle");
    if (restart && dialogue.isContinuous()) {
      setTimeout(() => {
        if (dialogue.isContinuous() && voiceState.getState() === "idle") {
          startListening();
        }
      }, 450);
    }
  }

  function interrupt() {
    chatStream.abort();
    speechQueue.cancel();
    speaker.stop();
    if (voiceState.getState() === "listening") {
      stopListening();
    }
    voiceState.setState("idle");
    el.captionSynap.textContent = "(Interrumpido)";
  }

  function toggleSpeech() {
    if (voiceState.getState() === "speaking") {
      interrupt();
    } else if (voiceState.getState() === "listening") {
      stopListening();
    } else if (voiceState.getState() === "idle") {
      startListening();
    }
  }

  identity.wireCaption();

  // Load Voices from Gateway
  loadVoices(el.voiceSelect);
  el.voiceSelect.addEventListener("change", () => saveSelectedVoice(el.voiceSelect.value));

  createPresenceBriefing({
    button: el.briefingBtn,
    caption: el.captionSynap,
    setState: voiceState.setState,
    getUser: identity.currentUserName,
    audio: {
      get: speaker.getAudio,
      set: speaker.setAudio,
      attach: mic.attachPlayback,
    },
    isContinuous: dialogue.isContinuous,
    startListening,
  });

  orb.renderOrb();
})();
