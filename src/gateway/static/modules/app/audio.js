/* Sensory audio controls: microphone recording (STT) and TTS toggle. */

export function wireAudio(app) {
  const el = app.el;

  let mediaRecorder = null;
  let audioChunks = [];
  let isRecording = false;

  async function toggleRecording() {
    if (isRecording) {
      if (mediaRecorder && mediaRecorder.state !== "inactive") {
        mediaRecorder.stop();
      }
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioChunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = function (e) {
        if (e.data.size > 0) audioChunks.push(e.data);
      };
      mediaRecorder.onstop = async function () {
        stream.getTracks().forEach(function (t) { t.stop(); });
        isRecording = false;
        if (el.micBtn) {
          el.micBtn.classList.remove("recording");
          el.micBtn.title = "Speak to Synap (Faster-Whisper STT)";
        }
        if (!audioChunks.length) return;

        const audioBlob = new Blob(audioChunks, { type: "audio/webm" });
        el.connStatus.innerHTML = '<i class="dot"></i>TRANSCRIBING';
        el.connStatus.className = "pill";

        try {
          const resp = await fetch("/api/audio/transcribe", {
            method: "POST",
            headers: { "Content-Type": "audio/webm" },
            body: audioBlob
          });
          const data = await resp.json();
          if (data && data.text) {
            el.prompt.value = (el.prompt.value ? el.prompt.value + " " : "") + data.text;
            app.composer.autoGrow();
            el.prompt.focus();
          }
        } catch (err) {
          console.error("Transcription error:", err);
        } finally {
          app.composer.setStreaming(false);
        }
      };

      mediaRecorder.start();
      isRecording = true;
      if (el.micBtn) {
        el.micBtn.classList.add("recording");
        el.micBtn.title = "Listening... Click to stop";
      }
      el.connStatus.innerHTML = '<i class="dot"></i>LISTENING';
      el.connStatus.className = "pill";
    } catch (err) {
      alert("Microphone access denied or not available: " + (err && err.message ? err.message : err));
    }
  }

  if (el.micBtn) {
    el.micBtn.addEventListener("click", toggleRecording);
  }

  if (el.ttsToggleBtn) {
    el.ttsToggleBtn.addEventListener("click", function () {
      app.state.ttsEnabled = !app.state.ttsEnabled;
      el.ttsToggleBtn.classList.toggle("active", app.state.ttsEnabled);
      el.ttsToggleBtn.title = app.state.ttsEnabled
        ? "Voice Output Active (Kokoro-82M) — Click to Mute"
        : "Voice Output Muted — Click to Enable (Kokoro-82M)";
    });
  }
}
