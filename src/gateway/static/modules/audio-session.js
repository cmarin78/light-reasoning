/* Microphone capture, analyser and playback wiring of the voice UI. */

export function createAudioSession({ onRecordingReady, onError }) {
  let context = null;
  let analyser = null;
  let micStream = null;
  let recorder = null;
  let chunks = [];

  async function ensureContext() {
    if (!context) {
      context = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (context.state === "suspended") await context.resume();
    return context;
  }

  async function startRecording() {
    try {
      const ctx = await ensureContext();
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const source = ctx.createMediaStreamSource(micStream);
      analyser = ctx.createAnalyser();
      analyser.fftSize = 128;
      source.connect(analyser);

      chunks = [];
      recorder = new MediaRecorder(micStream);
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) chunks.push(event.data);
      };
      recorder.onstop = () =>
        onRecordingReady(new Blob(chunks, { type: "audio/webm" }));
      recorder.start();
      return true;
    } catch (error) {
      onError(error);
      return false;
    }
  }

  function stopRecording() {
    if (recorder && recorder.state !== "inactive") {
      recorder.stop();
    }
    if (micStream) {
      micStream.getTracks().forEach((track) => track.stop());
    }
    micStream = null;
  }

  function attachPlayback(element) {
    // Connect the played audio to the analyser for the reactive waves.
    if (!context) return;
    const source = context.createMediaElementSource(element);
    analyser = context.createAnalyser();
    analyser.fftSize = 128;
    source.connect(analyser);
    analyser.connect(context.destination);
  }

  function getAnalyser() {
    return analyser;
  }

  return { attachPlayback, getAnalyser, startRecording, stopRecording };
}
