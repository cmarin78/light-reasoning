/* Microphone capture and playback analyser of the voice dialogue. */

import { createAudioSession } from "../audio-session.js";

/**
 * Wrap the shared audio session so the dialogue speaks in terms of a mic:
 * start/stop recording, expose the analyser for the orb, attach playback.
 */
export function createMic({ onRecordingReady, onError }) {
  const session = createAudioSession({ onRecordingReady, onError });

  return {
    start: () => session.startRecording(),
    stop: () => session.stopRecording(),
    getAnalyser: () => session.getAnalyser(),
    attachPlayback: (element) => session.attachPlayback(element),
  };
}
