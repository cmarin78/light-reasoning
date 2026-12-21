/* Hands-free dialogue state and voice-activity detection of the voice UI. */

export const SPEECH_THRESHOLD = 0.045; // energy threshold for human speech
export const SILENCE_TIMEOUT_MS = 1250; // pause threshold to submit question (1.25s)

export function createDialogueState({ onSilence }) {
  let continuousMode = false;
  let userSpokeInCurrentTurn = false;
  let silenceStartTs = null;

  function handleVoiceActivity(volume) {
    if (volume > SPEECH_THRESHOLD) {
      userSpokeInCurrentTurn = true;
      silenceStartTs = null;
    } else if (userSpokeInCurrentTurn) {
      if (silenceStartTs === null) {
        silenceStartTs = Date.now();
      } else if (Date.now() - silenceStartTs > SILENCE_TIMEOUT_MS) {
        silenceStartTs = null;
        userSpokeInCurrentTurn = false;
        onSilence();
      }
    }
  }

  function resetTurn() {
    silenceStartTs = null;
    userSpokeInCurrentTurn = false;
  }

  function setContinuous(value) {
    continuousMode = value;
  }

  function isContinuous() {
    return continuousMode;
  }

  function toggleContinuous() {
    continuousMode = !continuousMode;
    return continuousMode;
  }

  return {
    handleVoiceActivity,
    isContinuous,
    resetTurn,
    setContinuous,
    toggleContinuous,
  };
}
