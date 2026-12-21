/* Serial playback queue of the voice dialogue. */

/**
 * One chunk is synthesized and played at a time, in order, while the reply
 * keeps streaming in.
 */
export function createSpeechQueue({ speak, getState, setState, report }) {
  let chunks = [];
  let drain = null;
  let cancelled = false;

  async function run() {
    try {
      while (!cancelled && chunks.length) {
        // interrupt() flips the state back to idle: stop the queue there.
        if (getState() !== "speaking") break;
        try {
          await speak(chunks.shift());
        } catch (err) {
          report("Speech playback error:", err);
          break;
        }
      }
    } finally {
      chunks = [];
      drain = null;
    }
  }

  function enqueue(newChunks) {
    if (cancelled || !newChunks.length) return;
    setState("speaking");
    chunks.push(...newChunks);
    if (!drain) drain = run();
  }

  async function wait() {
    while (drain) await drain;
  }

  function cancel() {
    cancelled = true;
    chunks = [];
  }

  function reset() {
    cancelled = false;
  }

  return { enqueue, wait, cancel, reset };
}
