/* One reporting channel for the voice dialogue. */

/**
 * Report a recoverable voice error.
 *
 * Every warning goes to the console through this single helper; when
 * `surface` is set the message also replaces the assistant caption so the
 * person sees it where it matters.
 */
export function createErrorReporter({ caption } = {}) {
  function report(message, error, { surface = false } = {}) {
    if (error !== undefined) console.warn(message, error);
    else console.warn(message);
    if (surface && caption) caption.textContent = message;
  }

  return { report };
}
