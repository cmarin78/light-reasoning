/* Local, opt-in identity of the voice dialogue. */

import {
  askForUserName,
  clearStoredUserName,
  loadStoredUserName,
} from "../shell.js";

export function createIdentity({ captionUser, getRecognizedUser }) {
  // The optional identity is asked at most once per page load: a skipped
  // answer is respected instead of nagging on every turn.
  let identityAsked = false;

  function currentUserName() {
    const recognized = (getRecognizedUser() || "").trim();
    if (recognized) return recognized;
    const stored = loadStoredUserName();
    if (stored || identityAsked) return stored;
    identityAsked = true;
    return askForUserName();
  }

  // The stored name is local and opt-in: clicking the caption forgets it.
  function wireCaption() {
    captionUser.title = "Clic para olvidar tu nombre guardado";
    captionUser.addEventListener("click", () => {
      if (clearStoredUserName()) {
        identityAsked = true;
        captionUser.textContent = "(usuario anónimo)";
      }
    });
  }

  return { currentUserName, wireCaption };
}
