/* Voice preferences persisted by the voice UI. */

export const VOICE_KEY = "synap.voice.selected";
export const LANGUAGE_KEY = "synap.voice.language";

export function speechLanguage() {
  const stored = localStorage.getItem(LANGUAGE_KEY);
  if (stored !== null) return stored;
  const nav = (navigator.language || "").slice(0, 2).toLowerCase();
  return /^[a-z]{2,3}$/.test(nav) ? nav : "";
}

export function loadSelectedVoice() {
  return localStorage.getItem(VOICE_KEY);
}

export function saveSelectedVoice(voice) {
  localStorage.setItem(VOICE_KEY, voice);
}
