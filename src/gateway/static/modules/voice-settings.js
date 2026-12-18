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

export async function loadVoices(select) {
  try {
    const resp = await fetch("/api/audio/voices");
    if (!resp.ok) return;
    const data = await resp.json();
    if (!data || !data.voices || !data.voices.length) return;
    const preferred = loadSelectedVoice() || data.default || "af_heart";
    select.innerHTML = "";
    data.voices.forEach((voice) => {
      const option = document.createElement("option");
      option.value = voice;
      option.textContent = "Voz: " + voice;
      if (voice === preferred) option.selected = true;
      select.appendChild(option);
    });
  } catch (e) {
    console.warn("Could not load voices", e);
  }
}
