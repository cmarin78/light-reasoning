/* User interactions of the voice dialogue: buttons, keyboard and chrome. */

export function createControls({
  el,
  voiceState,
  dialogue,
  startListening,
  stopListening,
  interrupt,
  toggleSpeech,
  getLastText,
}) {
  el.orbTrigger.addEventListener("click", toggleSpeech);
  el.micToggleBtn.addEventListener("click", toggleSpeech);
  el.interruptBtn.addEventListener("click", interrupt);

  el.continuousToggleBtn.addEventListener("click", () => {
    if (dialogue.toggleContinuous()) {
      el.continuousToggleBtn.textContent = "🎙️ Manos Libres: ON";
      el.continuousToggleBtn.classList.add("active-continuous");
      el.stateLabel.textContent = "Modo Manos Libres activo · Habla normalmente";
      if (voiceState.getState() === "idle") {
        startListening();
      }
    } else {
      el.continuousToggleBtn.textContent = "🎙️ Manos Libres: OFF";
      el.continuousToggleBtn.classList.remove("active-continuous");
      el.stateLabel.textContent = "Toca la esfera para hablar";
      dialogue.resetTurn();
      if (voiceState.getState() === "listening") {
        stopListening();
      }
    }
  });

  el.copyFullBtn.addEventListener("click", () => {
    const lastSynapFullText = getLastText();
    if (lastSynapFullText) {
      navigator.clipboard.writeText(lastSynapFullText);
      const prev = el.copyFullBtn.textContent;
      el.copyFullBtn.textContent = "✓ Copiado!";
      el.copyFullBtn.classList.add("copied");
      setTimeout(() => {
        el.copyFullBtn.textContent = prev;
        el.copyFullBtn.classList.remove("copied");
      }, 1500);
    }
  });

  el.emergingCloseBtn.addEventListener("click", () => {
    el.emergingCards.style.display = "none";
  });

  document.addEventListener("keydown", (e) => {
    if (e.code === "Space" && e.target.tagName !== "INPUT" && e.target.tagName !== "SELECT") {
      e.preventDefault();
      toggleSpeech();
    } else if (e.code === "Escape") {
      interrupt();
    }
  });
}
