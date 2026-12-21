/* The state machine of the voice UI: idle, listening, thinking, speaking. */

export function createVoiceState({
  statePill,
  stateLabel,
  ambientGlow,
  micToggleBtn,
  captionUser,
  captionSynap,
}) {
  let currentState = "idle";

  function getState() {
    return currentState;
  }

  function setState(newState, text = "") {
    currentState = newState;
    statePill.className = "state-pill";

    if (newState === "idle") {
      stateLabel.textContent = "Toca la esfera para hablar";
      ambientGlow.style.background = "radial-gradient(circle at 50% 50%, rgba(59, 130, 246, 0.08) 0%, transparent 70%)";
      micToggleBtn.classList.remove("active");
    } else if (newState === "listening") {
      statePill.classList.add("state-listening");
      stateLabel.textContent = "Escuchando...";
      ambientGlow.style.background = "radial-gradient(circle at 50% 50%, rgba(34, 211, 238, 0.15) 0%, transparent 70%)";
      micToggleBtn.classList.add("active");
      captionUser.textContent = "Escuchando tu voz...";
    } else if (newState === "thinking") {
      statePill.classList.add("state-thinking");
      stateLabel.textContent = "Razonando...";
      ambientGlow.style.background = "radial-gradient(circle at 50% 50%, rgba(168, 85, 247, 0.18) 0%, transparent 70%)";
      micToggleBtn.classList.remove("active");
      captionSynap.textContent = "Pensando...";
    } else if (newState === "speaking") {
      statePill.classList.add("state-speaking");
      stateLabel.textContent = "Hablando...";
      ambientGlow.style.background = "radial-gradient(circle at 50% 50%, rgba(34, 197, 94, 0.16) 0%, transparent 70%)";
      micToggleBtn.classList.remove("active");
    }
  }

  return { getState, setState };
}
