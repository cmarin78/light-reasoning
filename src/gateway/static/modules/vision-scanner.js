/* Camera capture and facial recognition of the voice UI. */

export function createVisionScanner({ video, badge, box, button }) {
  let stream = null;
  let activeUser = null;
  let lastFrame = null;
  let scanInterval = null;

  async function scan() {
    if (!stream || video.readyState < 2) return;
    try {
      const offCanvas = document.createElement("canvas");
      offCanvas.width = 320;
      offCanvas.height = 240;
      const ctx = offCanvas.getContext("2d");
      ctx.drawImage(video, 0, 0, 320, 240);
      const b64 = offCanvas.toDataURL("image/jpeg", 0.7);

      const resp = await fetch("/api/vision/identify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: b64, threshold: 0.42 }),
      });
      if (!resp.ok) return;
      const data = await resp.json();

      if (data.faces && data.faces.length > 0) {
        const topFace = data.faces[0];
        if (topFace.identified && topFace.name) {
          activeUser = topFace.name;
          lastFrame = null;
          badge.textContent = `👤 ${topFace.name} (${Math.round(topFace.confidence * 100)}%)`;
          badge.className = "webcam-badge recognized";
          badge.title = "Usuario reconocido por KùzuDB / USearch";
        } else {
          activeUser = null;
          lastFrame = b64;
          badge.textContent = "👤 Desconocido (clic)";
          badge.className = "webcam-badge unknown";
          badge.title = "Clic en la cámara para registrar este rostro";
        }
      } else {
        activeUser = null;
        lastFrame = null;
        badge.textContent = "📷 Buscando rostro...";
        badge.className = "webcam-badge";
        badge.title = "Cámara activa sin rostros detectados";
      }
    } catch (err) {
      console.warn("Vision scanner error:", err);
    }
  }

  async function toggleCamera() {
    if (stream) {
      if (scanInterval) {
        clearInterval(scanInterval);
        scanInterval = null;
      }
      stream.getTracks().forEach((track) => track.stop());
      stream = null;
      activeUser = null;
      lastFrame = null;
      box.style.display = "none";
      button.textContent = "📷 Cámara";
      button.classList.remove("active");
    } else {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = stream;
        box.style.display = "block";
        button.textContent = "📷 Cámara Activa";
        button.classList.add("active");
        badge.textContent = "📷 Iniciando...";
        badge.className = "webcam-badge";
        scanInterval = setInterval(scan, 2500);
        setTimeout(scan, 600);
      } catch (err) {
        alert("No se pudo iniciar la cámara: " + err.message);
      }
    }
  }

  box.addEventListener("click", async () => {
    if (!lastFrame) return;
    const name = prompt(
      "Rostro detectado sin registrar. ¿Cuál es tu nombre para recordarte?"
    );
    if (!name || !name.trim()) return;
    try {
      const resp = await fetch("/api/vision/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: name.trim(), image: lastFrame }),
      });
      const res = await resp.json();
      if (resp.ok) {
        alert(`¡Rostro registrado con éxito para "${res.name}"!`);
        scan();
      } else {
        alert("Error al registrar rostro: " + (res.detail || "desconocido"));
      }
    } catch (err) {
      alert("Error de conexión al registrar: " + err.message);
    }
  });

  button.addEventListener("click", toggleCamera);

  function getActiveUser() {
    return activeUser;
  }

  function getStream() {
    return stream;
  }

  return { getActiveUser, getStream, scan, toggleCamera };
}
