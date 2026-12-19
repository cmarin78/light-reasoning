/* Canvas orb renderer of the voice UI. */

export function createOrbRenderer({ canvas, getState, getAnalyser, isContinuous, onVolume }) {
  const ctx = canvas.getContext("2d");
  let audioData = new Uint8Array(64);
  let phase = 0;

  function renderOrb() {
    requestAnimationFrame(renderOrb);

    const state = getState();
    const analyser = getAnalyser();

    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;

    ctx.clearRect(0, 0, w, h);

    // Audio reactivity amplitude
    let volume = 0;
    if (analyser && (state === "listening" || state === "speaking")) {
      analyser.getByteFrequencyData(audioData);
      let sum = 0;
      for (let i = 0; i < audioData.length; i++) sum += audioData[i];
      volume = (sum / audioData.length) / 255;

      if (isContinuous()) onVolume(volume);
    }

    phase += (state === "thinking" ? 0.08 : 0.02) + (volume * 0.05);

    // Base radius
    const baseRadius = 140 + (volume * 45);

    // 4 Layered Organic Siri Waves
    const layers = [
      { color: "rgba(34, 211, 238, 0.55)", speed: 1.0, freq: 5, amp: 14 + volume * 40 },
      { color: "rgba(168, 85, 247, 0.5)", speed: -1.3, freq: 6, amp: 18 + volume * 50 },
      { color: "rgba(59, 130, 246, 0.45)", speed: 1.7, freq: 4, amp: 12 + volume * 35 },
      { color: "rgba(236, 72, 153, 0.35)", speed: -0.8, freq: 7, amp: 16 + volume * 45 }
    ];

    if (state === "thinking") {
      layers[0].color = "rgba(168, 85, 247, 0.8)";
      layers[1].color = "rgba(59, 130, 246, 0.7)";
    } else if (state === "speaking") {
      layers[0].color = "rgba(34, 197, 94, 0.7)";
      layers[1].color = "rgba(34, 211, 238, 0.6)";
    }

    layers.forEach(layer => {
      ctx.beginPath();
      for (let angle = 0; angle <= Math.PI * 2; angle += 0.04) {
        const offset = Math.sin(angle * layer.freq + phase * layer.speed) * layer.amp;
        const r = baseRadius + offset;
        const x = cx + Math.cos(angle) * r;
        const y = cy + Math.sin(angle) * r;
        if (angle === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fillStyle = layer.color;
      ctx.globalCompositeOperation = "screen";
      ctx.fill();
    });

    // Central Core Glow
    const coreGrad = ctx.createRadialGradient(cx, cy, 10, cx, cy, baseRadius * 0.85);
    if (state === "thinking") {
      coreGrad.addColorStop(0, "rgba(255, 255, 255, 0.95)");
      coreGrad.addColorStop(0.3, "rgba(168, 85, 247, 0.8)");
      coreGrad.addColorStop(1, "rgba(59, 130, 246, 0)");
    } else if (state === "speaking") {
      coreGrad.addColorStop(0, "rgba(255, 255, 255, 0.95)");
      coreGrad.addColorStop(0.3, "rgba(34, 211, 238, 0.8)");
      coreGrad.addColorStop(1, "rgba(34, 197, 94, 0)");
    } else {
      coreGrad.addColorStop(0, "rgba(255, 255, 255, 0.9)");
      coreGrad.addColorStop(0.3, "rgba(59, 130, 246, 0.7)");
      coreGrad.addColorStop(1, "rgba(34, 211, 238, 0)");
    }

    ctx.beginPath();
    ctx.arc(cx, cy, baseRadius * 0.85, 0, Math.PI * 2);
    ctx.fillStyle = coreGrad;
    ctx.fill();
    ctx.globalCompositeOperation = "source-over";
  }

  return { renderOrb };
}
