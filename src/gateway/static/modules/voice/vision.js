/* Camera scene perception of the voice dialogue. */

const VISUAL_KEYWORDS =
  /(veo|ves|viendo|cámara|pantalla|diagrama|mirá|mira|leé|lee|qué hay|quién está)/i;

/**
 * When the person asks about what is visible and the camera is streaming,
 * describe the current frame (and OCR text) and append it to the prompt.
 */
export function createScenePerception({ vision, video, report }) {
  async function augmentPrompt(userText, userPrompt) {
    if (!(vision.getStream() && VISUAL_KEYWORDS.test(userText) && video.readyState >= 2)) {
      return userPrompt;
    }

    try {
      const offCanvas = document.createElement("canvas");
      offCanvas.width = 640;
      offCanvas.height = 480;
      offCanvas.getContext("2d").drawImage(video, 0, 0, 640, 480);
      const sceneB64 = offCanvas.toDataURL("image/jpeg", 0.75);
      const sceneResp = await fetch("/api/vision/scene", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: sceneB64 }),
      });
      if (sceneResp.ok) {
        const sceneData = await sceneResp.json();
        if (sceneData.description) {
          return (
            userPrompt +
            `\n[PERCEPCIÓN VISUAL DE ESCENA Y TEXTO OCR: ${sceneData.description}]`
          );
        }
      }
    } catch (err) {
      report("Scene analysis error:", err);
    }
    return userPrompt;
  }

  return { augmentPrompt };
}
