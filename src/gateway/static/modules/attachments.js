/* Attachment chips, upload and quick OCR for the web UI. */

export function createAttachmentController({ state, el, escapeHtml, formatBytes, autoGrow }) {
  function renderAttachmentPreview() {
    if (!state.pendingAttachments.length) {
      el.attachmentsPreview.innerHTML = "";
      el.attachmentsPreview.style.display = "none";
      return;
    }
    el.attachmentsPreview.innerHTML = "";
    el.attachmentsPreview.style.display = "flex";

    state.pendingAttachments.forEach(function (att, idx) {
      const chip = document.createElement("div");
      chip.className = "att-chip " + (att.file_type === "image" ? "is-image" : "");

      if (att.file_type === "image") {
        const thumb = document.createElement("img");
        thumb.className = "att-thumb";
        thumb.src = att.url;
        thumb.alt = att.filename;
        chip.appendChild(thumb);
      } else {
        const icon = document.createElement("span");
        icon.textContent = "📄";
        chip.appendChild(icon);
      }

      const info = document.createElement("div");
      info.className = "att-info";
      info.innerHTML = '<span class="att-title">' + escapeHtml(att.filename) + '</span>' +
        '<span class="att-meta"><span>' + formatBytes(att.size_bytes) + '</span>' +
        (att.ocr_available ? '<span class="att-badge">OCR Ready</span>' : '') + '</span>';
      chip.appendChild(info);

      if (att.ocr_available) {
        const ocrBtn = document.createElement("button");
        ocrBtn.className = "att-ocr-btn";
        ocrBtn.type = "button";
        ocrBtn.title = att.content_snippet ? "Text automatically extracted via OCR" : "Extract text from image using local Tesseract OCR";
        ocrBtn.textContent = att.content_snippet ? "✓ Extracted" : "⚡ OCR";
        ocrBtn.addEventListener("click", function () {
          executeQuickOcr(att, ocrBtn);
        });
        chip.appendChild(ocrBtn);
      }

      const closeBtn = document.createElement("button");
      closeBtn.className = "att-close-btn";
      closeBtn.type = "button";
      closeBtn.title = "Remove attachment";
      closeBtn.textContent = "×";
      closeBtn.addEventListener("click", function () {
        state.pendingAttachments.splice(idx, 1);
        renderAttachmentPreview();
      });
      chip.appendChild(closeBtn);

      el.attachmentsPreview.appendChild(chip);
    });
  }

  async function uploadFile(file) {
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        let detail = "HTTP " + response.status;
        try {
          const errData = await response.json();
          if (errData && errData.detail) detail = errData.detail;
        } catch (_) {}
        throw new Error(detail);
      }
      const data = await response.json();
      state.pendingAttachments.push(data);
      renderAttachmentPreview();
    } catch (error) {
      console.error("Upload error:", error);
      alert("Error uploading " + file.name + ": " + error.message);
    }
  }

  async function executeQuickOcr(att, btn) {
    btn.disabled = true;
    btn.textContent = "OCR...";
    try {
      const response = await fetch("/api/tools/execute", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "ocr",
          arguments: { image_path: att.file_path, language: "eng+spa" },
          universe_id: state.universe,
        }),
      });
      const res = await response.json();
      if (res.status === "success" && res.text) {
        att.content_snippet = res.text;
        const current = el.prompt.value.trim();
        const extractedHeader = `[OCR ${att.filename}]:\n${res.text}`;
        el.prompt.value = current ? current + "\n\n" + extractedHeader : extractedHeader;
        autoGrow();
        btn.textContent = "✓ Extracted";
      } else {
        alert("OCR error: " + (res.error || "No text detected"));
        btn.textContent = "⚡ OCR";
        btn.disabled = false;
      }
    } catch (err) {
      alert("OCR request failed: " + err.message);
      btn.textContent = "⚡ OCR";
      btn.disabled = false;
    }
  }

  return { renderAttachmentPreview, uploadFile, executeQuickOcr };
}
