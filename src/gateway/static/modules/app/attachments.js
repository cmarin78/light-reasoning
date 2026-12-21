/* Attachment wiring: picker button, file input, drag-and-drop and paste. */

export function wireAttachments(app) {
  const el = app.el;
  const uploadFile = app.attachments.uploadFile;

  el.attachBtn.addEventListener("click", function () {
    el.fileInput.click();
  });

  el.fileInput.addEventListener("change", function (e) {
    const files = Array.from(e.target.files || []);
    files.forEach(uploadFile);
    el.fileInput.value = "";
  });

  ["dragenter", "dragover"].forEach(function (eventName) {
    el.composer.addEventListener(eventName, function (e) {
      e.preventDefault();
      e.stopPropagation();
      el.composer.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach(function (eventName) {
    el.composer.addEventListener(eventName, function (e) {
      e.preventDefault();
      e.stopPropagation();
      el.composer.classList.remove("drag-over");
    });
  });

  el.composer.addEventListener("drop", function (e) {
    if (e.dataTransfer && e.dataTransfer.files) {
      Array.from(e.dataTransfer.files).forEach(uploadFile);
    }
  });

  el.prompt.addEventListener("paste", function (e) {
    const items = (e.clipboardData || window.clipboardData).items || [];
    for (let i = 0; i < items.length; i += 1) {
      if (items[i].kind === "file") {
        const file = items[i].getAsFile();
        if (file) {
          uploadFile(file);
          e.preventDefault();
        }
      }
    }
  });
}
