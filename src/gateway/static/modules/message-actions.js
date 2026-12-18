/* Message editing and retry actions of the web UI. */

export function createMessageActions({
  activeThread,
  el,
  renderConversation,
  saveThreads,
  state,
  streamAssistantTurn,
  syncThreadToServer,
}) {
  function startEditingUserMessage(msgNode, message, msgIdx) {
    if (state.streaming) return;
    const bubble = msgNode.querySelector(".bubble");
    const content = msgNode.querySelector(".content");
    const actions = msgNode.querySelector(".msg-actions");

    if (bubble.querySelector(".msg-edit-box")) return;

    content.style.display = "none";
    if (actions) actions.style.display = "none";

    const editBox = document.createElement("div");
    editBox.className = "msg-edit-box";

    const textarea = document.createElement("textarea");
    textarea.className = "msg-edit-textarea";
    const initialText = message.display_content || message.content || "";
    textarea.value = initialText;

    const footer = document.createElement("div");
    footer.className = "msg-edit-footer";

    const cancelBtn = document.createElement("button");
    cancelBtn.className = "msg-edit-btn cancel";
    cancelBtn.type = "button";
    cancelBtn.textContent = "Cancelar";

    const saveBtn = document.createElement("button");
    saveBtn.className = "msg-edit-btn submit";
    saveBtn.type = "button";
    saveBtn.textContent = "Guardar y Reenviar";

    footer.appendChild(cancelBtn);
    footer.appendChild(saveBtn);
    editBox.appendChild(textarea);
    editBox.appendChild(footer);
    bubble.appendChild(editBox);

    textarea.focus();
    textarea.style.height = "auto";
    textarea.style.height = Math.max(72, textarea.scrollHeight + 4) + "px";

    textarea.addEventListener("input", function () {
      textarea.style.height = "auto";
      textarea.style.height = Math.max(72, textarea.scrollHeight + 4) + "px";
    });

    function cancel() {
      editBox.remove();
      content.style.display = "";
      if (actions) actions.style.display = "";
    }

    function submit() {
      const newText = textarea.value.trim();
      if (!newText) return;
      executeEditUserMessage(msgIdx, newText);
    }

    cancelBtn.addEventListener("click", cancel);
    saveBtn.addEventListener("click", submit);

    textarea.addEventListener("keydown", function (e) {
      if (e.key === "Escape") {
        e.preventDefault();
        cancel();
      } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        submit();
      }
    });
  }

  async function retryAssistantResponse(msgIdx) {
    if (state.streaming) return;
    const thread = activeThread();
    if (!thread || !thread.messages.length) return;

    let targetIdx = typeof msgIdx === "number" ? msgIdx : -1;
    if (targetIdx < 0 || targetIdx >= thread.messages.length) {
      for (let i = thread.messages.length - 1; i >= 0; i--) {
        if (thread.messages[i].role === "assistant") {
          targetIdx = i;
          break;
        }
      }
    }
    if (targetIdx < 0) return;

    // Truncate thread to targetIdx
    thread.messages = thread.messages.slice(0, targetIdx);

    const assistant = {
      role: "assistant",
      content: "",
      warnings: [],
      telemetry: null,
      finish_reason: null,
      stopped_reason: null,
    };
    thread.messages.push(assistant);
    thread.updated_at = Date.now();
    state.messages = thread.messages;
    saveThreads();
    syncThreadToServer(thread);

    renderConversation();

    const nodes = el.threadView.querySelectorAll(".msg.assistant");
    const node = nodes[nodes.length - 1];
    if (node) {
      await streamAssistantTurn(thread, assistant, node);
    }
  }

  async function executeEditUserMessage(msgIdx, newText) {
    if (state.streaming) return;
    const thread = activeThread();
    if (!thread || msgIdx < 0 || msgIdx >= thread.messages.length) return;

    const oldMsg = thread.messages[msgIdx];
    thread.messages = thread.messages.slice(0, msgIdx);

    let promptWithAttachments = newText.trim();
    if (oldMsg.attachments && oldMsg.attachments.length) {
      const parts = [];
      oldMsg.attachments.forEach(function (att) {
        if (att.file_type === "image") {
          let imgBlock = "[Attached Image: " + att.file_path + " (" + att.filename + ")]";
          if (att.content_snippet && att.content_snippet.trim()) {
            imgBlock += "\n[Extracted Text via OCR]:\n```\n" + att.content_snippet.trim() + "\n```";
          }
          parts.push(imgBlock);
        } else if (att.file_type === "text") {
          parts.push("[Attached File: " + att.filename + "]\n```\n" + (att.content_snippet || "") + "\n```");
        } else {
          parts.push("[Attached File: " + att.file_path + " (" + att.filename + ")]");
        }
      });
      const defaultInstruction = "Por favor analiza y describe detalladamente el contenido de los archivos adjuntos.";
      promptWithAttachments = parts.join("\n\n") + "\n\n" + (newText.trim() || defaultInstruction);
    }

    const userMessage = {
      role: "user",
      content: promptWithAttachments,
      display_content: newText.trim() || (oldMsg.attachments && oldMsg.attachments.length ? "Analizar archivo(s) adjunto(s)" : ""),
      attachments: oldMsg.attachments || [],
      telemetry: null,
    };
    thread.messages.push(userMessage);

    const assistant = {
      role: "assistant",
      content: "",
      warnings: [],
      telemetry: null,
      finish_reason: null,
      stopped_reason: null,
    };
    thread.messages.push(assistant);
    thread.updated_at = Date.now();
    state.messages = thread.messages;
    saveThreads();
    syncThreadToServer(thread);

    renderConversation();

    const nodes = el.threadView.querySelectorAll(".msg.assistant");
    const node = nodes[nodes.length - 1];
    if (node) {
      await streamAssistantTurn(thread, assistant, node);
    }
  }

  /* ---------------------------------------------------------------- slash commands */

  return { executeEditUserMessage, retryAssistantResponse, startEditingUserMessage };
}
