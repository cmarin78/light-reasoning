/* The user turn entry: command dispatch, thread bookkeeping and streaming. */

export function createTurnSender({
  activeThread,
  attachments,
  composer,
  createThread,
  el,
  messageNodeRenderer,
  renderAttachmentPreview,
  renderConversation,
  renderThreads,
  saveThreads,
  showClusterStatus,
  showGraphStats,
  showHelpCard,
  slashMenu,
  state,
  streamAssistantTurn,
  streamGoalTurn,
  syncThreadToServer,
  threadTitle,
}) {
async function send(text) {
  if (state.streaming || (!text.trim() && !state.pendingAttachments.length)) return;

  const attachments = state.pendingAttachments.slice();
  state.pendingAttachments = [];
  renderAttachmentPreview();

  let thread = activeThread();
  if (!thread) {
    thread = createThread();
  }

  let promptWithAttachments = text.trim();
  if (attachments.length) {
    const parts = [];
    attachments.forEach(function (att) {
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
    promptWithAttachments = parts.join("\n\n") + "\n\n" + (text.trim() || defaultInstruction);
  }

  const userMessage = {
    role: "user",
    content: promptWithAttachments,
    display_content: text.trim() || (attachments.length ? "Analizar archivo(s) adjunto(s)" : ""),
    attachments: attachments,
    telemetry: null,
  };
  thread.messages.push(userMessage);
  const initialTitle = text || (attachments[0] && attachments[0].filename) || "Attached file";
  thread.title = thread.title === "New chat" ? threadTitle(initialTitle) : thread.title;
  thread.updated_at = Date.now();
  state.messages = thread.messages;
  saveThreads();
  syncThreadToServer(thread);
  renderThreads();

  el.empty.style.display = "none";
  const userNode = messageNodeRenderer.messageNode(userMessage, thread.messages.length - 1);
  el.threadView.appendChild(userNode);

  const assistant = {
    role: "assistant",
    content: "",
    warnings: [],
    telemetry: null,
    finish_reason: null,
    stopped_reason: null,
  };
  thread.messages.push(assistant);
  const node = messageNodeRenderer.messageNode(assistant, thread.messages.length - 1);
  el.threadView.appendChild(node);

  el.prompt.value = "";
  composer.autoGrow();
  slashMenu.hide();

  const trimmedCmd = text.trim();
  if (trimmedCmd.startsWith("/goal")) {
    await streamGoalTurn(thread, assistant, node, trimmedCmd);
  } else if (trimmedCmd.startsWith("/cluster")) {
    await showClusterStatus(thread, assistant, node);
  } else if (trimmedCmd.startsWith("/stats")) {
    await showGraphStats(thread, assistant, node);
  } else if (trimmedCmd.startsWith("/help")) {
    showHelpCard(thread, assistant, node);
  } else if (trimmedCmd.startsWith("/clear")) {
    thread.messages = [];
    saveThreads();
    renderConversation();
  } else {
    await streamAssistantTurn(thread, assistant, node);
  }
}

  return { send };
}
