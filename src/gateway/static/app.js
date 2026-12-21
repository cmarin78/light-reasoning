import { escapeHtml } from "./modules/markdown.js";
import { enhanceCodeBlocks, renderMath } from "./modules/rendering.js";
import { formatBytes, highlightText } from "./modules/display.js";
import { createAttachmentController } from "./modules/attachments.js";
import { createCommandCards } from "./modules/command-cards.js";
import { createComposer } from "./modules/composer.js";
import { createConversationRenderer } from "./modules/conversation.js";
import { SLASH_COMMANDS, createSlashMenu } from "./modules/slash-menu.js";
import { createSpeechOutput } from "./modules/speech-output.js";
import { createTurnSender } from "./modules/turn-sender.js";
import { createStatusRefresher } from "./modules/status.js";
import { createShellController } from "./modules/shell.js";
import { createFrameHandler } from "./modules/sse-frames.js";
import { createGoalStream } from "./modules/goal-stream.js";
import { createMessageActions } from "./modules/message-actions.js";
import { createMessageNodeRenderer } from "./modules/message-node.js";
import { createStreamView } from "./modules/stream-view.js";
import { createUniverseList } from "./modules/universe-list.js";
import { createThreadList } from "./modules/thread-list.js";
import { renderFinishNote } from "./modules/message-meta.js";
import { groupThreads, syncThreadToServer, threadTitle } from "./modules/threads.js";
import { createAppState, collectElements } from "./modules/app/state.js";
import { configureMarked } from "./modules/app/markdown.js";
import { createThreadManager } from "./modules/app/threads.js";
import { createChatStreamer } from "./modules/app/chat-stream.js";
import { wireSidebar } from "./modules/app/sidebar.js";
import { wireInput } from "./modules/app/input.js";
import { wireAttachments } from "./modules/app/attachments.js";
import { wireAudio } from "./modules/app/audio.js";

(function () {
  "use strict";

  const app = {
    state: createAppState(),
    el: collectElements(),
  };

  /* ---------------------------------------------------------------- utils */
  configureMarked();

  /* ---------------------------------------------------------------- scroll */
  app.streamView = createStreamView({
    state: app.state,
    stream: app.el.stream,
    renderMath,
    enhanceCodeBlocks,
  });

  app.speechOutput = createSpeechOutput();
  Object.assign(app, createThreadManager(app));

  /* ---------------------------------------------------------------- threads */
  app.threadList = createThreadList({
    el: app.el,
    state: app.state,
    escapeHtml,
    highlightText,
    groupThreads,
    searchThreads: app.searchThreads,
    selectThread: app.selectThread,
    deleteThread: app.deleteThread,
  });

  /* ---------------------------------------------------------------- render */
  Object.assign(app, createChatStreamer(app));

  app.messageActions = createMessageActions({
    activeThread: app.activeThread,
    el: app.el,
    renderConversation: () => app.conversationRenderer.renderConversation(),
    saveThreads: app.saveThreads,
    state: app.state,
    streamAssistantTurn: app.streamAssistantTurn,
    syncThreadToServer,
  });

  app.messageNodeRenderer = createMessageNodeRenderer({
    activeThread: app.activeThread,
    continueGeneration: app.continueGeneration,
    messageActions: app.messageActions,
    renderConversation: () => app.conversationRenderer.renderConversation(),
    renderFinishNote,
    speakText: app.speechOutput.speak,
    state: app.state,
  });

  app.composer = createComposer({ state: app.state, el: app.el });
  app.conversationRenderer = createConversationRenderer({
    el: app.el,
    state: app.state,
    messageNodeRenderer: app.messageNodeRenderer,
    streamView: app.streamView,
  });

  /* ---------------------------------------------------------------- sidebar */
  app.shell = createShellController({
    el: app.el,
    state: app.state,
    activeThread: app.activeThread,
    saveThreads: app.saveThreads,
    syncThreadToServer,
    speakText: app.speechOutput.speak,
    renderThreads: app.threadList.renderThreads,
  });

  app.universeList = createUniverseList({
    el: app.el,
    state: app.state,
    setUniverse: app.shell.setUniverse,
    toggleSidebar: app.shell.toggleSidebar,
  });

  wireSidebar(app);

  /* ---------------------------------------------------------------- uploads & attachments */
  app.attachments = createAttachmentController({
    state: app.state,
    el: app.el,
    escapeHtml,
    formatBytes,
    autoGrow: app.composer.autoGrow,
  });

  wireAttachments(app);

  /* ---------------------------------------------------------------- health */
  app.statusRefresher = createStatusRefresher({ el: app.el, renderUniverses: app.universeList.renderUniverses });

  /* ---------------------------------------------------------------- chat */
  app.slashMenu = createSlashMenu({
    menu: app.el.slashMenu,
    prompt: app.el.prompt,
    commands: SLASH_COMMANDS,
    escapeHtml,
    autoGrow: app.composer.autoGrow,
  });

  app.commandCards = createCommandCards({
    marked: window.marked,
    saveThreads: app.saveThreads,
    slashCommands: SLASH_COMMANDS,
  });

  app.goalStream = createGoalStream({
    composer: app.composer,
    marked: window.marked,
    saveThreads: app.saveThreads,
    state: app.state,
    streamView: app.streamView,
  });

  setInterval(app.statusRefresher.refreshClusterStatus, 8000);

  app.turnSender = createTurnSender({
    activeThread: app.activeThread,
    attachments: app.attachments,
    composer: app.composer,
    createThread: app.createThread,
    el: app.el,
    messageNodeRenderer: app.messageNodeRenderer,
    renderAttachmentPreview: app.attachments.renderAttachmentPreview,
    renderConversation: app.conversationRenderer.renderConversation,
    renderThreads: app.threadList.renderThreads,
    saveThreads: app.saveThreads,
    showClusterStatus: app.commandCards.showClusterStatus,
    showGraphStats: app.commandCards.showGraphStats,
    showHelpCard: app.commandCards.showHelpCard,
    slashMenu: app.slashMenu,
    state: app.state,
    streamAssistantTurn: app.streamAssistantTurn,
    streamGoalTurn: app.goalStream.streamGoalTurn,
    syncThreadToServer,
    threadTitle,
  });

  app.frameHandler = createFrameHandler({
    scheduleRender: app.streamView.scheduleRender,
  });

  /* ---------------------------------------------------------------- input */
  wireInput(app);

  /* ---------------------------------------------------------------- sensory audio (STT / TTS) */
  wireAudio(app);

  /* ---------------------------------------------------------------- boot */
  app.loadThreads();
  if (app.state.threads.length) {
    const latest = app.state.threads[0];
    app.state.activeThreadId = latest.id;
    app.state.messages = latest.messages;
    if (latest.universe_id) app.state.universe = latest.universe_id;
    app.el.lengthPreset.value = latest.max_tokens !== undefined ? String(latest.max_tokens) : "-1";
  } else {
    app.createThread();
  }
  app.threadList.renderThreads();
  app.conversationRenderer.renderConversation();
  app.syncThreadsFromServer();
  app.statusRefresher.refreshHealth();
  app.statusRefresher.refreshUniverses();
  app.statusRefresher.refreshStats();
  app.statusRefresher.refreshClusterStatus();
  setInterval(app.statusRefresher.refreshHealth, 15000);
  setInterval(app.statusRefresher.refreshStats, 10000);
  setInterval(app.statusRefresher.refreshClusterStatus, 8000);
  app.el.prompt.focus();
})();
