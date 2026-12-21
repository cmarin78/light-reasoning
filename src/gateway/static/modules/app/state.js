/* Shared mutable state and cached DOM handles for app.js. */

export function createAppState() {
  return {
    universe: "univ-default",
    threads: [],
    activeThreadId: null,
    messages: [],
    streaming: false,
    controller: null,
    frame: null,
    pendingAttachments: [],
    searchQuery: "",
    ttsEnabled: false,
  };
}

export function collectElements() {
  return {
    sidebar: document.getElementById("sidebar"),
    scrim: document.getElementById("scrim"),
    menuBtn: document.getElementById("menu-btn"),
    newChat: document.getElementById("new-chat"),
    threadGroups: document.getElementById("thread-groups"),
    threadSearchInput: document.getElementById("thread-search-input"),
    threadSearchClear: document.getElementById("thread-search-clear"),
    threadCount: document.getElementById("thread-count"),
    universeList: document.getElementById("universe-list"),
    universeInput: document.getElementById("universe-input"),
    universeAdd: document.getElementById("universe-add"),
    activeUniverse: document.getElementById("active-universe"),
    gwStatus: document.getElementById("gw-status"),
    gwModel: document.getElementById("gw-model"),
    connStatus: document.getElementById("conn-status"),
    statConcepts: document.getElementById("stat-concepts"),
    statEdges: document.getElementById("stat-edges"),
    statEvents: document.getElementById("stat-events"),
    statDecisions: document.getElementById("stat-decisions"),
    stream: document.getElementById("stream"),
    threadView: document.getElementById("thread-view"),
    empty: document.getElementById("empty-state"),
    chips: document.getElementById("chips"),
    prompt: document.getElementById("prompt"),
    sendBtn: document.getElementById("send-btn"),
    lengthPreset: document.getElementById("length-preset"),
    universesToggle: document.getElementById("universes-toggle"),
    universesBody: document.getElementById("universes-body"),
    attachBtn: document.getElementById("attach-btn"),
    micBtn: document.getElementById("mic-btn"),
    ttsToggleBtn: document.getElementById("tts-toggle-btn"),
    fileInput: document.getElementById("file-input"),
    attachmentsPreview: document.getElementById("attachments-preview"),
    composer: document.querySelector(".composer"),
    slashMenu: document.getElementById("slash-menu"),
    pillGpu: document.getElementById("pill-gpu"),
    pillCpu: document.getElementById("pill-cpu"),
  };
}
