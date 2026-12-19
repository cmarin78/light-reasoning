/* Stream viewport helpers: visibility, auto-scroll and coalesced rendering. */

export function createStreamView({ state, stream, renderMath, enhanceCodeBlocks }) {
  function isNearBottom() {
    const gap = stream.scrollHeight - stream.scrollTop - stream.clientHeight;
    return gap < 120;
  }

  function scrollToBottom(force) {
    if (force || isNearBottom()) {
      stream.scrollTop = stream.scrollHeight;
    }
  }

  function scheduleRender(content) {
    if (state.frame) return;
    state.frame = window.requestAnimationFrame(function () {
      state.frame = null;
      renderMath(content);
      enhanceCodeBlocks(content);
      scrollToBottom(false);
    });
  }

  return { isNearBottom, scheduleRender, scrollToBottom };
}
