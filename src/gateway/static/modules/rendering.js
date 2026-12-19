/* DOM rendering helpers shared by the web UI. */

export function renderMath(root) {
  if (!root || !window.renderMathInElement) return;
  try {
    window.renderMathInElement(root, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\[", right: "\\]", display: true },
        { left: "$", right: "$", display: false },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
      ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code", "option"],
    });
  } catch (error) {
    /* math rendering is best effort */
  }
}

/* ---------------------------------------------------------------- code */
export function enhanceCodeBlocks(root) {
  if (window.hljs) {
    root.querySelectorAll("pre code").forEach(function (block) {
      if (!block.classList.contains("hljs")) {
        try {
          window.hljs.highlightElement(block);
        } catch (error) {
          /* highlighting is best effort */
        }
      }
    });
  }

  root.querySelectorAll("pre").forEach(function (pre) {
    if (pre.parentElement && pre.parentElement.classList.contains("code-block-wrapper")) {
      return;
    }
    const code = pre.querySelector("code");
    let lang = "code";
    if (code) {
      const match = (code.className || "").match(/language-([a-zA-Z0-9_+-]+)/);
      if (match && match[1]) {
        lang = match[1];
      }
    }

    const wrapper = document.createElement("div");
    wrapper.className = "code-block-wrapper";

    const header = document.createElement("div");
    header.className = "code-block-header";

    const badge = document.createElement("span");
    badge.className = "code-lang-tag";
    badge.textContent = lang;

    const copyBtn = document.createElement("button");
    copyBtn.className = "code-copy-btn";
    copyBtn.type = "button";
    copyBtn.innerHTML = '📋 <span>Copy</span>';

    copyBtn.addEventListener("click", function () {
      const val = code ? code.innerText : pre.innerText;
      const setCopied = function () {
        copyBtn.innerHTML = '✓ <span style="color:var(--ok);">Copied</span>';
        setTimeout(function () {
          copyBtn.innerHTML = '📋 <span>Copy</span>';
        }, 1500);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(val).then(setCopied).catch(function () {});
      } else {
        const area = document.createElement("textarea");
        area.value = val;
        document.body.appendChild(area);
        area.select();
        try { document.execCommand("copy"); setCopied(); } catch (e) {}
        document.body.removeChild(area);
      }
    });

    header.appendChild(badge);
    header.appendChild(copyBtn);

    pre.parentNode.insertBefore(wrapper, pre);
    wrapper.appendChild(header);
    wrapper.appendChild(pre);
  });
}
