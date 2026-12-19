/**
 * DOM-stub smoke harness for the web UI scripts.
 *
 * Loads each given script as an ES module under a minimal browser-like
 * environment and reports whether it evaluated without a ReferenceError or
 * TypeError. It does not test behavior: it is the safety net that lets the
 * UI scripts be split into modules without a real browser.
 *
 * Usage: node scripts/frontend_dom_smoke.mjs src/gateway/static/voice.js [...]
 */

import { pathToFileURL } from "node:url";
import { resolve } from "node:path";

function anyProxy() {
  const target = function () {
    return anyProxy();
  };
  return new Proxy(target, {
    get(_target, prop) {
      if (prop === Symbol.toPrimitive) return () => 0;
      if (prop === "then") return undefined; // never look like a promise
      if (prop === Symbol.iterator) return function* () {};
      return anyProxy();
    },
    set() {
      return true;
    },
    apply() {
      return anyProxy();
    },
    construct() {
      return anyProxy();
    },
  });
}

function makeElement(tag = "div") {
  const target = {
    tagName: String(tag).toUpperCase(),
    value: "",
    textContent: "",
    innerHTML: "",
    className: "",
    checked: false,
    files: [],
    options: [],
    style: {},
    dataset: {},
    width: 640,
    height: 480,
    classList: {
      add() {},
      remove() {},
      toggle() {},
      contains() {
        return false;
      },
    },
    getContext() {
      return anyProxy();
    },
    addEventListener() {},
    removeEventListener() {},
    appendChild() {},
    removeChild() {},
    querySelector() {
      return makeElement();
    },
    querySelectorAll() {
      return [];
    },
    focus() {},
    play() {
      return Promise.resolve();
    },
    pause() {},
  };
  return new Proxy(target, {
    get(t, prop) {
      if (prop in t) return t[prop];
      if (prop === Symbol.iterator) return function* () {};
      return () => undefined;
    },
    set(t, prop, value) {
      t[prop] = value;
      return true;
    },
  });
}

function installStubs() {
  const document = {
    getElementById: () => makeElement(),
    createElement: (tag) => makeElement(tag),
    querySelector: () => makeElement(),
    querySelectorAll: () => [],
    addEventListener() {},
    body: makeElement("body"),
    documentElement: makeElement("html"),
  };
  globalThis.document = document;
  globalThis.window = globalThis;
  globalThis.innerWidth = 1280;
  globalThis.innerHeight = 720;
  globalThis.devicePixelRatio = 1;
  globalThis.addEventListener = () => {};
  globalThis.matchMedia = () => ({
    matches: false,
    addEventListener() {},
    removeEventListener() {},
  });
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: { getItem: () => null, setItem() {}, removeItem() {} },
  });
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      language: "es-AR",
      mediaDevices: { getUserMedia: async () => ({ getTracks: () => [] }) },
    },
  });
  globalThis.fetch = async () => ({
    ok: true,
    json: async () => ({ voices: ["af_heart"], default: "af_heart", status: "ok" }),
    blob: async () => new Blob([]),
    text: async () => "",
  });
  globalThis.Audio = class {
    constructor() {}
    play() {
      return Promise.resolve();
    }
    pause() {}
  };
  globalThis.AudioContext = class {
    constructor() {
      this.destination = anyProxy();
      this.state = "running";
    }
    createAnalyser() {
      return anyProxy();
    }
    createMediaElementSource() {
      return anyProxy();
    }
    resume() {
      return Promise.resolve();
    }
  };
  globalThis.MediaRecorder = class {
    constructor() {
      this.state = "inactive";
    }
    start() {}
    stop() {}
  };
  globalThis.requestAnimationFrame = () => 0;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.setInterval = () => 0;
  globalThis.clearInterval = () => {};
  globalThis.URL.createObjectURL = () => "blob:stub";
  globalThis.URL.revokeObjectURL = () => {};
  globalThis.speechSynthesis = { speak() {}, cancel() {} };
  globalThis.SpeechSynthesisUtterance = class {};
}

installStubs();

const scripts = process.argv.slice(2);
if (!scripts.length) {
  console.error("usage: node scripts/frontend_dom_smoke.mjs <script.js> [...]");
  process.exit(2);
}

let failed = false;
for (const script of scripts) {
  const path = resolve(script);
  try {
    await import(pathToFileURL(path).href);
    console.log(`OK ${script}`);
  } catch (error) {
    failed = true;
    console.log(`FAIL ${script}: ${error.name}: ${error.message}`);
    console.log(error.stack);
  }
}
process.exit(failed ? 1 : 0);
