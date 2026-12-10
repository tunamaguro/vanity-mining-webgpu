// The page: the pattern editor, the search loop and the results.
//
// The search itself is Rust compiled to WebAssembly (crates/vanity-web, loaded from
// pkg/vanity_web.js): it runs the GPU kernel, checks patterns and encodes npub/nsec, exactly
// like the command line. Everything else is here, including the random base keys.

import init, {
  BatchTuner,
  Gpu,
  Patterns,
  Searcher,
  conditionError,
  maxBatch,
  maxThreads,
} from "./pkg/vanity_web.js";

const KINDS = ["prefix", "suffix", "contains"];

/** How long one GPU dispatch should take. Long enough that waiting for the result costs little,
 * short enough to stay far from the GPU timeout of the operating system (about 2 s on Windows)
 * and to keep the Stop button quick. */
const TARGET_DISPATCH_MS = 200;
/** Upper limit for the rounds per dispatch, whatever the timing says. */
const MAX_STEPS = 1 << 16;
const PROGRESS_EVERY_MS = 500;

const NPUB_PREFIX = "npub1";

const $ = (id) => document.getElementById(id);

/** The pattern groups being edited: an array of groups, each an array of { kind, text }. */
let groups = [[{ kind: "prefix", text: "" }]];
/** Opened on the first search and kept for the next ones. */
let gpu = null;
/** { stop } while a search runs. */
let running = null;
/** Keys per second of the last search, for the estimate. */
let lastRate = 0;
/** Whether the browser has WebGPU and the module loaded. */
let ready = false;

// ---------------------------------------------------------------------------------------------
// Small DOM helpers

/** h("button", { class: "x", onclick }, "text", child) */
function h(tag, props = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name.startsWith("on")) {
      element.addEventListener(name.slice(2), value);
    } else if (name in element && typeof value !== "string") {
      element[name] = value;
    } else {
      element.setAttribute(name, value);
    }
  }
  element.append(...children);
  return element;
}

function button(label, onclick, props = {}) {
  return h("button", { type: "button", onclick, ...props }, label);
}

// ---------------------------------------------------------------------------------------------
// The pattern editor

function renderGroups() {
  const container = $("groups");
  container.replaceChildren();
  groups.forEach((group, g) => {
    if (g > 0) container.append(h("div", { class: "joiner or" }, "or"));
    const fieldset = h("fieldset", { class: "group" }, h("legend", {}, `Group ${g + 1}`));
    group.forEach((condition, c) => {
      if (c > 0) fieldset.append(h("div", { class: "joiner and" }, "and"));
      fieldset.append(conditionRow(g, c, condition));
    });
    fieldset.append(
      h(
        "div",
        { class: "group-buttons" },
        button("+ Add condition (and)", () => {
          group.push({ kind: "contains", text: "" });
          renderGroups();
          focusText(g, group.length - 1);
        }),
      ),
    );
    container.append(fieldset);
  });
  update();
}

const PLACEHOLDERS = { prefix: "e.g. zap", suffix: "e.g. 7", contains: "e.g. sats" };

function conditionRow(g, c, condition) {
  const kind = h(
    "select",
    {
      "aria-label": `Group ${g + 1}, condition ${c + 1}: where`,
      onchange: () => {
        condition.kind = kind.value;
        text.placeholder = PLACEHOLDERS[condition.kind];
        update();
      },
    },
    ...KINDS.map((k) => h("option", { value: k, selected: k === condition.kind }, k)),
  );
  const text = h("input", {
    type: "text",
    value: condition.text,
    placeholder: PLACEHOLDERS[condition.kind],
    spellcheck: false,
    autocomplete: "off",
    autocapitalize: "off",
    "aria-label": `Group ${g + 1}, condition ${c + 1}: text`,
    "data-group": String(g),
    "data-condition": String(c),
    oninput: () => {
      condition.text = text.value;
      update();
    },
  });
  const remove = button(
    "×",
    () => {
      groups[g].splice(c, 1);
      if (groups[g].length === 0) groups.splice(g, 1);
      if (groups.length === 0) groups = [[{ kind: "prefix", text: "" }]];
      renderGroups();
    },
    { class: "remove", "aria-label": `Remove group ${g + 1}, condition ${c + 1}`, title: "Remove" },
  );
  const message = h("p", { class: "field-error" });
  // Kept on the side so update() can reach them; never serialized.
  condition.ui = { text, message };
  return h("div", { class: "condition" }, h("div", { class: "row" }, kind, text, remove), message);
}

function focusText(g, c) {
  document.querySelector(`input[data-group="${g}"][data-condition="${c}"]`)?.focus();
}

/** The groups in the command line's syntax, or null while a condition is empty or invalid.
 * Shows each condition's problem next to it on the way. */
function checkGroups() {
  let complete = true;
  const texts = groups.map((group) =>
    group
      .map((condition) => {
        const text = condition.text.trim();
        const message = text === "" ? "" : (conditionError(condition.kind, text) ?? "");
        if (text === "" || message !== "") complete = false;
        condition.ui.message.textContent = message;
        condition.ui.text.setAttribute("aria-invalid", String(message !== ""));
        return `${condition.kind}:${text}`;
      })
      .join(","),
  );
  return complete ? texts : null;
}

/** Re-checks the patterns and updates the estimate and the Start button. */
function update() {
  const texts = ready ? checkGroups() : null;
  let estimate = "";
  if (texts) {
    const patterns = new Patterns(texts);
    const expected = 1 / patterns.probability();
    patterns.free();
    estimate = `About 1 in ${human(expected)} keys matches.`;
    if (lastRate > 0) {
      estimate += ` At ${human(lastRate)} keys/s, that is about ${duration(expected / lastRate)} per key.`;
    }
  } else if (ready) {
    estimate = "Fill in every condition to start.";
  }
  $("estimate").textContent = estimate;
  $("start").disabled = !texts || running !== null;
}

// ---------------------------------------------------------------------------------------------
// The search

/** A fresh secret starting point for a search: 32 bytes from the browser's secure generator. */
function randomBase() {
  return crypto.getRandomValues(new Uint8Array(32));
}

/** Reads and checks the options; throws with a message for the user. */
function readOptions() {
  const count = Number($("count").value);
  if (!Number.isInteger(count) || count < 1) throw new Error("Keys to find must be at least 1.");
  const threads = Number($("threads").value);
  const max = maxThreads();
  if (!Number.isInteger(threads) || threads < 1 || threads > max) {
    throw new Error(`GPU threads must be between 1 and ${max}.`);
  }
  // "auto", or a number for a batch the user chose.
  let batch = $("batch").value;
  if (batch !== "auto") {
    batch = Number(batch);
    if (!Number.isInteger(batch) || batch < 1 || batch > maxBatch()) {
      throw new Error(`The batch size must be between 1 and ${maxBatch()}.`);
    }
  }
  return { count, threads, batch, format: $("format").value };
}

async function search() {
  const texts = checkGroups();
  if (!texts || running) return;
  let options;
  try {
    options = readOptions();
  } catch (error) {
    setStatus(error.message, true);
    return;
  }
  // A copy of the groups as they are now, for highlighting the matches later.
  const snapshot = groups.map((group) => group.map(({ kind, text }) => ({ kind, text })));

  running = { stop: false };
  setRunning(true);
  let patterns = null;
  let searcher = null;
  let tuner = null;
  try {
    patterns = new Patterns(texts);
    const expected = 1 / patterns.probability();

    if (!gpu) {
      setStatus("Opening the GPU…");
      gpu = await Gpu.open();
    }
    $("adapter").textContent = `GPU: ${gpu.adapter}`;
    setStatus(`Looking for ${patterns} (about 1 in ${human(expected)} keys)…`);
    // A long search tries larger batches and keeps the fastest (vanity-core's tune module).
    // One tuner for the whole run: after a key, the search starts over with the batch it has.
    tuner =
      options.batch === "auto"
        ? new BatchTuner(options.threads, TARGET_DISPATCH_MS / 1000, options.count * expected)
        : BatchTuner.fixed(options.threads, options.batch);
    searcher = await Searcher.create(gpu, patterns, randomBase(), options.threads, tuner.batch);

    const progress = new Progress(expected);
    let steps = 1;
    let found = 0;
    let settled = tuner.settled;
    while (!running.stop) {
      const started = performance.now();
      const key = await searcher.advance(steps);
      const took = performance.now() - started;
      progress.keys += searcher.keysPerAdvance(steps);

      // Only one key per base: keys from the same base are related, so the other matches of
      // this dispatch are thrown away and the search starts over from a new random base.
      if (key) {
        showKey(key, snapshot, options.format);
        key.free();
        found += 1;
        if (found === options.count) break;
        searcher.restart(randomBase());
      }

      const batch = tuner.record(steps, took / 1000);
      if (batch !== undefined) {
        const points = searcher.pointsPerRound;
        // The old buffers go before the new ones are made.
        searcher.free();
        searcher = null;
        try {
          searcher = await Searcher.create(gpu, patterns, randomBase(), options.threads, batch);
        } catch (error) {
          // A device may not manage a larger batch; keep to the fastest one it did.
          console.warn(`batch ${batch} failed: ${error?.message ?? error}`);
          const fallback = tuner.failed();
          searcher = await Searcher.create(gpu, patterns, randomBase(), options.threads, fallback);
        }
        // As many keys per dispatch as before, so about as long.
        steps = Math.max(1, Math.floor((steps * points) / searcher.pointsPerRound));
      } else {
        steps = nextSteps(steps, took);
      }
      if (!settled && tuner.settled) {
        settled = true;
        const batches = tuner.timedBatches;
        if (batches.length > 1) {
          const rates = tuner.timedRates;
          const timed = Array.from(batches, (b, i) => `${b}: ${human(rates[i])} keys/s`);
          $("adapter").textContent =
            `GPU: ${gpu.adapter} · batch ${tuner.batch} (timed ${timed.join(", ")})`;
        }
      }
      progress.show();
    }
    lastRate = progress.rate();
    progress.clear();
    const summary = `${human(progress.keys)} keys in ${duration(progress.elapsed())} (${human(lastRate)} keys/s)`;
    setStatus(
      running.stop
        ? `Stopped after ${summary}, with ${found} found.`
        : `Found ${found} after ${summary}.`,
    );
  } catch (error) {
    setStatus(`Error: ${error?.message ?? error}`, true);
    // The device may be lost; open a new one next time.
    gpu?.free();
    gpu = null;
  } finally {
    searcher?.free();
    tuner?.free();
    patterns?.free();
    running = null;
    setRunning(false);
  }
}

/** Scales the keys per lane so the next dispatch takes about TARGET_DISPATCH_MS, changing it at
 * most twofold at a time so one odd measurement does not throw it off. */
function nextSteps(steps, tookMs) {
  const ratio = TARGET_DISPATCH_MS / Math.max(tookMs, 0.001);
  // Rounded, not truncated: truncating would shrink e.g. 2 rounds that took 1% too long to 1.
  const next = Math.round(steps * Math.min(Math.max(ratio, 0.5), 2));
  return Math.min(Math.max(next, 1), MAX_STEPS);
}

function setRunning(isRunning) {
  $("stop").hidden = !isRunning;
  $("stop").disabled = false;
  $("start").hidden = isRunning;
  update();
}

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

class Progress {
  constructor(expected) {
    this.started = performance.now();
    this.lastShown = this.started;
    this.keys = 0;
    this.expected = expected;
  }

  elapsed() {
    return (performance.now() - this.started) / 1000;
  }

  rate() {
    return this.keys / Math.max(this.elapsed(), 1e-9);
  }

  show() {
    const now = performance.now();
    if (now - this.lastShown < PROGRESS_EVERY_MS) return;
    this.lastShown = now;
    const rate = this.rate();
    $("progress").textContent =
      `${human(this.keys)} keys · ${human(rate)} keys/s · ${duration(this.elapsed())} elapsed · ` +
      `about ${duration(this.expected / rate)} per match`;
  }

  clear() {
    $("progress").textContent = "";
  }
}

// ---------------------------------------------------------------------------------------------
// Results

function showKey(key, snapshot, format) {
  $("results-section").hidden = false;
  const npub = key.npub;
  const rows =
    format === "hex"
      ? [
          keyRow("public key", hex(key.publicKey), false),
          keyRow("secret key", hex(key.secretKey), true),
        ]
      : [keyRow("npub", highlighted(npub, snapshot[key.group]), false, npub), keyRow("nsec", key.nsec, true)];
  $("results").append(
    h("li", { class: "key" }, h("div", { class: "pattern" }, key.pattern), ...rows),
  );
}

/** One labelled value with a copy button; secrets stay hidden until shown. `content` may be a
 * node (the highlighted npub), in which case `text` is what gets copied. */
function keyRow(label, content, secret, text = content) {
  const value = h("code", { class: "value" }, content);
  const buttons = [];
  if (secret) {
    value.classList.add("hidden-secret");
    const toggle = button("Show", () => {
      const hidden = value.classList.toggle("hidden-secret");
      toggle.textContent = hidden ? "Show" : "Hide";
    });
    buttons.push(toggle);
  }
  const copy = button("Copy", async () => {
    try {
      await navigator.clipboard.writeText(text);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Copy failed";
    }
    setTimeout(() => (copy.textContent = "Copy"), 1500);
  });
  buttons.push(copy);
  return h(
    "div",
    { class: "key-row" },
    h("span", { class: "label" }, label),
    value,
    h("span", { class: "key-buttons" }, ...buttons),
  );
}

/** The npub with the characters the group's conditions matched in <mark>. */
function highlighted(npub, group) {
  const chars = npub.slice(NPUB_PREFIX.length);
  const marked = new Array(chars.length).fill(false);
  for (const { kind, text } of group) {
    let t = text.trim().toLowerCase();
    if (kind === "prefix" && t.startsWith(NPUB_PREFIX)) t = t.slice(NPUB_PREFIX.length);
    const start =
      kind === "prefix" ? 0 : kind === "suffix" ? chars.length - t.length : chars.indexOf(t);
    if (start < 0) continue;
    for (let i = start; i < start + t.length; i++) marked[i] = true;
  }
  const fragment = document.createDocumentFragment();
  fragment.append(NPUB_PREFIX);
  let i = 0;
  while (i < chars.length) {
    let j = i;
    while (j < chars.length && marked[j] === marked[i]) j++;
    const run = chars.slice(i, j);
    fragment.append(marked[i] ? h("mark", {}, run) : run);
    i = j;
  }
  return fragment;
}

// ---------------------------------------------------------------------------------------------
// Formatting, as in the command line

/** 1234567 → "1.2M"; beyond the units, "1.2e+21". */
function human(n) {
  if (n >= 1e21) return n.toExponential(1);
  const units = [
    [1e18, "E"],
    [1e15, "P"],
    [1e12, "T"],
    [1e9, "G"],
    [1e6, "M"],
    [1e3, "k"],
  ];
  const unit = units.find(([scale]) => n >= scale);
  return unit ? `${(n / unit[0]).toFixed(1)}${unit[1]}` : n.toFixed(0);
}

/** Seconds as a rough human duration. */
function duration(seconds) {
  const units = [
    [365.25 * 86400, "years"],
    [86400, "days"],
    [3600, "h"],
    [60, "min"],
    [1, "s"],
  ];
  if (seconds >= 1e3 * units[0][0]) return `${human(seconds / units[0][0])} years`;
  const unit = units.find(([scale]) => seconds >= scale);
  return unit ? `${(seconds / unit[0]).toFixed(1)} ${unit[1]}` : `${(seconds * 1e3).toFixed(0)} ms`;
}

function hex(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

// ---------------------------------------------------------------------------------------------
// Start-up

async function main() {
  renderGroups();
  $("add-group").addEventListener("click", () => {
    groups.push([{ kind: "contains", text: "" }]);
    renderGroups();
    focusText(groups.length - 1, 0);
  });
  $("start").addEventListener("click", search);
  $("stop").addEventListener("click", () => {
    if (running) running.stop = true;
    $("stop").disabled = true;
    setStatus("Stopping after this round…");
  });

  if (!navigator.gpu) {
    $("unsupported").hidden = false;
    return;
  }
  try {
    await init();
  } catch (error) {
    setStatus(`Could not load the search module: ${error?.message ?? error}`, true);
    return;
  }
  ready = true;
  update();
}

main();
