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
import { applyLanguage, conditionMessage, currentLanguage, setLanguage, t } from "./i18n.js";
import { PRESETS, THREAD_SUGGESTIONS, detectPreset } from "./preset.js";

const KINDS = ["prefix", "suffix", "contains"];

/** How long one GPU dispatch should take, unless the preset says otherwise. Long enough that
 * waiting for the result costs little, short enough to stay far from the GPU timeout of the
 * operating system (about 2 s on Windows) and to keep the Stop button quick. */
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
/** The status line as a function, so it can be written again in another language. */
let status = null;
/** The preset picked for this device, as detectPreset() returns it. */
let detected = null;
/** Whether the user changed the preset, the threads or the batch (before the guess came). */
let optionsTouched = false;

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
    if (g > 0) container.append(h("div", { class: "joiner or" }, t("or")));
    const fieldset = h("fieldset", { class: "group" }, h("legend", {}, t("group", { n: g + 1 })));
    group.forEach((condition, c) => {
      if (c > 0) fieldset.append(h("div", { class: "joiner and" }, t("and")));
      fieldset.append(conditionRow(g, c, condition));
    });
    fieldset.append(
      h(
        "div",
        { class: "group-buttons" },
        button(t("addCondition"), () => {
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

function conditionRow(g, c, condition) {
  const position = { g: g + 1, c: c + 1 };
  const kind = h(
    "select",
    {
      "aria-label": t("conditionWhere", position),
      onchange: () => {
        condition.kind = kind.value;
        text.placeholder = t(`placeholder.${condition.kind}`);
        update();
      },
    },
    ...KINDS.map((k) => h("option", { value: k, selected: k === condition.kind }, t(`kind.${k}`))),
  );
  const text = h("input", {
    type: "text",
    value: condition.text,
    placeholder: t(`placeholder.${condition.kind}`),
    spellcheck: false,
    autocomplete: "off",
    autocapitalize: "off",
    "aria-label": t("conditionText", position),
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
    { class: "remove", "aria-label": t("conditionRemove", position), title: t("remove") },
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
        condition.ui.message.textContent = conditionMessage(message);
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
    estimate = t("estimate", { expected: human(expected) });
    if (lastRate > 0) {
      estimate += t("estimateTime", {
        rate: human(lastRate),
        time: duration(expected / lastRate),
      });
    }
  } else if (ready) {
    estimate = t("fillIn");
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
  if (!Number.isInteger(count) || count < 1) throw new Error(t("errorCount"));
  const threads = Number($("threads").value);
  const max = maxThreads();
  if (!Number.isInteger(threads) || threads < 1 || threads > max) {
    throw new Error(t("errorThreads", { max }));
  }
  // "auto", or a number for a batch the user chose.
  let batch = $("batch").value;
  if (batch !== "auto") {
    batch = Number(batch);
    if (!Number.isInteger(batch) || batch < 1 || batch > maxBatch()) {
      throw new Error(t("errorBatch", { max: maxBatch() }));
    }
  }
  const preset = PRESETS[$("preset").value];
  const dispatchMs = preset?.dispatchMs ?? TARGET_DISPATCH_MS;
  return { count, threads, batch, dispatchMs, format: $("format").value };
}

async function search() {
  const texts = checkGroups();
  if (!texts || running) return;
  let options;
  try {
    options = readOptions();
  } catch (error) {
    setStatus(() => error.message, true);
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
      setStatus(() => t("opening"));
      gpu = await Gpu.open();
    }
    const adapter = gpu.adapter;
    $("adapter").textContent = t("gpu", { adapter });
    const looking = { patterns: patterns.toString(), expected: human(expected) };
    setStatus(() => t("looking", looking));
    // A long search tries larger batches and keeps the fastest (vanity-core's tune module).
    // One tuner for the whole run: after a key, the search starts over with the batch it has.
    tuner =
      options.batch === "auto"
        ? new BatchTuner(options.threads, options.dispatchMs / 1000, options.count * expected)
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
        steps = nextSteps(steps, took, options.dispatchMs);
      }
      if (!settled && tuner.settled) {
        settled = true;
        const batches = tuner.timedBatches;
        if (batches.length > 1) {
          const rates = tuner.timedRates;
          const timed = Array.from(
            batches,
            (b, i) => `${b}: ${t("keysPerSecond", { rate: human(rates[i]) })}`,
          );
          $("adapter").textContent = t("gpuTimed", {
            adapter,
            batch: tuner.batch,
            timed: timed.join(", "),
          });
        }
      }
      progress.show();
    }
    lastRate = progress.rate();
    progress.clear();
    const keys = progress.keys;
    const elapsed = progress.elapsed();
    const rate = lastRate;
    const stopped = running.stop;
    setStatus(() => {
      const summary = t("summary", {
        keys: human(keys),
        time: duration(elapsed),
        rate: human(rate),
      });
      return t(stopped ? "stopped" : "found", { summary, found });
    });
  } catch (error) {
    const message = error?.message ?? error;
    setStatus(() => t("error", { message }), true);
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

/** Scales the keys per lane so the next dispatch takes about `targetMs`, changing it at most
 * twofold at a time so one odd measurement does not throw it off. */
function nextSteps(steps, tookMs, targetMs) {
  const ratio = targetMs / Math.max(tookMs, 0.001);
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

/** Shows `text()` as the status line; `text` is called again when the language changes. */
function setStatus(text, isError = false) {
  status = text;
  $("status").textContent = text();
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
    $("progress").textContent = t("progress", {
      keys: human(this.keys),
      rate: human(rate),
      time: duration(this.elapsed()),
      perMatch: duration(this.expected / rate),
    });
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
          keyRow(i18nText("publicKey"), hex(key.publicKey), false),
          keyRow(i18nText("secretKey"), hex(key.secretKey), true),
        ]
      : [
          keyRow("npub", highlighted(npub, snapshot[key.group]), false, npub),
          keyRow("nsec", key.nsec, true),
        ];
  $("results").append(
    h("li", { class: "key" }, h("div", { class: "pattern" }, key.pattern), ...rows),
  );
}

/** An element whose text follows the language. */
function i18nText(key, tag = "span") {
  return h(tag, { "data-i18n": key }, t(key));
}

/** One labelled value with a copy button; secrets stay hidden until shown. `content` may be a
 * node (the highlighted npub), in which case `text` is what gets copied. */
function keyRow(label, content, secret, text = content) {
  const value = h("code", { class: "value" }, content);
  const buttons = [];
  if (secret) {
    value.classList.add("hidden-secret");
    const toggle = button(t("show"), () => {
      const hidden = value.classList.toggle("hidden-secret");
      setI18n(toggle, hidden ? "show" : "hide");
    });
    toggle.dataset.i18n = "show";
    buttons.push(toggle);
  }
  const copy = button(t("copy"), async () => {
    try {
      await navigator.clipboard.writeText(text);
      setI18n(copy, "copied");
    } catch {
      setI18n(copy, "copyFailed");
    }
    setTimeout(() => setI18n(copy, "copy"), 1500);
  });
  copy.dataset.i18n = "copy";
  buttons.push(copy);
  return h(
    "div",
    { class: "key-row" },
    h("span", { class: "label" }, label),
    value,
    h("span", { class: "key-buttons" }, ...buttons),
  );
}

function setI18n(element, key) {
  element.dataset.i18n = key;
  element.textContent = t(key);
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
    [3600, "hours"],
    [60, "minutes"],
    [1, "seconds"],
  ];
  if (seconds >= 1e3 * units[0][0]) return t("years", { n: human(seconds / units[0][0]) });
  const unit = units.find(([scale]) => seconds >= scale);
  return unit
    ? t(unit[1], { n: (seconds / unit[0]).toFixed(1) })
    : t("milliseconds", { n: (seconds * 1e3).toFixed(0) });
}

function hex(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

// ---------------------------------------------------------------------------------------------
// Start-up

/** Writes the parts of the page that app.js made in the current language. */
function relocalize() {
  applyLanguage();
  $("language").value = currentLanguage();
  renderThreadSuggestions();
  showDetected();
  renderGroups();
  if (status) $("status").textContent = status();
}

function renderThreadSuggestions() {
  $("thread-suggestions").replaceChildren(
    ...THREAD_SUGGESTIONS.map(([threads, kind]) =>
      h("option", { value: String(threads), label: `${threads} (${t(`threadsOption.${kind}`)})` }),
    ),
  );
}

/** Sets the options to the preset `name`. */
function choosePreset(name) {
  const preset = PRESETS[name];
  $("preset").value = name;
  if (!preset) return;
  $("threads").value = String(preset.threads);
  $("batch").value = preset.batch;
}

/** After the threads or the batch are edited: the preset they match, or Custom. */
function matchPreset() {
  const threads = Number($("threads").value);
  const batch = $("batch").value;
  const match = Object.entries(PRESETS).find(
    ([, preset]) => preset.threads === threads && preset.batch === batch,
  );
  $("preset").value = match ? match[0] : "custom";
}

function showDetected() {
  const element = $("preset-detected");
  if (!detected) {
    element.textContent = navigator.gpu ? t("detecting") : "";
    return;
  }
  element.textContent = t("detected", {
    preset: t(`preset.${detected.preset}`),
    reason: t(`reason.${detected.reason}`, detected.params),
  });
}

async function main() {
  $("language").addEventListener("change", () => {
    setLanguage($("language").value);
    relocalize();
  });
  $("preset").addEventListener("change", () => {
    optionsTouched = true;
    choosePreset($("preset").value);
  });
  for (const [id, event] of [
    ["threads", "input"],
    ["batch", "change"],
  ]) {
    $(id).addEventListener(event, () => {
      optionsTouched = true;
      matchPreset();
    });
  }
  relocalize();
  $("add-group").addEventListener("click", () => {
    groups.push([{ kind: "contains", text: "" }]);
    renderGroups();
    focusText(groups.length - 1, 0);
  });
  $("start").addEventListener("click", search);
  $("stop").addEventListener("click", () => {
    if (running) running.stop = true;
    $("stop").disabled = true;
    setStatus(() => t("stopping"));
  });

  if (!navigator.gpu) {
    $("unsupported").hidden = false;
    return;
  }
  // The guess only fills in the options, so it does not hold up the rest of the start-up.
  detectPreset().then((result) => {
    detected = result;
    // Keep what the user chose if they got there first.
    if (!optionsTouched) choosePreset(result.preset);
    showDetected();
  });
  try {
    await init();
  } catch (error) {
    const message = error?.message ?? error;
    setStatus(() => t("loadFailed", { message }), true);
    return;
  }
  ready = true;
  update();
}

main();
