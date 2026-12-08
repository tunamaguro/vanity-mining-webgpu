import init, { WebMiner, validatePattern, expectedAttempts, runDiagnostics } from "./pkg/vanity_web.js";

const $ = (id) => document.getElementById(id);
const form = $("form");
const startBtn = $("start");
const stopBtn = $("stop");
const statusEl = $("status");
const resultsEl = $("results");
const errorEl = $("error");

let running = false;

// Phones and tablets have much slower GPUs, and their drivers reset the GPU
// sooner when one dispatch runs long, so start with lighter settings there.
const isMobile = navigator.userAgentData?.mobile ?? /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);
const DEFAULTS = isMobile
  ? { threads: 4096, batch: 16, target: 100, lowMemory: true }
  : { threads: 65536, batch: 32, target: 200, lowMemory: false };

function readForm() {
  return {
    format: form.elements.format.value,
    prefix: $("prefix").value.trim(),
    suffix: $("suffix").value.trim(),
    contains: $("contains").value.trim(),
    count: Math.max(1, parseInt($("count").value, 10) || 1),
    // Empty or invalid fields fall back to the defaults for this device.
    threads: Math.max(64, parseInt($("threads").value, 10) || DEFAULTS.threads),
    batch: Math.min(512, Math.max(1, parseInt($("batch").value, 10) || DEFAULTS.batch)),
    target: Math.max(16, parseInt($("target").value, 10) || DEFAULTS.target),
    lowMemory: $("low-memory").checked,
  };
}

function human(v) {
  const units = ["", "K", "M", "G", "T", "P"];
  let i = 0;
  while (v >= 1000 && i < units.length - 1) { v /= 1000; i++; }
  return v >= 1000 ? v.toExponential(2) + units[i] : v.toFixed(2) + units[i];
}

function duration(secs) {
  if (!isFinite(secs)) return "?";
  const s = Math.round(secs);
  if (s < 60) return `${s}秒`;
  if (s < 3600) return `${Math.floor(s / 60)}分${s % 60}秒`;
  if (s < 86400) return `${Math.floor(s / 3600)}時間${Math.floor((s % 3600) / 60)}分`;
  return `${(secs / 86400).toFixed(1)}日`;
}

function updateEstimate() {
  const f = readForm();
  $("prefix-hint").textContent = f.format === "npub" ? "npub1 の後" : "先頭から";
  const any = f.prefix || f.suffix || f.contains;
  if (!any) { $("estimate").textContent = ""; errorEl.textContent = ""; return; }
  const err = validatePattern(f.format, f.prefix, f.suffix, f.contains);
  errorEl.textContent = err ?? "";
  if (!err) {
    const n = expectedAttempts(f.format, f.prefix, f.suffix, f.contains);
    $("estimate").textContent = `1件あたり平均 約${human(n)} 個の鍵を試行します。`;
  }
}

function highlight(npubBody, f) {
  // Mark the matched parts of the displayed string.
  const s = npubBody;
  const marks = new Array(s.length).fill(false);
  const pre = f.format === "npub" ? f.prefix.toLowerCase().replace(/^npub1/, "") : f.prefix.toLowerCase().replace(/^0x/, "");
  for (let i = 0; i < pre.length; i++) marks[i] = true;
  const suf = f.suffix.toLowerCase();
  for (let i = 0; i < suf.length; i++) marks[s.length - suf.length + i] = true;
  const c = f.contains.toLowerCase();
  if (c) { const at = s.indexOf(c); if (at >= 0) for (let i = 0; i < c.length; i++) marks[at + i] = true; }
  let html = "";
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    const open = marks[i] && (i === 0 || !marks[i - 1]);
    const close = marks[i] && (i === s.length - 1 || !marks[i + 1]);
    html += (open ? "<mark>" : "") + ch + (close ? "</mark>" : "");
  }
  return html;
}

function row(label, value, html) {
  const div = document.createElement("div");
  const l = document.createElement("span");
  l.className = "label";
  l.textContent = label;
  const code = document.createElement("code");
  if (html) code.innerHTML = html; else code.textContent = value;
  const btn = document.createElement("button");
  btn.type = "button";
  btn.textContent = "コピー";
  btn.onclick = async () => {
    await navigator.clipboard.writeText(value);
    btn.textContent = "コピーしました";
    setTimeout(() => (btn.textContent = "コピー"), 1500);
  };
  div.append(l, code, btn);
  return div;
}

function showKey(key, f) {
  const box = document.createElement("div");
  box.className = "key";
  const npubHtml = f.format === "npub" ? "npub1" + highlight(key.npub.slice(5), f) : null;
  const hexHtml = f.format === "hex" ? highlight(key.pubkey, f) : null;
  box.append(
    row("npub", key.npub, npubHtml),
    row("nsec", key.nsec),
    row("pubkey", key.pubkey, hexHtml),
    row("seckey", key.seckey),
  );
  resultsEl.prepend(box);
}

const GPU_LOST = "the GPU stopped responding";
const MIN_THREADS = 256;

async function run() {
  const f = readForm();
  const err = validatePattern(f.format, f.prefix, f.suffix, f.contains);
  if (err) { errorEl.textContent = err; return; }
  errorEl.textContent = "";
  running = true;
  startBtn.disabled = true;
  stopBtn.disabled = false;
  const t0 = performance.now();
  let checked = 0;
  let found = 0;
  let threads = f.threads;
  let note = "";

  // When the GPU resets (typically a dispatch that ran too long on a slow
  // GPU), retry automatically with a quarter of the threads.
  while (running && found < f.count) {
    let miner;
    try {
      statusEl.textContent = `${note}GPUを準備しています… (スレッド数 ${threads})`;
      miner = await WebMiner.create(f.format, f.prefix, f.suffix, f.contains, threads, f.batch, f.lowMemory);
      statusEl.textContent = `${note}探索中… (スレッド数 ${threads})`;
      while (running && found < f.count) {
        const out = await miner.step(f.target);
        checked += out.checked;
        if (out.rejected > 0) console.warn(`${out.rejected} GPU hits failed CPU verification`);
        for (const key of out.found) {
          if (found >= f.count) break;
          found++;
          showKey(key, f);
        }
        const secs = (performance.now() - t0) / 1000;
        const rate = checked / secs;
        statusEl.textContent =
          `${note}${miner.adapter} | ${human(rate)} keys/s | 試行 ${human(checked)} | ` +
          `見つかった数 ${found}/${f.count} | 1件あたり約${duration(miner.expected / rate)} | 経過 ${duration(secs)}`;
      }
    } catch (e) {
      const msg = String(e.message ?? e);
      console.error(e);
      if (msg.includes(GPU_LOST) && threads > MIN_THREADS && running) {
        threads = Math.max(MIN_THREADS, Math.floor(threads / 4 / 64) * 64);
        $("threads").value = threads;
        note = `GPUが応答しなくなったため、スレッド数を${threads}に下げて再試行しました。\n`;
        continue;
      }
      errorEl.textContent = msg;
      break;
    } finally {
      miner?.free();
    }
  }
  running = false;
  startBtn.disabled = false;
  stopBtn.disabled = true;
}

async function showAdapter() {
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      $("unsupported").hidden = false;
      $("unsupported").textContent = "WebGPUは存在しますが、GPUアダプタを取得できませんでした。この端末やブラウザではWebGPUが無効になっている可能性があります (Chromeなら chrome://gpu で確認できます)。";
      return;
    }
    const i = adapter.info ?? {};
    const name = [i.vendor, i.architecture, i.device, i.description].filter(Boolean).join(" ");
    statusEl.textContent = `使用するGPU: ${name || "不明"}`;
  } catch (e) {
    statusEl.textContent = `GPUの確認に失敗しました: ${e.message ?? e}`;
  }
}

async function diagnose() {
  const btn = $("diag");
  const out = $("diag-out");
  btn.disabled = true;
  startBtn.disabled = true;
  const lowMemory = $("low-memory").checked;
  const lines = [`省メモリモード: ${lowMemory ? "オン" : "オフ"}`, navigator.userAgent];
  out.textContent = lines.join("\n");
  try {
    const steps = await runDiagnostics(lowMemory, (name) => {
      out.textContent = [...lines, `実行中: ${name}`].join("\n");
    });
    for (const s of steps) lines.push(s.ok ? `OK    ${s.name}` : `NG    ${s.name}: ${s.error}`);
    if (steps.every((s) => s.ok)) lines.push("すべて成功しました。");
  } catch (e) {
    lines.push(`診断を実行できませんでした: ${e.message ?? e}`);
  }
  out.textContent = lines.join("\n");
  btn.disabled = false;
  startBtn.disabled = !navigator.gpu;
}

async function main() {
  if (!navigator.gpu) {
    $("unsupported").hidden = false;
    startBtn.disabled = true;
  } else {
    showAdapter();
  }
  $("threads").value = DEFAULTS.threads;
  $("batch").value = DEFAULTS.batch;
  $("target").value = DEFAULTS.target;
  $("low-memory").checked = DEFAULTS.lowMemory;
  await init();
  for (const id of ["prefix", "suffix", "contains"]) $(id).addEventListener("input", updateEstimate);
  form.elements.format.forEach((r) => r.addEventListener("change", updateEstimate));
  form.addEventListener("submit", (e) => { e.preventDefault(); if (!running) run(); });
  stopBtn.addEventListener("click", () => { running = false; });
  $("diag").addEventListener("click", () => { if (!running) diagnose(); });
  updateEstimate();
}

main();
