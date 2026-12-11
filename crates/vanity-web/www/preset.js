// Settings for kinds of devices, and a guess at which one the page is open on.
//
// A preset sets the GPU threads, the batch and how long one dispatch should take. The threads
// decide how long one round of the search takes: 65536 threads keep a desktop GPU busy, but on
// a phone one round of them can take longer than a second, which freezes the page and can make
// the system reset the GPU. The batch stays on Auto: vanity-core's tune module times the search
// itself and does not try a batch whose single round takes longer than the dispatch target, so
// it already holds back on a slow GPU.

export const PRESETS = {
  phone: { threads: 4096, batch: "auto", dispatchMs: 100 },
  standard: { threads: 16384, batch: "auto", dispatchMs: 200 },
  high: { threads: 65536, batch: "auto", dispatchMs: 200 },
};

/** Suggestions for the thread count, each with the preset it suits (for its label). */
export const THREAD_SUGGESTIONS = [
  [1024, "phone"],
  [4096, "phone"],
  [8192, "standard"],
  [16384, "standard"],
  [32768, "high"],
  [65536, "high"],
  [131072, "max"],
  [262144, "max"],
];

/** Vendors whose WebGPU adapters are, in practice, desktop or laptop GPUs with their own
 * memory, or large integrated ones. */
const STRONG_VENDORS = ["nvidia", "amd"];

/** Whether the browser says it runs on a phone or tablet. */
function isMobile() {
  if (navigator.userAgentData && typeof navigator.userAgentData.mobile === "boolean") {
    if (navigator.userAgentData.mobile) return true;
  }
  const ua = navigator.userAgent;
  if (/Android|iPhone|iPad|iPod|Mobile/i.test(ua)) return true;
  // iPadOS reports itself as a Mac; a Mac does not have a touch screen.
  return /Macintosh/.test(ua) && navigator.maxTouchPoints > 1;
}

/** The adapter's information, from the current or the older API. */
async function adapterInfo(adapter) {
  if (adapter.info) return adapter.info;
  try {
    return (await adapter.requestAdapterInfo?.()) ?? {};
  } catch {
    return {};
  }
}

/**
 * Guesses the preset for this device from what the browser tells: whether it is a phone, the
 * WebGPU adapter's vendor and limits, and the number of CPU cores.
 *
 * Resolves to { preset, reason, params }, where `reason` and `params` name a message for why
 * (see i18n.js, "reason.*"). Browsers keep much of the adapter information to themselves, so
 * without anything telling, it picks "standard".
 */
export async function detectPreset() {
  if (isMobile()) return { preset: "phone", reason: "mobile" };

  let adapter = null;
  try {
    adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  } catch {
    adapter = null;
  }
  if (!adapter) return { preset: "phone", reason: "noAdapter" };

  const info = await adapterInfo(adapter);
  if (info.isFallbackAdapter || adapter.isFallbackAdapter) {
    return { preset: "phone", reason: "fallback" };
  }
  // A GPU whose compute workgroups are below what WebGPU guarantees to desktop GPUs (256
  // invocations) is a small one.
  if (adapter.limits.maxComputeInvocationsPerWorkgroup < 256) {
    return { preset: "phone", reason: "fewLanes" };
  }

  const vendor = String(info.vendor ?? "").toLowerCase();
  if (STRONG_VENDORS.includes(vendor)) {
    return { preset: "high", reason: "gpu", params: { vendor: info.vendor } };
  }
  const cores = navigator.hardwareConcurrency ?? 0;
  if (cores > 0 && cores <= 2) {
    return { preset: "phone", reason: "fewCores", params: { cores } };
  }
  if (vendor !== "") {
    return { preset: "standard", reason: "gpu", params: { vendor: info.vendor } };
  }
  return { preset: "standard", reason: "unknown" };
}
