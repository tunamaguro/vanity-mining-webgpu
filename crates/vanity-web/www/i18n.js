// The page's text in English and Japanese.
//
// Static text in index.html carries data-i18n (text) or data-i18n-html (text with markup)
// with a key below; applyLanguage() fills it in. Text made by app.js comes from t().

const LANGUAGES = ["en", "ja"];
const STORAGE_KEY = "language";

const MESSAGES = {
  en: {
    title: "Nostr vanity keys",
    description:
      "Find a Nostr key whose npub contains the text you choose, on your own GPU with WebGPU.",
    language: "Language",
    intro:
      "Finds a Nostr key whose npub contains the text you choose, using your GPU through WebGPU. Keys are made in this browser and never leave it.",
    unsupported:
      "This browser does not support WebGPU, which the search needs. Recent versions of Chrome, Edge and Safari have it; in other browsers it may have to be turned on first.",
    patternsHeading: "Patterns",
    patternsHint:
      "Patterns look at the 58 characters after <code>npub1</code>, which only ever uses <code>qpzry9x8gf2tvdw0s3jn54khce6mua7l</code> (no 1, b, i or o). A key matches when every condition of a group holds; any one group is enough.",
    addGroup: "+ Add group (or)",
    addCondition: "+ Add condition (and)",
    group: "Group {n}",
    and: "and",
    or: "or",
    conditionWhere: "Group {g}, condition {c}: where",
    conditionText: "Group {g}, condition {c}: text",
    conditionRemove: "Remove group {g}, condition {c}",
    remove: "Remove",
    "kind.prefix": "prefix",
    "kind.suffix": "suffix",
    "kind.contains": "contains",
    "placeholder.prefix": "e.g. zap",
    "placeholder.suffix": "e.g. 7",
    "placeholder.contains": "e.g. sats",
    optionsHeading: "Options",
    output: "Output",
    "format.npub": "npub and nsec",
    "format.hex": "hex public and secret key",
    count: "Keys to find",
    preset: "Device",
    "preset.phone": "Phone",
    "preset.standard": "Standard",
    "preset.high": "Powerful",
    "preset.custom": "Custom",
    presetHint:
      "Sets the GPU threads and the batch below. Phone keeps each GPU dispatch short, so a small or mobile GPU stays responsive; Powerful keeps a large desktop GPU busy.",
    detecting: "Checking this device…",
    detected: "Picked {preset} for this device ({reason}).",
    "reason.mobile": "a phone or tablet",
    "reason.fallback": "a software GPU",
    "reason.noAdapter": "no GPU found",
    "reason.gpu": "GPU from {vendor}",
    "reason.fewLanes": "a GPU with small workgroups",
    "reason.fewCores": "{cores} CPU cores",
    "reason.unknown": "no details from the browser",
    advanced: "Advanced",
    threads: "GPU threads",
    threadsHint:
      "Each thread walks its own run of keys. A large GPU needs many to stay busy (an RTX 4080 levels off around 65536); a small one is fine with fewer. Pick a suggestion or type a number.",
    "threadsOption.phone": "phone",
    "threadsOption.standard": "laptop, integrated GPU",
    "threadsOption.high": "desktop GPU",
    "threadsOption.max": "very large GPU",
    batch: "Batch size",
    auto: "Auto",
    batchHint:
      "A larger batch takes fewer operations per key but more GPU memory per thread. Auto uses 32, and if the search is expected to take more than five minutes, it tries larger batches and keeps the fastest.",
    start: "Start",
    stop: "Stop",
    resultsHeading: "Keys",
    resultsHint:
      "Copy the secret key somewhere safe before leaving the page; it is not stored anywhere. Anyone who has it controls the account.",
    footer:
      'Every key comes from its own fresh random starting point, drawn with <code>crypto.getRandomValues</code>, and is checked again on the CPU before it is shown. <a href="https://github.com/tunamaguro/vanity-mining-webgpu">Source code</a>',
    estimate: "About 1 in {expected} keys matches.",
    estimateTime: " At {rate} keys/s, that is about {time} per key.",
    fillIn: "Fill in every condition to start.",
    errorCount: "Keys to find must be at least 1.",
    errorThreads: "GPU threads must be between 1 and {max}.",
    errorBatch: "The batch size must be between 1 and {max}.",
    opening: "Opening the GPU…",
    gpu: "GPU: {adapter}",
    gpuTimed: "GPU: {adapter} · batch {batch} (timed {timed})",
    looking: "Looking for {patterns} (about 1 in {expected} keys)…",
    summary: "{keys} keys in {time} ({rate} keys/s)",
    stopped: "Stopped after {summary}, with {found} found.",
    found: "Found {found} after {summary}.",
    error: "Error: {message}",
    stopping: "Stopping after this round…",
    loadFailed: "Could not load the search module: {message}",
    progress: "{keys} keys · {rate} keys/s · {time} elapsed · about {perMatch} per match",
    keysPerSecond: "{rate} keys/s",
    publicKey: "public key",
    secretKey: "secret key",
    show: "Show",
    hide: "Hide",
    copy: "Copy",
    copied: "Copied",
    copyFailed: "Copy failed",
    years: "{n} years",
    days: "{n} days",
    hours: "{n} h",
    minutes: "{n} min",
    seconds: "{n} s",
    milliseconds: "{n} ms",
  },
  ja: {
    title: "Nostr vanity keys",
    description: "npub に好きな文字列を含む Nostr の鍵を、WebGPU を使って手元の GPU で探します。",
    language: "言語",
    intro:
      "npub に好きな文字列を含む Nostr の鍵を、WebGPU を使って手元の GPU で探します。鍵はこのブラウザの中で作られ、外には送られません。",
    unsupported:
      "このブラウザは探索に必要な WebGPU に対応していません。最近の Chrome、Edge、Safari は対応しています。ほかのブラウザでは設定で有効にする必要があるかもしれません。",
    patternsHeading: "パターン",
    patternsHint:
      "パターンは <code>npub1</code> に続く 58 文字に対して判定します。この部分に使われる文字は <code>qpzry9x8gf2tvdw0s3jn54khce6mua7l</code> だけです (1、b、i、o は使われません)。グループ内のすべての条件を満たすと一致し、どれか一つのグループに一致すれば十分です。",
    addGroup: "+ グループを追加 (または)",
    addCondition: "+ 条件を追加 (かつ)",
    group: "グループ {n}",
    and: "かつ",
    or: "または",
    conditionWhere: "グループ {g} の条件 {c}: 位置",
    conditionText: "グループ {g} の条件 {c}: 文字列",
    conditionRemove: "グループ {g} の条件 {c} を削除",
    remove: "削除",
    "kind.prefix": "先頭",
    "kind.suffix": "末尾",
    "kind.contains": "含む",
    "placeholder.prefix": "例: zap",
    "placeholder.suffix": "例: 7",
    "placeholder.contains": "例: sats",
    optionsHeading: "オプション",
    output: "出力形式",
    "format.npub": "npub と nsec",
    "format.hex": "16 進数の公開鍵と秘密鍵",
    count: "探す鍵の数",
    preset: "端末",
    "preset.phone": "スマホ",
    "preset.standard": "普通",
    "preset.high": "強力",
    "preset.custom": "カスタム",
    presetHint:
      "下の GPU スレッド数とバッチサイズをまとめて設定します。スマホは GPU への 1 回の処理を短くし、小さい GPU やモバイル端末でも画面が固まりにくくします。強力はデスクトップの大きな GPU を使い切る設定です。",
    detecting: "端末を確認しています…",
    detected: "この端末には「{preset}」を選びました ({reason})。",
    "reason.mobile": "スマホまたはタブレット",
    "reason.fallback": "ソフトウェア GPU",
    "reason.noAdapter": "GPU が見つからない",
    "reason.gpu": "{vendor} の GPU",
    "reason.fewLanes": "ワークグループの小さい GPU",
    "reason.fewCores": "CPU {cores} コア",
    "reason.unknown": "ブラウザから詳細が得られない",
    advanced: "詳細設定",
    threads: "GPU スレッド数",
    threadsHint:
      "各スレッドがそれぞれ別の範囲の鍵を順に調べます。大きな GPU を使い切るには多くのスレッドが必要で (RTX 4080 では 65536 前後で頭打ち)、小さな GPU なら少なくて足ります。候補から選ぶか、数値を入力してください。",
    "threadsOption.phone": "スマホ",
    "threadsOption.standard": "ノート PC の内蔵 GPU",
    "threadsOption.high": "デスクトップの GPU",
    "threadsOption.max": "非常に大きな GPU",
    batch: "バッチサイズ",
    auto: "自動",
    batchHint:
      "バッチを大きくすると鍵 1 つあたりの演算は減りますが、スレッドごとに使う GPU メモリが増えます。自動では 32 を使い、探索に 5 分以上かかる見込みのときは、より大きなバッチを試して最も速いものを使います。",
    start: "開始",
    stop: "停止",
    resultsHeading: "見つかった鍵",
    resultsHint:
      "ページを離れる前に秘密鍵を安全な場所に控えてください。秘密鍵はどこにも保存されません。秘密鍵を知っている人は誰でもそのアカウントを操作できます。",
    footer:
      'どの鍵も <code>crypto.getRandomValues</code> で引いた新しいランダムな起点から探し、表示する前に CPU でもう一度確認しています。<a href="https://github.com/tunamaguro/vanity-mining-webgpu">ソースコード</a>',
    estimate: "約 {expected} 個に 1 個の鍵が一致します。",
    estimateTime: "毎秒 {rate} 個の速さなら、1 個あたり約 {time}かかります。",
    fillIn: "すべての条件を入力すると開始できます。",
    errorCount: "探す鍵の数は 1 以上にしてください。",
    errorThreads: "GPU スレッド数は 1 から {max} の間にしてください。",
    errorBatch: "バッチサイズは 1 から {max} の間にしてください。",
    opening: "GPU を準備しています…",
    gpu: "GPU: {adapter}",
    gpuTimed: "GPU: {adapter} · バッチ {batch} (計測: {timed})",
    looking: "{patterns} を探しています (約 {expected} 個に 1 個)…",
    summary: "{time}で {keys} 個 (毎秒 {rate} 個)",
    stopped: "停止しました。{summary} を調べ、{found} 個見つかりました。",
    found: "{found} 個見つかりました。{summary} を調べました。",
    error: "エラー: {message}",
    stopping: "この回の処理が終わったら停止します…",
    loadFailed: "探索モジュールを読み込めませんでした: {message}",
    progress: "{keys} 個 · 毎秒 {rate} 個 · 経過 {time} · 1 個あたり約 {perMatch}",
    keysPerSecond: "毎秒 {rate} 個",
    publicKey: "公開鍵",
    secretKey: "秘密鍵",
    show: "表示",
    hide: "隠す",
    copy: "コピー",
    copied: "コピーしました",
    copyFailed: "コピーできませんでした",
    years: "{n} 年",
    days: "{n} 日",
    hours: "{n} 時間",
    minutes: "{n} 分",
    seconds: "{n} 秒",
    milliseconds: "{n} ミリ秒",
  },
};

/** The checks of a condition come from vanity-core in English. These turn the ones the page
 * can show into Japanese; anything else stays in English. */
const CONDITION_ERRORS_JA = [
  [
    /^invalid pattern: '(.+)' in (\w+):(.*) never appears in an npub, which only uses (\w+)$/,
    (c, kind, text, alphabet) =>
      `「${c}」は npub に現れない文字です (${kindName(kind)}: ${text})。使える文字は ${alphabet} だけです。`,
  ],
  [
    /^invalid pattern: (\w+):(.*) is (\d+) characters long, but an npub has only (\d+) after npub1$/,
    (kind, text, length, max) =>
      `${kindName(kind)}: ${text} は ${length} 文字ですが、npub1 に続く部分は ${max} 文字しかありません。`,
  ],
  [
    /^invalid pattern: (\w+):(.*) can never match: it puts '(.+)' at the 52nd character after npub1, which is always q or s$/,
    (kind, text, c) =>
      `${kindName(kind)}: ${text} は一致しません。npub1 から 52 文字目に「${c}」が来ますが、この位置は必ず q か s です。`,
  ],
];

let language = initialLanguage();

function initialLanguage() {
  let saved = null;
  try {
    saved = localStorage.getItem(STORAGE_KEY);
  } catch {
    // Storage may be blocked; fall back to the browser's language.
  }
  if (LANGUAGES.includes(saved)) return saved;
  for (const tag of navigator.languages ?? [navigator.language]) {
    const base = String(tag).toLowerCase().split("-")[0];
    if (LANGUAGES.includes(base)) return base;
  }
  return "en";
}

export function currentLanguage() {
  return language;
}

export function setLanguage(next) {
  if (!LANGUAGES.includes(next)) return;
  language = next;
  try {
    localStorage.setItem(STORAGE_KEY, next);
  } catch {
    // Not remembered, but the page still switches.
  }
  applyLanguage();
}

/** The message `key` in the current language, with `{name}` replaced by `params.name`. */
export function t(key, params = {}) {
  const template = MESSAGES[language][key] ?? MESSAGES.en[key] ?? key;
  return template.replace(/\{(\w+)\}/g, (match, name) =>
    name in params ? String(params[name]) : match,
  );
}

function kindName(kind) {
  return MESSAGES[language][`kind.${kind}`] ?? kind;
}

/** A condition's problem as vanity-core words it, in the current language where known. */
export function conditionMessage(message) {
  if (language !== "ja" || message === "") return message;
  for (const [pattern, translate] of CONDITION_ERRORS_JA) {
    const match = message.match(pattern);
    if (match) return translate(...match.slice(1));
  }
  return message;
}

/** Fills in the static text of the page. */
export function applyLanguage() {
  document.documentElement.lang = language;
  document.title = t("title");
  document.querySelector('meta[name="description"]')?.setAttribute("content", t("description"));
  for (const element of document.querySelectorAll("[data-i18n]")) {
    element.textContent = t(element.dataset.i18n);
  }
  for (const element of document.querySelectorAll("[data-i18n-html]")) {
    element.innerHTML = t(element.dataset.i18nHtml);
  }
  for (const element of document.querySelectorAll("[data-i18n-label]")) {
    element.label = t(element.dataset.i18nLabel);
  }
}
