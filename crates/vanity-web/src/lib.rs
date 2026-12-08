//! wasm-bindgen bindings so the browser UI (web/) can drive the shared miner.
#![cfg(target_arch = "wasm32")]

use std::cell::RefCell;
use std::rc::Rc;
use vanity_core::{FoundKey, KeyFormat, Miner, MinerConfig, MinerError, Pattern, tune_iterations};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
fn start() {
    console_error_panic_hook::set_once();
}

struct Inner {
    miner: Miner,
    iterations: u32,
}

/// A running search. Create with `WebMiner.create(...)`, then call `step()`
/// in a loop; each call runs one GPU dispatch and resolves with its results.
#[wasm_bindgen]
pub struct WebMiner {
    inner: Rc<RefCell<Inner>>,
    expected: f64,
    adapter: String,
    description: String,
}

fn js_error(e: MinerError) -> JsError {
    let hint = match e {
        MinerError::GpuLost(_) => {
            "GPUが応答しなくなりました。詳細設定の「GPUスレッド数」や「1回のGPU実行時間」を減らして、もう一度お試しください。\n"
        }
        MinerError::NoAdapter(_) => {
            "このブラウザではWebGPUのアダプタを取得できませんでした。ブラウザやOSが最新か、WebGPUが有効かを確認してください。\n"
        }
        _ => "",
    };
    JsError::new(&format!("{hint}{e}"))
}

fn non_empty(s: Option<String>) -> Option<String> {
    s.filter(|s| !s.trim().is_empty())
}

/// Validate a pattern without touching the GPU. Returns an error message or
/// `undefined` when the pattern is fine.
#[wasm_bindgen(js_name = validatePattern)]
pub fn validate_pattern(
    format: &str,
    prefix: Option<String>,
    suffix: Option<String>,
    contains: Option<String>,
) -> Option<String> {
    build_pattern(format, prefix, suffix, contains).err()
}

/// Expected number of keys to try for one hit, or NaN for an invalid pattern.
#[wasm_bindgen(js_name = expectedAttempts)]
pub fn expected_attempts(
    format: &str,
    prefix: Option<String>,
    suffix: Option<String>,
    contains: Option<String>,
) -> f64 {
    build_pattern(format, prefix, suffix, contains)
        .map(|p| p.expected_attempts())
        .unwrap_or(f64::NAN)
}

fn build_pattern(
    format: &str,
    prefix: Option<String>,
    suffix: Option<String>,
    contains: Option<String>,
) -> Result<Pattern, String> {
    let format = match format {
        "hex" => KeyFormat::Hex,
        _ => KeyFormat::Npub,
    };
    let (prefix, suffix, contains) = (non_empty(prefix), non_empty(suffix), non_empty(contains));
    Pattern::new(
        format,
        prefix.as_deref(),
        suffix.as_deref(),
        contains.as_deref(),
    )
    .map_err(|e| e.to_string())
}

#[wasm_bindgen]
impl WebMiner {
    /// `format` is "npub" or "hex". Empty strings mean "not used".
    pub async fn create(
        format: String,
        prefix: Option<String>,
        suffix: Option<String>,
        contains: Option<String>,
        threads: u32,
        batch: u32,
        low_memory: bool,
    ) -> Result<WebMiner, JsError> {
        let pattern =
            build_pattern(&format, prefix, suffix, contains).map_err(|e| JsError::new(&e))?;
        let expected = pattern.expected_attempts();
        let description = pattern.describe();
        let miner = Miner::new(
            pattern,
            MinerConfig {
                threads,
                batch,
                low_memory,
            },
        )
        .await
        .map_err(js_error)?;
        let adapter = miner.adapter_info().to_string();
        Ok(WebMiner {
            inner: Rc::new(RefCell::new(Inner {
                miner,
                iterations: 1,
            })),
            expected,
            adapter,
            description,
        })
    }

    #[wasm_bindgen(getter)]
    pub fn adapter(&self) -> String {
        self.adapter.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn expected(&self) -> f64 {
        self.expected
    }

    #[wasm_bindgen(getter)]
    pub fn description(&self) -> String {
        self.description.clone()
    }

    /// Run one GPU dispatch sized to take about `target_ms`.
    /// Resolves to `{ found: [{npub, nsec, pubkey, seckey}], checked, rejected }`.
    // The borrow is held across the GPU await on purpose: it makes a second,
    // overlapping step() fail fast instead of racing on the same buffers.
    #[allow(clippy::await_holding_refcell_ref)]
    pub fn step(&self, target_ms: f64) -> js_sys::Promise {
        let inner = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let mut guard = inner
                .try_borrow_mut()
                .map_err(|_| JsError::new("step() is already running"))?;
            let t0 = js_sys::Date::now();
            let iterations = guard.iterations;
            let out = guard.miner.step(iterations).await.map_err(js_error)?;
            let elapsed = (js_sys::Date::now() - t0) / 1000.0;
            guard.iterations = tune_iterations(iterations, elapsed, target_ms / 1000.0);

            let found = js_sys::Array::new();
            for key in &out.found {
                found.push(&key_to_js(key)?);
            }
            let obj = js_sys::Object::new();
            set(&obj, "found", &found)?;
            set(&obj, "checked", &JsValue::from_f64(out.checked as f64))?;
            set(&obj, "rejected", &JsValue::from(out.rejected))?;
            Ok(obj.into())
        })
    }
}

/// Run the GPU self test step by step. `on_step(name)` is called before each
/// step. Resolves to `[{ name, ok, error }]`, stopping after the first failure.
#[wasm_bindgen(js_name = runDiagnostics)]
pub async fn run_diagnostics(
    low_memory: bool,
    on_step: js_sys::Function,
) -> Result<JsValue, JsValue> {
    let steps = vanity_core::run_diagnostics(low_memory, |name| {
        let _ = on_step.call1(&JsValue::NULL, &JsValue::from_str(name));
    })
    .await;
    let arr = js_sys::Array::new();
    for s in steps {
        let obj = js_sys::Object::new();
        set(&obj, "name", &s.name.into())?;
        set(&obj, "ok", &JsValue::from_bool(s.result.is_ok()))?;
        if let Err(e) = &s.result {
            set(&obj, "error", &e.as_str().into())?;
        }
        arr.push(&obj);
    }
    Ok(arr.into())
}

fn set(obj: &js_sys::Object, key: &str, value: &JsValue) -> Result<(), JsValue> {
    js_sys::Reflect::set(obj, &JsValue::from_str(key), value).map(|_| ())
}

fn key_to_js(key: &FoundKey) -> Result<JsValue, JsValue> {
    let obj = js_sys::Object::new();
    set(&obj, "npub", &key.npub().into())?;
    set(&obj, "nsec", &key.nsec().into())?;
    set(&obj, "pubkey", &key.public_hex().into())?;
    set(&obj, "seckey", &key.secret_hex().into())?;
    Ok(obj.into())
}
