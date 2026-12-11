//! The web page's bridge to vanity-core, built with wasm-bindgen.
//!
//! Only what the page cannot do as easily in JavaScript lives here: the search on the GPU, the
//! pattern checks and the npub/nsec encoding, all shared with the command line. The page itself,
//! the search loop with its timing, the random numbers and the hex output are JavaScript
//! (`www/app.js`). Base keys come in as 32 bytes from `crypto.getRandomValues`.
//!
//! JavaScript sees:
//!
//! ```js
//! const gpu = await Gpu.open();
//! const patterns = new Patterns(["prefix:zap,suffix:xyz", "contains:sats"]);
//! const searcher = await Searcher.create(gpu, patterns, randomBytes(32), 65536, 32);
//! const key = await searcher.advance(100); // a Key, or undefined
//! searcher.restart(randomBytes(32));       // before looking for the next key
//!
//! // Picking the batch during a long search (see vanity-core's `tune` module):
//! const tuner = new BatchTuner(65536, 0.2, 1 / patterns.probability());
//! const batch = tuner.record(rounds, seconds); // after each advance: a new batch, or undefined
//! ```

use k256::Scalar;
use k256::elliptic_curve::PrimeField;
use vanity_core::pattern::{self, Condition, Kind};
use vanity_core::search::{self, MAX_BATCH, MAX_THREADS};
use vanity_core::tune;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console)]
    fn error(message: &str);
}

/// Runs when the module is loaded: panics go to the console instead of an opaque
/// "unreachable" trap.
#[wasm_bindgen(start)]
fn start() {
    std::panic::set_hook(Box::new(|info| error(&info.to_string())));
}

/// The one-line form of a core error, notes included, as a JavaScript `Error`.
fn js_error(error: vanity_core::Error) -> JsError {
    JsError::new(&format!("{error:#}"))
}

/// The browser's WebGPU adapter with a device opened on it.
#[wasm_bindgen]
pub struct Gpu(vanity_core::gpu::Gpu);

#[wasm_bindgen]
impl Gpu {
    /// Asks the browser for a (high-performance) WebGPU adapter and opens a device on it.
    pub async fn open() -> Result<Gpu, JsError> {
        let gpu = vanity_core::gpu::Gpu::new().await.map_err(js_error)?;
        Ok(Gpu(gpu))
    }

    /// What the browser tells about the adapter; browsers often keep the details to themselves.
    #[wasm_bindgen(getter)]
    pub fn adapter(&self) -> String {
        let info = self.0.adapter.get_info();
        let name = if info.name.is_empty() {
            "unnamed adapter"
        } else {
            &info.name
        };
        format!("{name} ({:?})", info.device_type)
    }
}

/// Why `kind:text` is not a valid condition, or `undefined` if it is.
#[wasm_bindgen(js_name = conditionError)]
pub fn condition_error(kind: &str, text: &str) -> Option<String> {
    let result = kind
        .parse::<Kind>()
        .and_then(|kind| Condition::new(kind, text));
    result.err().map(|e| format!("{e:#}"))
}

/// The most threads (lanes) a search can have.
#[wasm_bindgen(js_name = maxThreads)]
pub fn max_threads() -> u32 {
    MAX_THREADS
}

/// The largest batch a search can have.
#[wasm_bindgen(js_name = maxBatch)]
pub fn max_batch() -> u32 {
    MAX_BATCH
}

/// Groups of conditions, as on the command line: a key matches when every condition of one
/// group holds.
#[wasm_bindgen]
pub struct Patterns(pattern::Patterns);

#[wasm_bindgen]
impl Patterns {
    /// Groups in the command line's syntax, e.g. `["prefix:zap,suffix:xyz", "contains:sats"]`.
    #[wasm_bindgen(constructor)]
    pub fn new(groups: Vec<String>) -> Result<Patterns, JsError> {
        let groups = groups
            .iter()
            .map(|group| group.parse())
            .collect::<vanity_core::Result<_>>()
            .map_err(js_error)?;
        let patterns = pattern::Patterns::new(groups).map_err(js_error)?;
        Ok(Patterns(patterns))
    }

    /// The chance that a random key matches.
    pub fn probability(&self) -> f64 {
        self.0.probability()
    }

    /// All groups, joined by " | ".
    #[wasm_bindgen(js_name = toString)]
    pub fn text(&self) -> String {
        self.0.to_string()
    }
}

/// A search on the GPU. See vanity-core's `search` module.
#[wasm_bindgen]
pub struct Searcher(search::Search);

#[wasm_bindgen]
impl Searcher {
    /// A search for `patterns` over `threads` lanes from the base key `base` (32 random bytes),
    /// sharing each field inversion between `batch` keys per lane.
    pub async fn create(
        gpu: &Gpu,
        patterns: &Patterns,
        base: &[u8],
        threads: u32,
        batch: u32,
    ) -> Result<Searcher, JsError> {
        if !(1..=MAX_THREADS).contains(&threads) {
            return Err(JsError::new(&format!(
                "the number of threads must be between 1 and {MAX_THREADS}"
            )));
        }
        if !(1..=MAX_BATCH).contains(&batch) {
            return Err(JsError::new(&format!(
                "the batch must be between 1 and {MAX_BATCH}"
            )));
        }
        let base = scalar(base)?;
        let search = search::Search::with_batch(&gpu.0, patterns.0.clone(), base, threads, batch)
            .await
            .map_err(js_error)?;
        Ok(Searcher(search))
    }

    /// How many keys one `advance(rounds)` checks.
    #[wasm_bindgen(js_name = keysPerAdvance)]
    pub fn keys_per_advance(&self, rounds: u32) -> f64 {
        self.0.keys_per_advance(rounds) as f64
    }

    /// Moves every lane on by `rounds` rounds of keys. Resolves to the first key found on the way, or to
    /// `undefined`. Keys from one base are related, so take at most one and then
    /// [`restart`](Self::restart) with a new base.
    pub async fn advance(&mut self, rounds: u32) -> Result<Option<Key>, JsError> {
        let batch = self.0.advance(rounds).await.map_err(js_error)?;
        Ok(batch.found.into_iter().next().map(|found| {
            let pattern = self.0.patterns().groups()[found.group].to_string();
            Key { found, pattern }
        }))
    }

    /// Starts over from the base key `base` (32 random bytes).
    pub fn restart(&mut self, base: &[u8]) -> Result<(), JsError> {
        self.0.restart(scalar(base)?);
        Ok(())
    }

    #[wasm_bindgen(getter)]
    pub fn threads(&self) -> u32 {
        self.0.threads()
    }

    #[wasm_bindgen(getter)]
    pub fn batch(&self) -> u32 {
        self.0.batch()
    }

    /// How far a lane moves on per round.
    #[wasm_bindgen(getter, js_name = pointsPerRound)]
    pub fn points_per_round(&self) -> u32 {
        self.0.points_per_round()
    }
}

/// Picks the batch from timings of the search's own dispatches. See vanity-core's `tune`
/// module.
#[wasm_bindgen]
pub struct BatchTuner(tune::BatchTuner);

#[wasm_bindgen]
impl BatchTuner {
    /// A tuner for a search over `threads` lanes that is expected to check `expected_keys` keys
    /// in all, with dispatches of about `target_seconds`.
    #[wasm_bindgen(constructor)]
    pub fn new(threads: u32, target_seconds: f64, expected_keys: f64) -> BatchTuner {
        BatchTuner(tune::BatchTuner::new(
            threads,
            target_seconds,
            expected_keys,
        ))
    }

    /// A tuner that keeps `batch`.
    pub fn fixed(threads: u32, batch: u32) -> BatchTuner {
        BatchTuner(tune::BatchTuner::fixed(threads, batch))
    }

    /// The batch to search with.
    #[wasm_bindgen(getter)]
    pub fn batch(&self) -> u32 {
        self.0.batch()
    }

    /// Whether the batch is settled.
    #[wasm_bindgen(getter)]
    pub fn settled(&self) -> bool {
        self.0.is_settled()
    }

    /// The batches timed so far, in order.
    #[wasm_bindgen(getter, js_name = timedBatches)]
    pub fn timed_batches(&self) -> Vec<u32> {
        self.0
            .timed()
            .iter()
            .map(|&(setup, _)| setup.batch)
            .collect()
    }

    /// Their keys per second.
    #[wasm_bindgen(getter, js_name = timedRates)]
    pub fn timed_rates(&self) -> Vec<f64> {
        self.0.timed().iter().map(|&(_, rate)| rate).collect()
    }

    /// Says that a searcher could not be created with the batch `record` asked for. Returns the
    /// batch to create it with instead, the fastest one timed before.
    pub fn failed(&mut self) -> u32 {
        self.0.failed().batch
    }

    /// Records a dispatch of `rounds` rounds that took `seconds`. Returns the batch to create the
    /// next searcher with if it changes, or `undefined`.
    pub fn record(&mut self, rounds: u32, seconds: f64) -> Option<u32> {
        // The tuner keeps the threads here (no with_max_threads), so a new setup is a new batch.
        self.0.record(rounds, seconds).map(|setup| setup.batch)
    }
}

/// 32 big-endian bytes as a secret key: from 1 to n − 1.
fn scalar(bytes: &[u8]) -> Result<Scalar, JsError> {
    let bytes: [u8; 32] = bytes
        .try_into()
        .map_err(|_| JsError::new("a base key must be 32 bytes"))?;
    Option::<Scalar>::from(Scalar::from_repr(bytes.into()))
        .filter(|scalar| *scalar != Scalar::ZERO)
        .ok_or_else(|| JsError::new("these 32 bytes are not a valid secret key; draw new ones"))
}

/// A key whose npub matches the patterns, already checked on the CPU.
#[wasm_bindgen]
pub struct Key {
    found: search::Found,
    pattern: String,
}

#[wasm_bindgen]
impl Key {
    /// Which pattern group it matched first, as an index into the groups.
    #[wasm_bindgen(getter)]
    pub fn group(&self) -> usize {
        self.found.group
    }

    /// That group as text, e.g. `prefix:zap,suffix:xyz`.
    #[wasm_bindgen(getter)]
    pub fn pattern(&self) -> String {
        self.pattern.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn npub(&self) -> String {
        self.found.npub()
    }

    #[wasm_bindgen(getter)]
    pub fn nsec(&self) -> String {
        self.found.nsec()
    }

    /// The x-only public key, 32 bytes.
    #[wasm_bindgen(getter, js_name = publicKey)]
    pub fn public_key(&self) -> Vec<u8> {
        self.found.public_key.to_vec()
    }

    /// The secret key, 32 bytes.
    #[wasm_bindgen(getter, js_name = secretKey)]
    pub fn secret_key(&self) -> Vec<u8> {
        self.found.secret_key.to_vec()
    }
}
