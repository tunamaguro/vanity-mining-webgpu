//! Picking the batch that searches fastest on this device, while the search runs.
//!
//! A bigger batch shares each field inversion between more keys, so it takes fewer operations
//! per key, but every thread keeps `batch` products in private memory, and one round takes
//! longer. Which batch is fastest depends on the device and its compiler: an RTX 4080 checks
//! about 15% more keys per second at 128 than at 32 (and 40% fewer at 256), while an Intel UHD
//! 770 gains up to 7% at 64 and little more beyond. [`BatchTuner`] does not guess from the
//! device's name; it times the search itself.
//!
//! The search starts at [`DEFAULT_BATCH`]. Once its speed is measured, the tuner works out how
//! long the search is expected to take. A short search stays at the default: it is over before
//! a better batch could pay back the time spent finding it. A long one tries larger batches (96,
//! 128, then doubling) for as long as that gets faster, and settles on the fastest batch it
//! timed. Each try means a new pipeline and a few seconds of searching with it; the keys checked
//! meanwhile count like any others. A batch is not tried if one round of it would take longer
//! than the caller's target dispatch time, so a slow device keeps the default.
//!
//! The tuner only does the bookkeeping. The caller runs and times the dispatches, and builds a
//! new [`Search`](crate::search::Search) when [`BatchTuner::record`] asks for another batch, so
//! the same tuner works in the browser, where the timing is JavaScript's. One tuner serves a
//! whole run: when a key is found, the search starts over from a new base with the batch it
//! has, and the tuning goes on (or stays settled) as before.

use crate::search::DEFAULT_BATCH;

/// The largest batch the tuner tries. Beyond it, even a device where the larger batch costs
/// nothing more could gain at most about 2% per doubling (the inversion is already a few
/// percent of the work at 256), while each thread's products take 40 bytes per key of batch.
pub const MAX_TUNED_BATCH: u32 = 256;

/// Searches expected to take less than this, at the default batch, keep it. An Intel UHD 770,
/// which gains little from the larger batches, loses about 4 s of searching to trying them
/// (building two pipelines, and half speed after each), about 1% of a search this long.
const WORTH_TUNING_SECONDS: f64 = 300.0;

/// Seconds of dispatches not timed at the start of the search and after each change of batch.
/// A GPU that was idle takes a while to reach its full clock, and it is idle while a pipeline
/// is built: an Intel UHD 770 runs at half speed for about 1.7 s after each, then jumps.
const WARMUP_SECONDS: f64 = 3.0;

/// Dispatches are timed in windows of this many seconds.
const WINDOW_SECONDS: f64 = 0.5;

/// A batch's speed is taken once a window is at most this much faster than the one before it.
const STEADY: f64 = 0.02;

/// The batch tried after `batch`: twice as large, but 96 between 64 and 128. The step through 96
/// lands closer to the fastest batch (an RTX 4080 is 3% faster at 96 than at 64), and a device
/// whose private memory runs short above 64 stops there when 96 is slower, before it tries 128:
/// an Intel UHD 770 under DX12 runs about 3 times slower per round from a batch of 100 (its
/// private memory passes 4 KB per thread) and loses the device building the pipeline at 128.
fn next_batch(batch: u32) -> u32 {
    match batch {
        64 => 96,
        96 => 128,
        _ => 2 * batch,
    }
}

/// Chooses the batch of a search from timings of its dispatches. See the [module docs](self).
#[derive(Debug, Clone)]
pub struct BatchTuner {
    threads: u32,
    /// Seconds per dispatch the caller aims at; a batch whose single round would take longer is
    /// not tried.
    target: f64,
    /// Keys the whole search is expected to check.
    expected: f64,
    /// Keys checked so far.
    checked: f64,
    /// The batch the caller is searching with.
    batch: u32,
    /// Keys per second of each batch timed so far, in the order they were timed.
    timed: Vec<(u32, f64)>,
    /// `None` once the batch is settled.
    timing: Option<Timing>,
}

/// The dispatches timed so far at the current batch.
#[derive(Debug, Clone, Default)]
struct Timing {
    /// Seconds of dispatches still to leave out.
    skip_seconds: f64,
    /// Whether the next dispatch is the first one at this batch, which is left out: drivers may
    /// finish compiling the pipeline on its first use.
    first: bool,
    /// The window being filled.
    window: Window,
    /// The last full window.
    previous: Option<Window>,
}

/// Dispatches timed together.
#[derive(Debug, Clone, Copy, Default)]
struct Window {
    keys: f64,
    seconds: f64,
    rounds: u64,
}

impl Window {
    fn rate(&self) -> f64 {
        self.keys / self.seconds
    }

    fn add(&mut self, other: Window) {
        self.keys += other.keys;
        self.seconds += other.seconds;
        self.rounds += other.rounds;
    }
}

impl BatchTuner {
    /// A tuner for a search over `threads` lanes that is expected to check `expected_keys`
    /// keys in all (e.g. the keys to find divided by
    /// [`Patterns::probability`](crate::pattern::Patterns::probability)), whose caller aims at
    /// dispatches of `target_seconds`.
    pub fn new(threads: u32, target_seconds: f64, expected_keys: f64) -> Self {
        Self {
            threads,
            target: target_seconds,
            expected: expected_keys,
            checked: 0.0,
            batch: DEFAULT_BATCH,
            timed: Vec::new(),
            timing: Some(Timing {
                skip_seconds: WARMUP_SECONDS,
                first: true,
                ..Timing::default()
            }),
        }
    }

    /// A tuner that keeps `batch`, for a caller that chose it.
    pub fn fixed(threads: u32, batch: u32) -> Self {
        Self {
            threads,
            target: 0.0,
            expected: 0.0,
            checked: 0.0,
            batch,
            timed: Vec::new(),
            timing: None,
        }
    }

    /// The batch to search with.
    pub fn batch(&self) -> u32 {
        self.batch
    }

    /// Whether the batch is settled: [`BatchTuner::record`] will not ask for another one.
    pub fn is_settled(&self) -> bool {
        self.timing.is_none()
    }

    /// The keys per second of each batch timed so far, in the order they were timed.
    pub fn timed(&self) -> &[(u32, f64)] {
        &self.timed
    }

    /// Records a dispatch of `rounds` rounds at [`BatchTuner::batch`] that took `seconds`.
    /// Returns the batch to search with from now on if it changes: the caller then builds a new
    /// search with it before the next dispatch.
    pub fn record(&mut self, rounds: u32, seconds: f64) -> Option<u32> {
        let keys =
            f64::from(self.threads) * f64::from(rounds) * f64::from(3 * (2 * self.batch - 1));
        self.checked += keys;
        let timing = self.timing.as_mut()?;
        if timing.first || timing.skip_seconds > 0.0 {
            timing.first = false;
            timing.skip_seconds -= seconds;
            return None;
        }
        // Shorter dispatches are still finding their size, and the wait for each result weighs
        // more in them.
        if seconds < self.target / 2.0 {
            return None;
        }
        timing.window.add(Window {
            keys,
            seconds,
            rounds: u64::from(rounds),
        });
        if timing.window.seconds < WINDOW_SECONDS {
            return None;
        }
        let window = std::mem::take(&mut timing.window);
        // Until a window is not clearly faster than the one before, the GPU is still getting up
        // to speed (its clock, or the driver's work on the new pipeline).
        let mut both = timing.previous.replace(window)?;
        if window.rate() > both.rate() * (1.0 + STEADY) {
            return None;
        }
        both.add(window);
        self.timed.push((self.batch, both.rate()));
        self.next(both.rate(), both.seconds / both.rounds as f64)
    }

    /// What to do once the current batch is timed at `rate` keys/s and `round_seconds` per
    /// round.
    fn next(&mut self, rate: f64, round_seconds: f64) -> Option<u32> {
        if self.timed.len() == 1 {
            let remaining = (self.expected - self.checked).max(0.0) / rate;
            if remaining < WORTH_TUNING_SECONDS {
                return self.settle();
            }
        }
        let fastest = self.timed.iter().all(|&(_, other)| other <= rate);
        let next = next_batch(self.batch);
        // One round is the shortest dispatch there can be, and takes about as many times
        // longer as it has more keys.
        let next_round_seconds =
            round_seconds * f64::from(2 * next - 1) / f64::from(2 * self.batch - 1);
        if fastest && next <= MAX_TUNED_BATCH && next_round_seconds <= self.target {
            self.batch = next;
            self.timing = Some(Timing {
                skip_seconds: WARMUP_SECONDS,
                first: true,
                ..Timing::default()
            });
            return Some(next);
        }
        self.settle()
    }

    /// Tells the tuner that the caller could not build a search with the batch
    /// [`BatchTuner::record`] asked for (a device may not manage a larger batch). Settles on the
    /// fastest batch timed before it, and returns that batch to build the search with instead.
    pub fn failed(&mut self) -> u32 {
        self.batch = self
            .timed
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(DEFAULT_BATCH, |&(batch, _)| batch);
        self.timing = None;
        self.batch
    }

    /// Settles on the fastest batch timed, and returns it if that means a change.
    fn settle(&mut self) -> Option<u32> {
        self.timing = None;
        let fastest = self
            .timed
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(self.batch, |&(batch, _)| batch);
        (fastest != self.batch).then(|| {
            self.batch = fastest;
            fastest
        })
    }
}
