//! Picking the batch (and, if the caller lets it, the number of threads) that searches fastest
//! on this device, while the search runs.
//!
//! A bigger batch shares each field inversion between more keys, so it takes fewer operations
//! per key, but every thread keeps `batch` products in private memory, and one round takes
//! longer. Which batch is fastest depends on the device and its compiler: an RTX 4080 checks
//! about 15% more keys per second at 128 than at 32 (and 40% fewer at 256), while an Intel UHD
//! 770 gains up to 7% at 64 and little more beyond. More threads keep a large GPU busier: an RTX
//! 4080 checks 3 to 7% more keys per second with 262144 threads than with 65536, while an Intel
//! UHD 770 is 3% slower with 262144. [`BatchTuner`] does
//! not guess from the device's name; it times the search itself.
//!
//! The search starts at [`DEFAULT_BATCH`]. Once its speed is measured, the tuner works out how
//! long the search is expected to take. A short search stays at the default: it is over before
//! a better batch could pay back the time spent finding it. A long one tries larger batches (96,
//! then 128) for as long as that gets faster. Then, if the caller allows more threads
//! ([`BatchTuner::with_max_threads`]), it doubles the threads with the fastest batch for as long
//! as that gets faster. It settles on the fastest setup it timed. Each try means a new search
//! and a few seconds of searching with it; the keys checked meanwhile count like any others. A
//! setup is not tried if one round of it would take longer than the caller's target dispatch
//! time, so a slow device keeps the default.
//!
//! The tuner only does the bookkeeping. The caller runs and times the dispatches, and builds a
//! new [`Search`](crate::search::Search) when [`BatchTuner::record`] asks for another setup, so
//! the same tuner works in the browser, where the timing is JavaScript's. One tuner serves a
//! whole run: when a key is found, the search starts over from a new base with the setup it
//! has, and the tuning goes on (or stays settled) as before.

use crate::search::DEFAULT_BATCH;

/// The largest batch the tuner tries. At 128 the inversion is about 6% of an RTX 4080's work, so
/// 256 could gain at most about 3%, while each thread's products would take 10 KB. An RTX 4080
/// is 5 to 47% slower at 256, and a search at 256 spoils the rest of the process: under DX12
/// every later search runs at half speed, at any batch, and under Vulkan building the next one
/// can lose the device.
pub const MAX_TUNED_BATCH: u32 = 128;

/// The most threads a caller should let the tuner try ([`BatchTuner::with_max_threads`]). An
/// RTX 4080 checks 3 to 7% more keys per second with 262144 threads than with 65536, but with a
/// million it is anywhere from 6% faster to 14% slower from one run to the next.
pub const MAX_TUNED_THREADS: u32 = 1 << 18;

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

/// A setup's speed is taken once a window is at most this much faster than the one before it.
const STEADY: f64 = 0.02;

/// Seconds the CPU takes per thread to start the search over (about 0.4 µs on a desktop CPU:
/// 0.85 s for 2^21 threads), with room for slower ones.
const RESTART_SECONDS_PER_THREAD: f64 = 1e-6;

/// The largest share of the time between restarts of the search that a restart may take, for
/// the tuner to try more threads.
pub const RESTART_SHARE: f64 = 0.01;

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

/// The threads and the batch of a search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Setup {
    pub threads: u32,
    pub batch: u32,
}

impl Setup {
    /// Keys one round checks: three for each of the 2 * batch - 1 points of every thread.
    fn keys_per_round(self) -> f64 {
        f64::from(self.threads) * f64::from(3 * (2 * self.batch - 1))
    }
}

/// Chooses the batch (and the threads) of a search from timings of its dispatches. See the
/// [module docs](self).
#[derive(Debug, Clone)]
pub struct BatchTuner {
    /// Seconds per dispatch the caller aims at; a setup whose single round would take longer is
    /// not tried.
    target: f64,
    /// Keys the whole search is expected to check.
    expected: f64,
    /// Keys checked so far.
    checked: f64,
    /// The most threads the tuner may try. The threads it started with if it keeps them.
    max_threads: u32,
    /// Keys the search is expected to check between restarts.
    keys_per_restart: f64,
    /// The setup the caller is searching with.
    setup: Setup,
    /// Keys per second of each setup timed so far, in the order they were timed.
    timed: Vec<(Setup, f64)>,
    /// Seconds per round of each of them.
    round_seconds: Vec<f64>,
    /// Whether the batch is settled and the threads are being tried.
    trying_threads: bool,
    /// `None` once the setup is settled.
    timing: Option<Timing>,
}

/// The dispatches timed so far with the current setup.
#[derive(Debug, Clone, Default)]
struct Timing {
    /// Seconds of dispatches still to leave out.
    skip_seconds: f64,
    /// Whether the next dispatch is the first one with this setup, which is left out: drivers
    /// may finish compiling the pipeline on its first use.
    first: bool,
    /// The window being filled.
    window: Window,
    /// The last full window.
    previous: Option<Window>,
}

impl Timing {
    fn start() -> Self {
        Self {
            skip_seconds: WARMUP_SECONDS,
            first: true,
            ..Self::default()
        }
    }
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
    /// dispatches of `target_seconds`. It keeps the threads unless
    /// [`BatchTuner::with_max_threads`] allows more.
    pub fn new(threads: u32, target_seconds: f64, expected_keys: f64) -> Self {
        Self {
            target: target_seconds,
            expected: expected_keys,
            checked: 0.0,
            max_threads: threads,
            keys_per_restart: 0.0,
            setup: Setup {
                threads,
                batch: DEFAULT_BATCH,
            },
            timed: Vec::new(),
            round_seconds: Vec::new(),
            trying_threads: false,
            timing: Some(Timing::start()),
        }
    }

    /// A tuner that keeps `batch` and `threads`, for a caller that chose them.
    pub fn fixed(threads: u32, batch: u32) -> Self {
        Self {
            target: 0.0,
            expected: 0.0,
            checked: 0.0,
            max_threads: threads,
            keys_per_restart: 0.0,
            setup: Setup { threads, batch },
            timed: Vec::new(),
            round_seconds: Vec::new(),
            trying_threads: false,
            timing: None,
        }
    }

    /// Lets the tuner try up to `max_threads` threads, doubling them from the ones it started
    /// with once the batch is settled. `keys_per_restart` is how many keys the search is
    /// expected to check before it starts over (after each key it finds, see
    /// [`Search::restart`](crate::search::Search::restart)). Starting over works out on the CPU
    /// where every thread starts, so more threads are only tried while that takes at most
    /// [`RESTART_SHARE`] of the time between restarts.
    pub fn with_max_threads(mut self, max_threads: u32, keys_per_restart: f64) -> Self {
        self.keys_per_restart = keys_per_restart;
        self.max_threads = max_threads.max(self.setup.threads);
        self
    }

    /// The setup to search with.
    pub fn setup(&self) -> Setup {
        self.setup
    }

    /// The batch to search with.
    pub fn batch(&self) -> u32 {
        self.setup.batch
    }

    /// The threads to search with.
    pub fn threads(&self) -> u32 {
        self.setup.threads
    }

    /// Whether the setup is settled: [`BatchTuner::record`] will not ask for another one.
    pub fn is_settled(&self) -> bool {
        self.timing.is_none()
    }

    /// The keys per second of each setup timed so far, in the order they were timed.
    pub fn timed(&self) -> &[(Setup, f64)] {
        &self.timed
    }

    /// Records a dispatch of `rounds` rounds with [`BatchTuner::setup`] that took `seconds`.
    /// Returns the setup to search with from now on if it changes: the caller then builds a new
    /// search with it before the next dispatch.
    pub fn record(&mut self, rounds: u32, seconds: f64) -> Option<Setup> {
        let keys = self.setup.keys_per_round() * f64::from(rounds);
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
        self.timed.push((self.setup, both.rate()));
        self.round_seconds.push(both.seconds / both.rounds as f64);
        self.next(both.rate())
    }

    /// What to do once the current setup is timed at `rate` keys/s.
    fn next(&mut self, rate: f64) -> Option<Setup> {
        if self.timed.len() == 1 {
            let remaining = (self.expected - self.checked).max(0.0) / rate;
            if remaining < WORTH_TUNING_SECONDS {
                return self.settle();
            }
        }
        let fastest = self.timed.iter().all(|&(_, other)| other <= rate);
        let round_seconds = *self.round_seconds.last().unwrap();
        if !self.trying_threads {
            let next = Setup {
                batch: next_batch(self.setup.batch),
                ..self.setup
            };
            if fastest
                && next.batch <= MAX_TUNED_BATCH
                && self.fits(self.setup, round_seconds, next)
            {
                return self.try_setup(next);
            }
            // The batch is settled: on to the threads, from the fastest setup so far.
            self.trying_threads = true;
            let (best, best_round_seconds, best_rate) = self.fastest();
            return self.try_more_threads(best, best_round_seconds, best_rate);
        }
        if fastest {
            return self.try_more_threads(self.setup, round_seconds, rate);
        }
        self.settle()
    }

    /// Twice the threads of `from`, which took `round_seconds` per round at `rate` keys/s, if
    /// allowed.
    fn try_more_threads(&mut self, from: Setup, round_seconds: f64, rate: f64) -> Option<Setup> {
        let next = Setup {
            threads: from.threads.saturating_mul(2),
            ..from
        };
        let restart_seconds = f64::from(next.threads) * RESTART_SECONDS_PER_THREAD;
        if next.threads <= self.max_threads
            && self.fits(from, round_seconds, next)
            && restart_seconds <= RESTART_SHARE * self.keys_per_restart / rate
        {
            return self.try_setup(next);
        }
        self.settle()
    }

    /// Whether one round of `next` takes no longer than the target, from the `round_seconds`
    /// that one round of `from` took: one round is the shortest dispatch there can be, and takes
    /// about as many times longer as it has more keys.
    fn fits(&self, from: Setup, round_seconds: f64, next: Setup) -> bool {
        round_seconds * next.keys_per_round() / from.keys_per_round() <= self.target
    }

    fn try_setup(&mut self, next: Setup) -> Option<Setup> {
        self.setup = next;
        self.timing = Some(Timing::start());
        Some(next)
    }

    /// The fastest setup timed, its seconds per round and its keys per second.
    fn fastest(&self) -> (Setup, f64, f64) {
        let k = (0..self.timed.len())
            .max_by(|&a, &b| self.timed[a].1.total_cmp(&self.timed[b].1))
            .unwrap();
        (self.timed[k].0, self.round_seconds[k], self.timed[k].1)
    }

    /// Tells the tuner that the caller could not build a search with the setup
    /// [`BatchTuner::record`] asked for (a device may not manage a larger batch). Settles on the
    /// fastest setup timed before it, and returns that setup to build the search with instead.
    pub fn failed(&mut self) -> Setup {
        if !self.timed.is_empty() {
            self.setup = self.fastest().0;
        } else {
            self.setup.batch = DEFAULT_BATCH;
        }
        self.timing = None;
        self.setup
    }

    /// Settles on the fastest setup timed, and returns it if that means a change.
    fn settle(&mut self) -> Option<Setup> {
        self.timing = None;
        let fastest = self.fastest().0;
        (fastest != self.setup).then(|| {
            self.setup = fastest;
            fastest
        })
    }
}
