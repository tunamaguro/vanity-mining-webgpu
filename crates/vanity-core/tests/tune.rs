//! Checks `vanity_core::tune` against simulated devices: each batch and number of threads has a
//! fixed speed, and the caller's loop is the one the command line and the web page run.

use vanity_core::search::DEFAULT_BATCH;
use vanity_core::tune::{BatchTuner, MAX_TUNED_BATCH, MAX_TUNED_THREADS, Setup};

const THREADS: u32 = 65536;
/// The command line's and the web page's target dispatch time.
const TARGET: f64 = 0.2;
/// What waiting for a dispatch's result costs, on top of the work.
const OVERHEAD: f64 = 0.002;

/// A device that checks `rate(batch) * scale(threads) * clock(t)` keys per second `t` seconds
/// after it started on the current setup (a GPU takes a while to reach its full clock after
/// idling, as it does while a pipeline is built).
struct Device {
    rate: fn(u32) -> f64,
    /// How much faster than with [`THREADS`] it is with this many threads.
    scale: fn(u32) -> f64,
    clock: fn(f64) -> f64,
    /// The largest batch a search can be built with.
    max_batch: u32,
}

/// As fast with any number of threads.
fn flat(_: u32) -> f64 {
    1.0
}

/// Full speed from the start.
fn steady(_: f64) -> f64 {
    1.0
}

/// Like the Intel UHD 770: half speed for the first 1.7 s, then full speed.
fn jump(t: f64) -> f64 {
    if t < 1.7 { 0.5 } else { 1.0 }
}

/// Getting faster for the first 6 s, longer than the tuner's fixed warm-up.
fn ramp(t: f64) -> f64 {
    (0.4 + t / 10.0).min(1.0)
}

/// Points per round of a setup.
fn points(setup: Setup) -> f64 {
    f64::from(setup.threads) * f64::from(2 * setup.batch - 1)
}

/// Runs the caller's loop for `seconds` of simulated time, and returns the setups the tuner
/// switched to, in order, and when it settled.
fn run(device: &Device, tuner: &mut BatchTuner, seconds: f64) -> (Vec<Setup>, Option<f64>) {
    let mut switches = Vec::new();
    let mut settled = None;
    let mut steps = 1u32;
    let mut clock = 0.0;
    // When the current setup started.
    let mut since = 0.0;
    while clock < seconds {
        let setup = tuner.setup();
        let keys = 3.0 * points(setup) * f64::from(steps);
        let rate = (device.rate)(setup.batch)
            * (device.scale)(setup.threads)
            * (device.clock)(clock - since);
        let took = keys / rate + OVERHEAD;
        clock += took;
        if let Some(mut next) = tuner.record(steps, took) {
            assert_ne!(next, setup);
            if next.batch > device.max_batch {
                next = tuner.failed();
                assert!(tuner.is_settled());
            }
            switches.push(next);
            since = clock;
            steps = ((f64::from(steps) * points(setup) / points(next)) as u32).max(1);
        } else {
            let ratio = (TARGET / took).clamp(0.5, 2.0);
            steps = ((f64::from(steps) * ratio).round() as u32).clamp(1, 1 << 16);
        }
        if settled.is_none() && tuner.is_settled() {
            settled = Some(clock);
        }
    }
    (switches, settled)
}

/// The batches of `setups`, after checking that they all have [`THREADS`] threads.
fn batches(setups: &[Setup]) -> Vec<u32> {
    assert!(setups.iter().all(|setup| setup.threads == THREADS));
    setups.iter().map(|setup| setup.batch).collect()
}

/// A long search: an hour at any of these speeds.
fn long() -> f64 {
    3600.0 * 30e9
}

/// Like an RTX 4080: faster with each batch the tuner tries.
fn rtx_batch(batch: u32) -> f64 {
    match batch {
        64 => 20.5e9,
        96 => 21.1e9,
        128 => 21.6e9,
        _ => unreachable!("the tuner does not try a batch of {batch}"),
    }
}

/// Like an RTX 4080 up to 262144 threads, and faster with every doubling beyond, so that only
/// a limit stops the tuner.
fn rtx_threads(threads: u32) -> f64 {
    match threads {
        65536 => 1.0,
        131072 => 1.04,
        262144 => 1.07,
        524288 => 1.09,
        _ => 1.10,
    }
}

#[test]
fn measures_each_batch_through_the_warm_up() {
    for clock in [steady, jump, ramp] {
        let device = Device {
            rate: rtx_batch,
            scale: flat,
            clock,
            max_batch: 1024,
        };
        let mut tuner = BatchTuner::new(THREADS, TARGET, long());
        let (_, settled) = run(&device, &mut tuner, 80.0);
        let settled = settled.expect("settles");
        assert!(settled < 40.0, "settled after {settled} s");
        let timed: Vec<Setup> = tuner.timed().iter().map(|&(setup, _)| setup).collect();
        assert_eq!(batches(&timed), [DEFAULT_BATCH, 96, MAX_TUNED_BATCH]);
        for &(Setup { batch, .. }, rate) in tuner.timed() {
            let expected = (device.rate)(batch);
            assert!(
                (rate / expected - 1.0).abs() < 0.03,
                "batch {batch}: {rate} keys/s"
            );
        }
    }
}

#[test]
fn stops_at_the_largest_batch() {
    // Faster with every batch: the tuner does not go beyond MAX_TUNED_BATCH.
    let device = Device {
        rate: |batch| 10e9 + f64::from(batch) * 1e7,
        scale: flat,
        clock: steady,
        max_batch: 1024,
    };
    let mut tuner = BatchTuner::new(THREADS, TARGET, long());
    let (switches, _) = run(&device, &mut tuner, 60.0);
    assert_eq!(batches(&switches), [96, MAX_TUNED_BATCH]);
    assert!(tuner.is_settled());
    assert_eq!(tuner.batch(), MAX_TUNED_BATCH);
}

#[test]
fn back_to_the_default() {
    // Like an Intel UHD 770: a little slower at 96, and one round at 128 would be too long.
    let device = Device {
        rate: |batch| if batch == 64 { 240e6 } else { 236e6 },
        scale: flat,
        clock: jump,
        max_batch: 1024,
    };
    let mut tuner = BatchTuner::new(THREADS, TARGET, long());
    let (switches, _) = run(&device, &mut tuner, 20.0);
    assert_eq!(batches(&switches), [96, DEFAULT_BATCH]);
    assert!(tuner.is_settled());
    assert_eq!(tuner.batch(), DEFAULT_BATCH);
}

#[test]
fn back_to_the_peak() {
    for clock in [steady, jump, ramp] {
        let device = Device {
            rate: |batch| match batch {
                64 => 10e9,
                96 => 12e9,
                _ => 11e9,
            },
            scale: flat,
            clock,
            max_batch: 1024,
        };
        let mut tuner = BatchTuner::new(THREADS, TARGET, long());
        let (switches, _) = run(&device, &mut tuner, 40.0);
        assert_eq!(batches(&switches), [96, 128, 96]);
        assert!(tuner.is_settled());
        assert_eq!(tuner.batch(), 96);
    }
}

#[test]
fn larger_batches_that_fail() {
    let device = Device {
        rate: |batch| f64::from(batch) * 1e9,
        scale: flat,
        clock: steady,
        max_batch: 96,
    };
    let mut tuner = BatchTuner::new(THREADS, TARGET, long());
    let (switches, _) = run(&device, &mut tuner, 30.0);
    assert_eq!(batches(&switches), [96, 96]);
    assert_eq!(tuner.batch(), 96);
}

#[test]
fn short_searches_keep_the_default() {
    let device = Device {
        rate: |batch| f64::from(batch) * 1e9,
        scale: flat,
        clock: steady,
        max_batch: 1024,
    };
    // A few minutes at the default batch.
    let mut tuner = BatchTuner::new(THREADS, TARGET, 200.0 * 64e9);
    let (switches, settled) = run(&device, &mut tuner, 20.0);
    assert!(switches.is_empty());
    assert!(settled.is_some());
    assert_eq!(tuner.timed().len(), 1);
}

#[test]
fn slow_devices_keep_the_default() {
    // One round at 64 takes about 0.4 s already, so one at 96 would be over the target.
    let device = Device {
        rate: |_| 60e6,
        scale: flat,
        clock: steady,
        max_batch: 1024,
    };
    let mut tuner = BatchTuner::new(THREADS, TARGET, long());
    let (switches, settled) = run(&device, &mut tuner, 20.0);
    assert!(switches.is_empty());
    assert!(settled.is_some());
    assert_eq!(tuner.batch(), DEFAULT_BATCH);
}

#[test]
fn fixed() {
    let device = Device {
        rate: |batch| f64::from(batch) * 1e9,
        scale: flat,
        clock: steady,
        max_batch: 1024,
    };
    let mut tuner = BatchTuner::fixed(THREADS, 8);
    let (switches, _) = run(&device, &mut tuner, 5.0);
    assert!(switches.is_empty());
    assert!(tuner.is_settled());
    assert_eq!(tuner.batch(), 8);
    assert!(tuner.timed().is_empty());
}

#[test]
fn more_threads_on_a_large_gpu() {
    for clock in [steady, jump] {
        let device = Device {
            rate: rtx_batch,
            scale: rtx_threads,
            clock,
            max_batch: 1024,
        };
        let mut tuner =
            BatchTuner::new(THREADS, TARGET, long()).with_max_threads(MAX_TUNED_THREADS, 1e15);
        let (switches, settled) = run(&device, &mut tuner, 120.0);
        assert!(switches.iter().all(|s| s.threads <= MAX_TUNED_THREADS));
        assert_eq!(
            tuner.setup(),
            Setup {
                threads: MAX_TUNED_THREADS,
                batch: MAX_TUNED_BATCH
            }
        );
        let settled = settled.expect("settles");
        assert!(settled < 40.0, "settled after {settled} s");
    }
}

#[test]
fn restarts_limit_the_threads() {
    // Starting over with 262144 threads (about 0.26 s) would be more than 1% of the 18 s or so
    // between keys found.
    let device = Device {
        rate: rtx_batch,
        scale: rtx_threads,
        clock: steady,
        max_batch: 1024,
    };
    let mut tuner =
        BatchTuner::new(THREADS, TARGET, long()).with_max_threads(MAX_TUNED_THREADS, 4e11);
    let (switches, settled) = run(&device, &mut tuner, 80.0);
    assert!(switches.iter().all(|s| s.threads <= 131072));
    assert_eq!(
        tuner.setup(),
        Setup {
            threads: 131072,
            batch: MAX_TUNED_BATCH
        }
    );
    let settled = settled.expect("settles");
    assert!(settled < 40.0, "settled after {settled} s");
}

#[test]
fn small_gpus_keep_the_threads() {
    // Like an Intel UHD 770: one round with twice the threads would be over the target.
    let device = Device {
        rate: |batch| if batch == 64 { 240e6 } else { 236e6 },
        scale: |threads| if threads == THREADS { 1.0 } else { 0.97 },
        clock: jump,
        max_batch: 1024,
    };
    let mut tuner =
        BatchTuner::new(THREADS, TARGET, long()).with_max_threads(MAX_TUNED_THREADS, 1e15);
    let (switches, _) = run(&device, &mut tuner, 20.0);
    assert_eq!(batches(&switches), [96, DEFAULT_BATCH]);
    assert!(tuner.is_settled());
    assert_eq!(tuner.threads(), THREADS);
}
