//! Measures how many keys per second the GPU search checks.
//!
//! ```sh
//! WGPU_ADAPTER_NAME=nvidia cargo run --release -p vanity-core --example bench -- \
//!     --threads 65536 --pattern prefix:zzzzzzzz --seconds 5 --repeat 3
//! WGPU_ADAPTER_NAME=intel cargo run --release -p vanity-core --example bench -- --sweep --batch 32
//! ```
//!
//! The base key is fixed, so every run of a given kernel walks the same keys. Each measurement first scales the
//! keys per lane until one dispatch takes about `--dispatch-ms` (like the CLI does), runs
//! `--warmup` seconds untimed (an idle GPU takes a while to reach its full clock), then counts
//! keys over `--seconds` of wall-clock time, including the readback after every dispatch. The
//! median of `--repeat` measurements is printed. `--rounds` fixes the rounds per dispatch instead
//! of scaling them: the scaling rounds down, so two versions a few percent apart can land on
//! different rounds (1 and 2 on the UHD 770), and the readback after each dispatch then weighs
//! differently in their rates.
//!
//! `--sweep` measures thread counts 2^12, 2^13, ... until a single round takes longer than
//! 0.5 s or the rate drops clearly below the best so far, so that implementations are
//! compared at their own best thread count, not at one fixed number.

use std::time::{Duration, Instant};

use k256::Scalar;
use k256::elliptic_curve::PrimeField;
use vanity_core::gpu::Gpu;
use vanity_core::pattern::Patterns;
use vanity_core::search::{DEFAULT_BATCH, MAX_THREADS, Search};

struct Options {
    threads: Vec<u32>,
    batch: u32,
    orbit: u32,
    sweep: bool,
    patterns: Vec<String>,
    seconds: f64,
    repeat: usize,
    warmup: f64,
    dispatch: Duration,
    max_round: Duration,
    rounds: Option<u32>,
}

fn main() {
    let options = parse();
    assert!(options.orbit == 0 || (matches!(options.orbit, 2 | 3) && options.batch == 64));
    println!("# orbit mode: {} (0 = baseline)", options.orbit);
    let gpu = vanity_core::block_on(Gpu::new()).expect("a GPU");
    let info = gpu.adapter.get_info();
    println!(
        "# adapter: {} ({:?}, {} {})",
        info.name, info.backend, info.driver, info.driver_info
    );

    let patterns: Patterns = {
        let groups = options
            .patterns
            .iter()
            .map(|group| group.parse().expect("a valid pattern group"))
            .collect();
        Patterns::new(groups).expect("valid patterns")
    };
    println!("# patterns: {patterns}");

    if options.sweep {
        let mut best = (0, 0.0);
        let mut threads = 1 << 12;
        while threads <= MAX_THREADS {
            let Some((rate, round)) = measure(&gpu, &patterns, threads, &options) else {
                break;
            };
            if rate > best.1 {
                best = (threads, rate);
            }
            if rate < best.1 * 0.85 {
                break;
            }
            // Twice the threads take about twice as long per round; do not even try a round
            // that would come near the GPU timeout.
            if round * 2 > options.max_round {
                println!(
                    "threads {}: one round would take about {:?}, stopping",
                    threads * 2,
                    round * 2
                );
                break;
            }
            threads *= 2;
        }
        println!("best: threads {} {:.3} Mkeys/s", best.0, best.1 / 1e6);
    } else {
        for &threads in &options.threads {
            measure(&gpu, &patterns, threads, &options);
        }
    }
}

/// The median keys/s over `options.repeat` runs and the time of one round, or `None` when one
/// round already takes too long at this thread count.
fn measure(
    gpu: &Gpu,
    patterns: &Patterns,
    threads: u32,
    options: &Options,
) -> Option<(f64, Duration)> {
    let created = Instant::now();
    let mut search = vanity_core::block_on(Search::with_benchmark_orbit(
        gpu,
        patterns.clone(),
        base(),
        threads,
        options.batch,
        options.orbit,
    ))
    .expect("search");

    // Drivers may finish compiling the pipeline on its first uses (the Intel iGPU takes a few
    // dispatches to reach full speed), so the first dispatches are not timed. The fourth one
    // bounds the dispatch time: a single round must stay well clear of the operating system's
    // GPU timeout.
    advance(&mut search, 1);
    let ready = created.elapsed();
    for _ in 0..2 {
        advance(&mut search, 1);
    }
    let started = Instant::now();
    advance(&mut search, 1);
    let one = started.elapsed();
    if one > options.max_round {
        println!("threads {threads}: one round takes {one:?}, stopping");
        return None;
    }

    // Scale the rounds per dispatch towards the target dispatch time.
    let mut steps = options.rounds.unwrap_or(1);
    for _ in 0..if options.rounds.is_some() { 0 } else { 12 } {
        let started = Instant::now();
        advance(&mut search, steps);
        let took = started.elapsed();
        let ratio = options.dispatch.as_secs_f64() / took.as_secs_f64().max(1e-6);
        let next = ((f64::from(steps) * ratio.clamp(0.25, 4.0)) as u32).clamp(1, 1 << 20);
        if (0.9..1.1).contains(&ratio) {
            break;
        }
        steps = next;
    }

    // A GPU that was idle takes a few seconds under load to reach its full clock.
    let started = Instant::now();
    while started.elapsed().as_secs_f64() < options.warmup {
        advance(&mut search, steps);
    }

    let mut rates = Vec::new();
    for _ in 0..options.repeat {
        let mut keys = 0u64;
        let started = Instant::now();
        while started.elapsed().as_secs_f64() < options.seconds {
            keys += advance(&mut search, steps);
        }
        rates.push(keys as f64 / started.elapsed().as_secs_f64());
    }
    rates.sort_by(f64::total_cmp);
    let mid = rates.len() / 2;
    let median = if rates.len().is_multiple_of(2) {
        (rates[mid - 1] + rates[mid]) / 2.0
    } else {
        rates[mid]
    };
    let list: Vec<String> = rates.iter().map(|r| format!("{:.3}", r / 1e6)).collect();
    println!(
        "threads {threads:>8} batch {:>4} rounds {steps:>6}: {:.3} Mkeys/s (runs: {}) buffers {:.2} MiB, \
         first dispatch after {:.2} s",
        options.batch,
        median / 1e6,
        list.join(", "),
        search.buffer_bytes() as f64 / (1 << 20) as f64,
        ready.as_secs_f64(),
    );
    Some((median, one))
}

/// Runs one dispatch and returns how many keys it checked. A match is rare with the default
/// patterns but does happen at billions of keys per second; it is printed (to stderr, without
/// the secret key) and the timing goes on, since finding it is part of the work being timed.
fn advance(search: &mut Search, steps: u32) -> u64 {
    let batch = vanity_core::block_on(search.advance(steps)).expect("dispatch");
    for found in &batch.found {
        eprintln!("# found {found:?}");
    }
    assert_eq!(batch.dropped, 0, "the bench patterns should match rarely");
    search.keys_per_advance(steps)
}

/// A fixed base key, so every run walks the same keys.
fn base() -> Scalar {
    let mut bytes = [0u8; 32];
    for (i, byte) in bytes.iter_mut().enumerate() {
        *byte = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    Scalar::from_repr(bytes.into()).expect("below n")
}

fn parse() -> Options {
    let mut options = Options {
        threads: Vec::new(),
        batch: DEFAULT_BATCH,
        orbit: 0,
        sweep: false,
        patterns: Vec::new(),
        seconds: 5.0,
        repeat: 3,
        warmup: 3.0,
        dispatch: Duration::from_millis(250),
        max_round: Duration::from_millis(500),
        rounds: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| panic!("{arg} needs a value"));
        match arg.as_str() {
            "--threads" => options.threads.push(value().parse().expect("a number")),
            "--orbit" => options.orbit = value().parse().expect("0, 2 or 3"),
            "--batch" => options.batch = value().parse().expect("a number"),
            "--sweep" => options.sweep = true,
            "--pattern" => options.patterns.push(value()),
            "--seconds" => options.seconds = value().parse().expect("a number"),
            "--repeat" => options.repeat = value().parse().expect("a number"),
            "--warmup" => options.warmup = value().parse().expect("a number"),
            "--max-round-ms" => {
                options.max_round = Duration::from_millis(value().parse().expect("a number"));
            }
            "--rounds" => options.rounds = Some(value().parse().expect("a number")),
            "--dispatch-ms" => {
                options.dispatch = Duration::from_millis(value().parse().expect("a number"));
            }
            other => panic!("unknown argument {other}"),
        }
    }
    assert!(options.repeat > 0, "--repeat must be positive");
    if options.threads.is_empty() {
        options.threads.push(65536);
    }
    if options.patterns.is_empty() {
        options.patterns.push("prefix:zzzzzzzz".to_string());
    }
    options
}
