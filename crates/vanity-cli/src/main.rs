//! `nostr-vanity`: searches for Nostr keys whose npub matches patterns, on the GPU.
//!
//! Keys go to stdout; progress and everything else go to stderr, so the output can be piped.

use std::io::{IsTerminal, Write};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use vanity_core::Result;
use vanity_core::gpu::{self, Gpu};
use vanity_core::pattern::{Condition, Group, Kind, Patterns};
use vanity_core::search::{Found, MAX_BATCH, MAX_THREADS, Search};
use vanity_core::tune::{BatchTuner, MAX_TUNED_THREADS, Setup};

/// How long one GPU dispatch should take. Long enough that waiting for the result costs
/// little, short enough to stay far from the GPU timeout of the operating system (about 2 s
/// on Windows, which also applies under WSL2).
const TARGET_DISPATCH: Duration = Duration::from_millis(200);

/// Upper limit for the rounds per dispatch, whatever the timing says.
const MAX_STEPS: u32 = 1 << 16;

/// How often the progress line is redrawn.
const PROGRESS_EVERY: Duration = Duration::from_millis(500);

/// Where the search starts: one round takes an Intel UHD 770 about 0.1 s (at a batch of 64),
/// while a long search on a larger GPU tries more (an RTX 4080 is 7% faster with 262144).
const DEFAULT_THREADS: u32 = 65536;

const HELP: &str = "\
Search for Nostr keys whose npub matches patterns, on the GPU

Usage: nostr-vanity [OPTIONS]

Patterns:
  -p, --pattern <GROUP>  Conditions that must all hold, as kind:text joined by commas.
                         The kinds are prefix, suffix and contains. Repeat --pattern to
                         accept a key that matches any one of the groups
      --prefix <TEXT>    Same as --pattern prefix:TEXT
      --suffix <TEXT>    Same as --pattern suffix:TEXT
      --contains <TEXT>  Same as --pattern contains:TEXT

Options:
  -f, --format <FORMAT>  npub: npub and nsec (default); hex: public and secret key in hex
  -n, --count <N>        Stop after N keys (default 1)
      --threads <N>      GPU threads, each walking its own run of keys. Without this option
                         the search starts at 65536, and if it is expected to take more than
                         five minutes, it also tries more threads and keeps the fastest
      --batch <N>        Batch size of the GPU search, 1 to 1024. A larger batch takes fewer
                         operations per key but more GPU memory per thread. Without this
                         option the search uses 64, and if it is expected to take more than
                         five minutes, it tries larger batches and keeps the fastest
      --list-adapters    List the GPUs that wgpu can see, and exit
  -h, --help             Print this help
  -V, --version          Print the version

Patterns look at the 58 characters after npub1. They can only use the bech32 characters
qpzry9x8gf2tvdw0s3jn54khce6mua7l (no 1, b, i or o). Upper case is allowed.

The GPU is picked with wgpu's variables, e.g. WGPU_ADAPTER_NAME=nvidia.

Examples:
  nostr-vanity --prefix zap
  nostr-vanity --pattern prefix:zap,suffix:xyz --pattern contains:sats -n 3
  nostr-vanity --suffix 7 --format hex
";

/// What the command line asks for.
enum Command {
    Help,
    Version,
    ListAdapters,
    Search(Args),
}

struct Args {
    /// Groups in the order they were given: a whole `--pattern` group, or one shorthand.
    patterns: Vec<PatternArg>,
    format: Format,
    count: u64,
    /// `None`: start at DEFAULT_THREADS, and let a long search try more (see vanity_core::tune).
    threads: Option<u32>,
    /// `None`: let the search pick (see vanity_core::tune).
    batch: Option<u32>,
}

enum PatternArg {
    Group(String),
    Condition(Kind, String),
}

#[derive(Clone, Copy)]
enum Format {
    /// npub and nsec (NIP-19).
    Npub,
    /// Public key and secret key in hex.
    Hex,
}

fn main() -> ExitCode {
    // wgpu reports driver problems through `log`; see them with e.g. RUST_LOG=wgpu_hal=info.
    env_logger::init();
    let args = match parse_args() {
        Ok(Command::Help) => {
            print!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Ok(Command::Version) => {
            println!("nostr-vanity {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Ok(Command::ListAdapters) => {
            vanity_core::block_on(list_adapters());
            return ExitCode::SUCCESS;
        }
        Ok(Command::Search(args)) => args,
        Err(e) => {
            eprintln!("error: {e}\n\nSee nostr-vanity --help.");
            return ExitCode::from(2);
        }
    };
    match vanity_core::block_on(run(&args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            // Debug prints the pseudo-backtrace with the notes; Display only the kind.
            eprintln!("error: {e:?}");
            ExitCode::FAILURE
        }
    }
}

fn parse_args() -> std::result::Result<Command, lexopt::Error> {
    use lexopt::prelude::*;

    let mut args = Args {
        patterns: Vec::new(),
        format: Format::Npub,
        count: 1,
        threads: None,
        batch: None,
    };
    let mut parser = lexopt::Parser::from_env();
    while let Some(arg) = parser.next()? {
        match arg {
            Short('p') | Long("pattern") => {
                let group = parser.value()?.string()?;
                args.patterns.push(PatternArg::Group(group));
            }
            Long("prefix") | Long("suffix") | Long("contains") => {
                let kind = match arg {
                    Long("prefix") => Kind::Prefix,
                    Long("suffix") => Kind::Suffix,
                    _ => Kind::Contains,
                };
                let text = parser.value()?.string()?;
                args.patterns.push(PatternArg::Condition(kind, text));
            }
            Short('f') | Long("format") => {
                args.format = match parser.value()?.string()?.as_str() {
                    "npub" => Format::Npub,
                    "hex" => Format::Hex,
                    other => {
                        return Err(format!("unknown format {other:?}: use npub or hex").into());
                    }
                };
            }
            Short('n') | Long("count") => {
                args.count = parser.value()?.parse()?;
                if args.count == 0 {
                    return Err("--count must be at least 1".into());
                }
            }
            Long("threads") => {
                let threads = parser.value()?.parse()?;
                args.threads = Some(threads);
                if !(1..=MAX_THREADS).contains(&threads) {
                    return Err(format!("--threads must be between 1 and {MAX_THREADS}").into());
                }
            }
            Long("batch") => {
                let batch = parser.value()?.parse()?;
                if !(1..=MAX_BATCH).contains(&batch) {
                    return Err(format!("--batch must be between 1 and {MAX_BATCH}").into());
                }
                args.batch = Some(batch);
            }
            Long("list-adapters") => return Ok(Command::ListAdapters),
            Short('h') | Long("help") => return Ok(Command::Help),
            Short('V') | Long("version") => return Ok(Command::Version),
            _ => return Err(arg.unexpected()),
        }
    }
    if args.patterns.is_empty() {
        return Err("give at least one pattern, e.g. --prefix zap".into());
    }
    Ok(Command::Search(args))
}

async fn list_adapters() {
    for adapter in gpu::instance()
        .enumerate_adapters(wgpu::Backends::all())
        .await
    {
        print_adapter(&adapter.get_info());
    }
}

async fn run(args: &Args) -> Result<()> {
    // Check the patterns before spending time on the GPU.
    let patterns = patterns(&args.patterns)?;
    let gpu = Gpu::new().await?;
    eprint!("using ");
    print_adapter(&gpu.adapter.get_info());
    let expected = 1.0 / patterns.probability();
    eprintln!(
        "looking for {patterns} (about 1 in {} keys)",
        human(expected)
    );

    // One tuner for the whole run: after a key, the search starts over with the setup it has.
    let threads = args.threads.unwrap_or(DEFAULT_THREADS);
    let mut tuner = match args.batch {
        Some(batch) => BatchTuner::fixed(threads, batch),
        None => {
            let tuner = BatchTuner::new(
                threads,
                TARGET_DISPATCH.as_secs_f64(),
                args.count as f64 * expected,
            );
            // Without --threads, a long search also tries more threads.
            match args.threads {
                Some(_) => tuner,
                None => tuner.with_max_threads(MAX_TUNED_THREADS, expected),
            }
        }
    };
    let mut search = Search::random_with_batch(&gpu, patterns, threads, tuner.batch()).await?;
    let mut progress = Progress::new(expected);
    let mut steps = 1;
    let mut found = 0;
    let mut settled = tuner.is_settled();
    loop {
        let started = Instant::now();
        let batch = search.advance(steps).await?;
        let took = started.elapsed();
        progress.keys += search.keys_per_advance(steps);

        // Only one key per base: keys from the same base are related (see Search::reseed), so
        // the other matches of this batch are thrown away and the search starts over.
        if let Some(key) = batch.found.first() {
            progress.clear();
            print_key(key, &search.patterns().groups()[key.group], args.format);
            found += 1;
            if found == args.count {
                progress.finish(found);
                return Ok(());
            }
            search.reseed();
        }

        if let Some(setup) = tuner.record(steps, took.as_secs_f64()) {
            let keys = search.keys_per_advance(steps);
            let patterns = search.patterns().clone();
            // The old buffers go before the new ones are made.
            drop(search);
            search =
                match Search::random_with_batch(&gpu, patterns.clone(), setup.threads, setup.batch)
                    .await
                {
                    Ok(search) => search,
                    Err(error) => {
                        let fallback = tuner.failed();
                        progress.clear();
                        eprintln!(
                            "{} failed, staying at {}: {error}",
                            describe(setup),
                            describe(fallback)
                        );
                        Search::random_with_batch(&gpu, patterns, fallback.threads, fallback.batch)
                            .await?
                    }
                };
            // As many keys per dispatch as before, so about as long.
            steps = (keys / search.keys_per_advance(1)).clamp(1, u64::from(MAX_STEPS)) as u32;
        } else {
            steps = next_steps(steps, took);
        }
        if !settled && tuner.is_settled() {
            settled = true;
            if tuner.timed().len() > 1 {
                progress.clear();
                let timed: Vec<String> = tuner
                    .timed()
                    .iter()
                    .map(|&(setup, rate)| format!("{}: {} keys/s", describe(setup), human(rate)))
                    .collect();
                eprintln!("{} (timed {})", describe(tuner.setup()), timed.join(", "));
            }
        }
        progress.show();
    }
}

/// "batch 128, 262144 threads".
fn describe(setup: Setup) -> String {
    format!("batch {}, {} threads", setup.batch, setup.threads)
}

/// The pattern arguments as groups, in the order they were given.
fn patterns(args: &[PatternArg]) -> Result<Patterns> {
    let groups = args
        .iter()
        .map(|arg| match arg {
            PatternArg::Group(text) => text.parse(),
            PatternArg::Condition(kind, text) => Group::new(vec![Condition::new(*kind, text)?]),
        })
        .collect::<Result<_>>()?;
    Patterns::new(groups)
}

/// Scales the keys per lane so the next dispatch takes about [`TARGET_DISPATCH`], changing it
/// at most twofold at a time so one odd measurement does not throw it off.
fn next_steps(steps: u32, took: Duration) -> u32 {
    let ratio = TARGET_DISPATCH.as_secs_f64() / took.as_secs_f64().max(1e-6);
    // Rounded, not truncated: truncating would shrink e.g. 2 rounds that took 1% too long to 1.
    let next = (f64::from(steps) * ratio.clamp(0.5, 2.0)).round() as u32;
    next.clamp(1, MAX_STEPS)
}

fn print_key(key: &Found, group: &Group, format: Format) {
    let mut out = std::io::stdout().lock();
    let result = match format {
        Format::Npub => writeln!(
            out,
            "pattern {group}\nnpub    {}\nnsec    {}\n",
            key.npub(),
            key.nsec()
        ),
        Format::Hex => writeln!(
            out,
            "pattern {group}\npubkey  {}\nseckey  {}\n",
            hex(&key.public_key),
            hex(&key.secret_key)
        ),
    };
    // A closed pipe (e.g. `| head`) is not worth a panic.
    let _ = result.and_then(|()| out.flush());
}

fn print_adapter(info: &wgpu::AdapterInfo) {
    eprintln!(
        "[{}] {} ({:?}) driver: {} {}",
        info.backend, info.name, info.device_type, info.driver, info.driver_info
    );
}

/// The progress line on stderr. It is only drawn when stderr is a terminal.
struct Progress {
    started: Instant,
    last_shown: Instant,
    keys: u64,
    expected: f64,
    terminal: bool,
}

impl Progress {
    fn new(expected: f64) -> Self {
        let now = Instant::now();
        Self {
            started: now,
            last_shown: now,
            keys: 0,
            expected,
            terminal: std::io::stderr().is_terminal(),
        }
    }

    fn rate(&self) -> f64 {
        self.keys as f64 / self.started.elapsed().as_secs_f64().max(1e-9)
    }

    fn show(&mut self) {
        if !self.terminal || self.last_shown.elapsed() < PROGRESS_EVERY {
            return;
        }
        self.last_shown = Instant::now();
        let rate = self.rate();
        eprint!(
            "\r\x1b[2K{} keys, {} keys/s, {} elapsed, about {} per match",
            human(self.keys as f64),
            human(rate),
            duration(self.started.elapsed().as_secs_f64()),
            duration(self.expected / rate),
        );
    }

    /// Wipes the progress line so other output starts on a clean line.
    fn clear(&self) {
        if self.terminal {
            eprint!("\r\x1b[2K");
        }
    }

    fn finish(&self, found: u64) {
        self.clear();
        eprintln!(
            "found {found} after {} keys in {} ({} keys/s)",
            human(self.keys as f64),
            duration(self.started.elapsed().as_secs_f64()),
            human(self.rate()),
        );
    }
}

/// 1234567 → "1.2M"; beyond the units, 1.2e21.
fn human(n: f64) -> String {
    if n >= 1e21 {
        return format!("{n:.1e}");
    }
    const UNITS: [(f64, &str); 6] = [
        (1e18, "E"),
        (1e15, "P"),
        (1e12, "T"),
        (1e9, "G"),
        (1e6, "M"),
        (1e3, "k"),
    ];
    match UNITS.iter().find(|(scale, _)| n >= *scale) {
        Some((scale, unit)) => format!("{:.1}{unit}", n / scale),
        None => format!("{n:.0}"),
    }
}

/// Seconds as a rough human duration.
fn duration(seconds: f64) -> String {
    const UNITS: [(f64, &str); 5] = [
        (365.25 * 86400.0, "years"),
        (86400.0, "days"),
        (3600.0, "h"),
        (60.0, "min"),
        (1.0, "s"),
    ];
    if seconds >= 1e3 * UNITS[0].0 {
        return format!("{} years", human(seconds / UNITS[0].0));
    }
    match UNITS.iter().find(|(scale, _)| seconds >= *scale) {
        Some((scale, unit)) => format!("{:.1} {unit}", seconds / scale),
        None => format!("{:.0} ms", seconds * 1e3),
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
