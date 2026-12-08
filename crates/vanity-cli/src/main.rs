//! `nostr-vanity`: find Nostr keys whose npub matches a pattern, on the GPU.

use clap::{Parser, ValueEnum};
use std::io::Write;
use std::process::ExitCode;
use std::time::{Duration, Instant};
use vanity_core::{FoundKey, KeyFormat, Miner, MinerConfig, Pattern, tune_iterations};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Format {
    /// Match the bech32 npub (after `npub1`)
    Npub,
    /// Match the 64-character hex public key
    Hex,
}

/// Search for Nostr keys whose public key matches a pattern, using WebGPU.
///
/// All given conditions must hold at once. Example:
///   nostr-vanity --prefix abc --suffix xyz
#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    /// The key must start with this (after `npub1`; `npub1` itself may be included)
    #[arg(short, long)]
    prefix: Option<String>,
    /// The key must end with this (for npub this includes the 6 checksum characters)
    #[arg(short, long)]
    suffix: Option<String>,
    /// The key must contain this somewhere
    #[arg(short, long)]
    contains: Option<String>,
    /// Which representation of the public key to match
    #[arg(short, long, value_enum, default_value_t = Format::Npub)]
    format: Format,
    /// Stop after finding this many keys
    #[arg(short = 'n', long, default_value_t = 1)]
    count: usize,
    /// GPU threads (rounded up to a multiple of 64)
    #[arg(long, default_value_t = MinerConfig::default().threads)]
    threads: u32,
    /// Points on each side of a batch inversion (larger = faster, more GPU memory per thread)
    #[arg(long, default_value_t = MinerConfig::default().batch)]
    batch: u32,
    /// Keep GPU scratch data in a buffer instead of registers (for weak or mobile GPUs)
    #[arg(long)]
    low_memory: bool,
    /// Target duration of one GPU dispatch in milliseconds
    #[arg(long, default_value_t = 250)]
    dispatch_ms: u64,
    /// Run the GPU self test step by step instead of searching
    #[arg(long)]
    diagnose: bool,
    /// Print results as JSON lines
    #[arg(long)]
    json: bool,
    /// Do not print progress to stderr
    #[arg(short, long)]
    quiet: bool,
}

fn main() -> ExitCode {
    let args = Args::parse();
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    if args.diagnose {
        let steps = pollster::block_on(vanity_core::run_diagnostics(args.low_memory, |name| {
            eprintln!("running: {name}")
        }));
        for s in &steps {
            match &s.result {
                Ok(()) => println!("ok    {}", s.name),
                Err(e) => println!("FAIL  {}: {e}", s.name),
            }
        }
        return if steps.iter().all(|s| s.result.is_ok()) {
            Ok(())
        } else {
            Err("diagnostics failed".into())
        };
    }
    let format = match args.format {
        Format::Npub => KeyFormat::Npub,
        Format::Hex => KeyFormat::Hex,
    };
    let pattern = Pattern::new(
        format,
        args.prefix.as_deref(),
        args.suffix.as_deref(),
        args.contains.as_deref(),
    )?;
    let config = MinerConfig {
        threads: args.threads,
        batch: args.batch,
        low_memory: args.low_memory,
    };
    let mut miner = pollster::block_on(Miner::new(pattern.clone(), config))?;
    let expected = pattern.expected_attempts();
    if !args.quiet {
        eprintln!("GPU     : {}", miner.adapter_info());
        eprintln!("pattern : {}", pattern.describe());
        eprintln!("expected: ~{} keys per hit", human(expected));
    }

    let target = args.dispatch_ms as f64 / 1000.0;
    let start = Instant::now();
    let mut last_report = Instant::now();
    let mut iterations = 1u32;
    let mut checked: u64 = 0;
    let mut found = 0usize;
    let stdout = std::io::stdout();
    while found < args.count {
        let t0 = Instant::now();
        let out = pollster::block_on(miner.step(iterations))?;
        iterations = tune_iterations(iterations, t0.elapsed().as_secs_f64(), target);
        checked += out.checked;
        if out.rejected > 0 {
            eprintln!(
                "warning: {} GPU hits failed CPU verification and were ignored",
                out.rejected
            );
        }
        for key in out.found {
            if found >= args.count {
                break;
            }
            found += 1;
            if !args.quiet {
                eprint!("\r\x1b[2K");
            }
            let mut lock = stdout.lock();
            print_key(&mut lock, &key, args.json)?;
            lock.flush()?;
        }
        if !args.quiet && last_report.elapsed() > Duration::from_millis(500) {
            last_report = Instant::now();
            let secs = start.elapsed().as_secs_f64();
            let rate = checked as f64 / secs;
            eprint!(
                "\r\x1b[2K{} keys/s  checked {}  found {}/{}  ~{} per hit",
                human(rate),
                human(checked as f64),
                found,
                args.count,
                duration(expected / rate)
            );
        }
    }
    if !args.quiet {
        eprintln!();
    }
    Ok(())
}

fn print_key(w: &mut impl Write, key: &FoundKey, json: bool) -> std::io::Result<()> {
    if json {
        writeln!(
            w,
            "{{\"npub\":\"{}\",\"nsec\":\"{}\",\"pubkey\":\"{}\",\"seckey\":\"{}\"}}",
            key.npub(),
            key.nsec(),
            key.public_hex(),
            key.secret_hex()
        )
    } else {
        writeln!(w, "npub   : {}", key.npub())?;
        writeln!(w, "nsec   : {}", key.nsec())?;
        writeln!(w, "pubkey : {}", key.public_hex())?;
        writeln!(w, "seckey : {}", key.secret_hex())?;
        writeln!(w)
    }
}

fn human(v: f64) -> String {
    const UNITS: [&str; 6] = ["", "K", "M", "G", "T", "P"];
    let mut v = v;
    let mut i = 0;
    while v >= 1000.0 && i + 1 < UNITS.len() {
        v /= 1000.0;
        i += 1;
    }
    if v >= 1000.0 {
        format!("{v:.2e}{}", UNITS[i])
    } else {
        format!("{v:.2}{}", UNITS[i])
    }
}

fn duration(secs: f64) -> String {
    if !secs.is_finite() {
        return "?".into();
    }
    let s = secs.round() as u64;
    match s {
        0..60 => format!("{s}s"),
        60..3600 => format!("{}m{:02}s", s / 60, s % 60),
        3600..86400 => format!("{}h{:02}m", s / 3600, (s % 3600) / 60),
        _ => format!("{:.1}d", secs / 86400.0),
    }
}
