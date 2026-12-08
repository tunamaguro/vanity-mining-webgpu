//! End-to-end check of the WGSL kernel against a CPU enumeration of exactly
//! the same keys. Skipped (with a message) when no GPU adapter is available.

use std::collections::BTreeSet;
use vanity_core::{FoundKey, KeyFormat, Miner, MinerConfig, MinerError, Pattern, Scalar};

const THREADS: u32 = 64;
const BATCH: u32 = 4;
const ITERS: u32 = 2;

fn lambda() -> Scalar {
    // Same constant as keys.rs (kept independent on purpose).
    let hex = "5363ad4cc05c30e0a5261c028812645a122e22ea20816678df02967c1b23bd72";
    let mut s = Scalar::from(0u64);
    for c in hex.chars() {
        s = s * Scalar::from(16u64) + Scalar::from(c.to_digit(16).unwrap() as u64);
    }
    s
}

/// All keys the GPU examines for the given base, filtered by the pattern.
fn expected(base: Scalar, pattern: &Pattern) -> BTreeSet<[u8; 32]> {
    let stride = Scalar::from(u64::MAX) + Scalar::from(1u64); // 2^64
    let span = 2 * BATCH as i64 + 1;
    let lam = lambda();
    let mut out = BTreeSet::new();
    for t in 0..THREADS {
        for it in 0..ITERS {
            let center =
                base + stride * Scalar::from(t as u64) + Scalar::from((it as i64 * span) as u64);
            for j in -(BATCH as i64)..=(BATCH as i64) {
                let mut k = if j >= 0 {
                    center + Scalar::from(j as u64)
                } else {
                    center - Scalar::from((-j) as u64)
                };
                for _ in 0..3 {
                    let key = FoundKey::from_scalar(&k);
                    if pattern.matches_x(&key.public) {
                        out.insert(key.secret);
                    }
                    k *= lam;
                }
            }
        }
    }
    out
}

fn run(pattern: Pattern) {
    run_with(pattern.clone(), false);
    run_with(pattern, true);
}

fn run_with(pattern: Pattern, low_memory: bool) {
    let config = MinerConfig {
        threads: THREADS,
        batch: BATCH,
        low_memory,
    };
    let mut miner = match pollster::block_on(Miner::new(pattern.clone(), config)) {
        Ok(m) => m,
        Err(MinerError::NoAdapter(e)) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let base = Scalar::from(0x1234_5678_9abc_def0u64) * Scalar::from(0xfeed_beefu64);
    miner.set_base(base);
    let out = pollster::block_on(miner.step(ITERS)).unwrap();
    assert_eq!(out.rejected, 0, "GPU reported keys that do not match");
    assert!(!out.overflowed);
    let got: BTreeSet<[u8; 32]> = out.found.iter().map(|k| k.secret).collect();
    let want = expected(base, &pattern);
    assert!(!want.is_empty(), "test pattern too strict");
    assert_eq!(
        got,
        want,
        "GPU and CPU disagree for {} (low_memory={low_memory})",
        pattern.describe()
    );
}

#[test]
fn npub_prefix() {
    run(Pattern::new(KeyFormat::Npub, Some("q"), None, None).unwrap());
}

#[test]
fn npub_suffix_uses_checksum() {
    run(Pattern::new(KeyFormat::Npub, None, Some("7"), None).unwrap());
}

#[test]
fn npub_contains() {
    run(Pattern::new(KeyFormat::Npub, None, None, Some("xy")).unwrap());
}

#[test]
fn hex_prefix_and_suffix() {
    run(Pattern::new(KeyFormat::Hex, Some("a"), Some("0"), None).unwrap());
}

#[test]
fn diagnostics_pass() {
    for low_memory in [false, true] {
        let steps = pollster::block_on(vanity_core::run_diagnostics(low_memory, |_| {}));
        if let Some(Err(e)) = steps.first().map(|s| s.result.clone())
            && e.contains("no WebGPU adapter")
        {
            eprintln!("skipping GPU test: {e}");
            return;
        }
        for s in &steps {
            assert!(s.result.is_ok(), "{}: {:?}", s.name, s.result);
        }
        assert_eq!(steps.len(), 8);
    }
}
