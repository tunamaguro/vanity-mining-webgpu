//! Checks shaders/pattern.wgsl against `vanity_core::pattern`, the CPU matcher.
//!
//! The cases are the npubs of random 256-bit numbers. The kernel gets their characters ready
//! made, so these tests do not depend on shaders/npub.wgsl. Every scenario is one set of
//! patterns run over all the cases.

mod common;

use common::{SplitMix64, U256, be_bytes, check_with};
use vanity_core::nip19::{self, ALPHABET, NPUB_PREFIX};
use vanity_core::pattern::{NPUB_CHARS, Patterns};
use vanity_core::shader;

const KERNELS: &str = include_str!("shaders/pattern_test.wgsl");
const NO_MATCH: u32 = u32::MAX;

/// Patterns with a single condition, so a failure points at `condition_matches`.
#[test]
fn conditions() {
    let cases = cases();
    let c = |i: usize| cases[i].as_str();
    let scenarios = [
        "prefix:q".to_string(),
        "suffix:q".to_string(),
        "contains:qq".to_string(),
        "prefix:npub1p".to_string(),
        format!("prefix:{}", &c(0)[..3]),
        // Only the checksum.
        format!("suffix:{}", &c(1)[55..]),
        // Across the end of the data and the start of the checksum.
        format!("contains:{}", &c(2)[49..55]),
        // At the very start and the very end.
        format!("contains:{}", &c(3)[..4]),
        format!("contains:{}", &c(4)[54..]),
        // All 58 characters.
        format!("prefix:{}", c(5)),
        format!("suffix:{}", c(6)),
        format!("contains:{}", c(7)),
    ];
    for scenario in scenarios {
        check_scenario(&cases, &[scenario]);
    }
}

/// Several groups and several conditions per group.
#[test]
fn groups() {
    let cases = cases();
    let c = |i: usize| cases[i].as_str();
    check_scenario(&cases, &["prefix:q,suffix:p", "contains:zz", "prefix:p"]);
    check_scenario(&cases, &["contains:qq,contains:pp", "contains:qq"]);
    check_scenario(&cases, &["suffix:q,prefix:q,contains:z"]);
    check_scenario(
        &cases,
        &[
            "contains:x".to_string(),
            format!("prefix:{},suffix:{}", &c(8)[..2], &c(8)[56..]),
        ],
    );
}

fn check_scenario(cases: &[String], groups: &[impl AsRef<str>]) {
    let groups = groups
        .iter()
        .map(|g| {
            let g = g.as_ref();
            g.parse().unwrap_or_else(|e| panic!("{g}: {e:?}"))
        })
        .collect();
    let patterns = Patterns::new(groups).unwrap();
    let Some(got) = run(cases, &patterns) else {
        return;
    };
    let expected: Vec<u32> = cases
        .iter()
        .map(|chars| {
            let npub = format!("{NPUB_PREFIX}{chars}");
            patterns
                .matching_group(&npub)
                .map_or(NO_MATCH, |g| g as u32)
        })
        .collect();
    let group = |g: u32| match g {
        NO_MATCH => "no match".to_string(),
        g => format!("group {g}"),
    };
    check_with(
        &format!("matching_group with {patterns}"),
        &got,
        &expected,
        1,
        |i, expected, got| {
            format!(
                "  npub     = {NPUB_PREFIX}{}\n  expected = {}\n  got      = {}",
                cases[i],
                group(expected[0]),
                group(got[0]),
            )
        },
    );
}

fn run(cases: &[String], patterns: &Patterns) -> Option<Vec<u32>> {
    let gpu = common::gpu()?;
    let source = [shader::U256, shader::NPUB, shader::PATTERN, KERNELS].join("\n");
    let chars: Vec<u32> = cases
        .iter()
        .flat_map(|chars| {
            chars
                .bytes()
                .map(|c| ALPHABET.iter().position(|&a| a == c).unwrap() as u32)
        })
        .collect();
    // Binding 1 belongs to the search kernel; it only needs some buffer here.
    let unused = [0u32; 4];
    Some(common::run(
        gpu,
        &source,
        "test_matching_group",
        &[&chars, &unused, &patterns.to_gpu_words()],
        cases.len(),
        cases.len() as u32,
    ))
}

/// The characters after `npub1` of 2000 random numbers.
fn cases() -> Vec<String> {
    let mut rng = SplitMix64(0x9a77);
    (0..2000)
        .map(|_| {
            let x: U256 = rng.u256();
            let chars = nip19::npub(&be_bytes(&x))[NPUB_PREFIX.len()..].to_string();
            assert_eq!(chars.len(), NPUB_CHARS);
            chars
        })
        .collect()
}
