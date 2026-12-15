//! Checks the WGSL that `vanity_core::matcher` generates against `vanity_core::pattern`, the CPU
//! matcher, and its checksum against the npub encoder (`vanity_core::nip19`).
//!
//! The cases are random 256-bit numbers (encoding does not care whether x belongs to a point),
//! and the CPU side looks at their npubs. Every scenario is one set of patterns run over all
//! the cases.

mod common;

use std::sync::LazyLock;

use common::{SplitMix64, U256, be_bytes, check_with, hex};
use vanity_core::matcher;
use vanity_core::nip19::{self, ALPHABET, NPUB_PREFIX};
use vanity_core::pattern::{NPUB_CHARS, Patterns};
use vanity_core::shader;

const KERNELS: &str = include_str!("shaders/pattern_test.wgsl");
const CHECKSUM_KERNEL: &str = include_str!("shaders/checksum_test.wgsl");
const NO_MATCH: u32 = u32::MAX;

/// How far below the case's top word test_may_match's bit 2 range starts, which leaves the top
/// word far from both ends of the range.
const WIDE_BELOW: u32 = 150000;

/// The width of test_may_match's bit 2 range: that of fe_beta_top_words's wider one.
static WIDE_WIDTH: LazyLock<u32> = LazyLock::new(|| {
    let plan = fieldgen::beta_top(&fieldgen::sub2_bounds(&fieldgen::limb_bounds()));
    u32::try_from(plan.widths.into_iter().max().unwrap()).unwrap()
});

/// npub_checksum of every case agrees with the last 6 characters of its npub.
#[test]
fn checksum() {
    let xs = xs();
    // A contains that reaches the checksum needs all of it, so the matcher brings
    // npub_checksum along.
    let patterns = Patterns::new(vec!["contains:qq".parse().unwrap()]).unwrap();
    let Some(got) = run(&xs, &patterns, "test_npub_checksum") else {
        return;
    };
    let expected: Vec<u32> = xs
        .iter()
        .map(|x| {
            nip19::npub(&be_bytes(x)).as_bytes()[NPUB_PREFIX.len() + 52..]
                .iter()
                .fold(0, |acc, &c| {
                    (acc << 5) | ALPHABET.iter().position(|&a| a == c).unwrap() as u32
                })
        })
        .collect();
    check_with("npub_checksum", &got, &expected, 1, |i, expected, got| {
        format!(
            "  x        = {}\n  expected = {:#010x}\n  got      = {:#010x}",
            hex(&xs[i]),
            expected[0],
            got[0]
        )
    });
}

/// Patterns with a single condition, so a failure points at `condition_matches`.
#[test]
fn conditions() {
    let cases = cases();
    let c = |i: usize| cases[i].1.as_str();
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
        // Over the padding of the 52nd character: x can only go there as q or s.
        "contains:x".to_string(),
        "contains:s".to_string(),
        format!("suffix:{}", &c(9)[44..]),
        // Longer than 6 characters, so x's part is checked before the checksum.
        format!("suffix:{}", &c(10)[49..]),
        // Contains of 7 or more characters: no place is all checksum, so every place is ruled
        // out with one comparison first. In x, across into the checksum, and at both ends.
        format!("contains:{}", &c(11)[10..19]),
        format!("contains:{}", &c(12)[45..53]),
        format!("contains:{}", &c(13)[..7]),
        format!("contains:{}", &c(14)[51..]),
    ];
    for scenario in scenarios {
        check_scenario(&cases, &[scenario]);
    }
}

#[test]
fn contains_payload_or_checksum() {
    let cases = cases();
    for start in [0, 17, 45, 52] {
        let text = cases
            .iter()
            .map(|(_, chars)| &chars[start..start + 6])
            .find(|s| !s.contains('q') && !s.contains('s'))
            .unwrap();
        let group = format!("contains:{text}");
        let p = patterns(std::slice::from_ref(&group));
        let source = matcher::wgsl(&p);
        assert!(!source.contains("fn npub_checksum("));
        check_scenario(&cases, std::slice::from_ref(&group));
        check_scenario(
            &cases,
            &[format!("prefix:q,{group}"), "contains:qq".to_owned()],
        );
    }
    for group in ["contains:hell0", "contains:xsmagur0", "contains:ssssss"] {
        assert!(matcher::wgsl(&patterns(&[group])).contains("fn npub_checksum("));
    }
}

/// may_match lets a key through only when one of the ranges test_may_match gives it holds the
/// top word of a group's prefix, for prefixes long enough to fill the top word: also when
/// every group has one, when a group also has a condition the top word cannot tell, and on a
/// range as wide as fe_beta_top_words's. (That it lets every matching key through is checked
/// by every scenario.)
#[test]
fn may_match_rules_out() {
    let cases = cases();
    let xs: Vec<U256> = cases.iter().map(|(x, _)| *x).collect();
    let c = |i: usize| &cases[i].1[..];
    for groups in [
        vec![format!("prefix:{}", &c(0)[..7])],
        vec![
            format!("prefix:{}", &c(1)[..10]),
            format!("prefix:{},suffix:qq", &c(2)[..7]),
        ],
    ] {
        let patterns = patterns(&groups);
        let Some(got) = run(&xs, &patterns, "test_may_match") else {
            return;
        };
        let passed: Vec<usize> = (0..xs.len()).filter(|&i| got[i] & 7 != 0).collect();
        let tops: Vec<u32> = groups
            .iter()
            .map(|group| {
                let prefix = group.split(',').find_map(|c| c.strip_prefix("prefix:"));
                top_word_of(prefix.unwrap())
            })
            .collect();
        // Only bit 2's range: it holds those of bits 0 and 1.
        let reached: Vec<usize> = (0..xs.len())
            .filter(|&i| {
                let lo = xs[i][7].wrapping_sub(WIDE_BELOW);
                tops.iter().any(|&top| top.wrapping_sub(lo) <= *WIDE_WIDTH)
            })
            .collect();
        assert_eq!(
            passed, reached,
            "cases may_match with {patterns} lets through"
        );
    }
}

/// The top word of every x whose npub starts with `chars`, which must fix all 32 bits of it.
fn top_word_of(chars: &str) -> u32 {
    assert!(chars.len() >= 7);
    let bits = chars.bytes().take(7).fold(0u64, |acc, c| {
        (acc << 5) | ALPHABET.iter().position(|&a| a == c).unwrap() as u64
    });
    (bits >> 3) as u32
}

/// Several groups and several conditions per group.
#[test]
fn groups() {
    let cases = cases();
    let c = |i: usize| cases[i].1.as_str();
    check_scenario(&cases, &["prefix:q,suffix:p", "contains:zz", "prefix:p"]);
    check_scenario(&cases, &["contains:qq,contains:pp", "contains:qq"]);
    check_scenario(&cases, &["suffix:q,prefix:q,contains:z"]);
    check_scenario(
        &cases,
        &[
            format!("contains:{},prefix:{}", &c(15)[20..28], &c(15)[..1]),
            format!("contains:{}", &c(16)[30..38]),
        ],
    );
    check_scenario(
        &cases,
        &[
            "contains:x".to_string(),
            format!("prefix:{},suffix:{}", &c(8)[..2], &c(8)[56..]),
        ],
    );
}

fn patterns(groups: &[impl AsRef<str>]) -> Patterns {
    let groups = groups
        .iter()
        .map(|g| {
            let g = g.as_ref();
            g.parse().unwrap_or_else(|e| panic!("{g}: {e:?}"))
        })
        .collect();
    Patterns::new(groups).unwrap()
}

/// Runs matching_group over the cases and compares with the CPU, checks that first_tests and
/// matching_group_after give the same, and that may_match lets every matching case through.
fn check_scenario(cases: &[(U256, String)], groups: &[impl AsRef<str>]) {
    let patterns = patterns(groups);
    let xs: Vec<U256> = cases.iter().map(|(x, _)| *x).collect();
    let Some(got) = run(&xs, &patterns, "test_matching_group") else {
        return;
    };
    let split = run(&xs, &patterns, "test_matching_group_split").unwrap();
    assert_eq!(
        split, got,
        "first_tests and matching_group_after with {patterns} differ from matching_group"
    );
    let may = run(&xs, &patterns, "test_may_match").unwrap();
    for (i, (&group, &bits)) in got.iter().zip(&may).enumerate() {
        assert!(
            group == NO_MATCH || bits == 15,
            "may_match with {patterns} rules out {NPUB_PREFIX}{} (bits {bits})",
            cases[i].1
        );
    }
    let expected: Vec<u32> = cases
        .iter()
        .map(|(_, chars)| {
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
                cases[i].1,
                group(expected[0]),
                group(got[0]),
            )
        },
    );
}

fn run(xs: &[U256], patterns: &Patterns, entry_point: &str) -> Option<Vec<u32>> {
    let gpu = common::gpu()?;
    let matcher = matcher::wgsl(patterns);
    let checksum_kernel = if entry_point == "test_npub_checksum" {
        CHECKSUM_KERNEL
    } else {
        ""
    };
    let wide_range = format!(
        "const WIDE_BELOW = {WIDE_BELOW}u;\nconst WIDE_WIDTH = {}u;",
        *WIDE_WIDTH
    );
    let source = [
        shader::U256,
        shader::FIELD,
        &matcher,
        &wide_range,
        KERNELS,
        checksum_kernel,
    ]
    .join("\n");
    // Binding 1 belongs to the search kernel; it only needs some buffer here.
    let unused = [0u32; 4];
    Some(common::run(
        gpu,
        &source,
        entry_point,
        &[xs.as_flattened(), &unused, &matcher::checksum_table()],
        xs.len(),
        xs.len() as u32,
    ))
}

/// 2000 random numbers, after a few edge cases.
fn xs() -> Vec<U256> {
    let mut top_bit = [0; 8];
    top_bit[7] = 0x8000_0000;
    let mut xs: Vec<U256> = vec![[0; 8], [1, 0, 0, 0, 0, 0, 0, 0], top_bit, [u32::MAX; 8]];
    let mut rng = SplitMix64(0x9a77);
    xs.extend((0..2000).map(|_| rng.u256()));
    xs
}

/// The numbers of [`xs`] with the characters after `npub1` of each.
fn cases() -> Vec<(U256, String)> {
    xs().into_iter()
        .map(|x| {
            let chars = nip19::npub(&be_bytes(&x))[NPUB_PREFIX.len()..].to_string();
            assert_eq!(chars.len(), NPUB_CHARS);
            (x, chars)
        })
        .collect()
}
