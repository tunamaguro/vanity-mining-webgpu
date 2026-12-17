//! Checks `vanity_core::search` (shaders/search.wgsl) against k256 and the CPU matcher.
//!
//! Lane i's key after t steps is k + i·2^64 + t (mod n). The tests work that out with plain
//! integers, let k256 turn it into a public key, and compare with what the GPU did.

mod common;

use common::{PointWords, be_bytes, check_points, limbs, order, point, point_words, scalar};
use k256::ProjectivePoint;
use num_bigint::BigUint;
use vanity_core::nip19::{self, ALPHABET};
use vanity_core::pattern::{NPUB_CHARS, Patterns};
use vanity_core::search::{Batch, DEFAULT_BATCH, HIT_CAPACITY, Search};

/// Not a multiple of the workgroup size, so the last workgroup has threads without a lane.
const THREADS: u32 = 100;

/// Batch sizes the tests try: one key per inversion, an odd one, and the default.
const BATCHES: [u32; 3] = [1, 5, DEFAULT_BATCH];

#[test]
fn walk() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    for batch in BATCHES {
        for base in bases() {
            let mut search = new_search(gpu, &patterns(&["prefix:q"]), &base, batch);
            check_lanes(&search, &base);
            for rounds in [0, 1, 3, 2] {
                advance(&mut search, rounds);
                assert_eq!(search.position() % u64::from(2 * batch - 1), 0);
                assert_eq!(search.keys_per_round(), 3 * (2 * batch - 1));
                check_lanes(&search, &base);
            }
        }
    }
}

/// Every matching key is reported, with the right position, group and keys, across dispatches.
/// The first patterns say nothing about the top word, so every key goes to the matcher; with
/// prefixes alone, the kernel rules keys out from the top words first (fe_top_word and
/// fe_beta_top_words).
#[test]
fn hits() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    // Easy enough that 100 lanes give dozens of matches, and few enough that one dispatch
    // never has more than HIT_CAPACITY.
    let groups: [&[&str]; 2] = [
        &["prefix:q", "suffix:p,contains:z", "contains:x9"],
        &["prefix:q", "prefix:7z"],
    ];
    for groups in groups {
        for (batch, rounds) in [(1, [5, 11]), (5, [1, 2]), (DEFAULT_BATCH, [1, 0])] {
            check_hits(gpu, groups, batch, rounds, 51);
        }
    }
}

fn npub_at(lane: u32, step: u64, power: u32) -> String {
    let base = &bases()[0];
    let key = (0..power).fold(lane_key(base, lane, step), |key, _| {
        key * lambda() % order()
    });
    nip19::npub(&x_bytes(&key))
}

/// The full GPU matcher (check.wgsl) reports rare matches under all three powers: a contains
/// across word boundaries, and matches on both sides of a dispatch boundary, the later one in
/// the partial workgroup.
#[test]
fn gpu_matcher_reports_every_power_across_boundaries() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    let batch = 5;
    let keys_per_round = u64::from(2 * batch - 1);
    let last_step_of_first_dispatch = keys_per_round - 1;
    let first_step_of_second_dispatch = keys_per_round;
    let last_lane_of_first_workgroup = common::WORKGROUP_SIZE - 1;
    let last_lane = THREADS - 1;

    let first = npub_at(0, 0, 0);
    let before = npub_at(last_lane_of_first_workgroup, last_step_of_first_dispatch, 1);
    let after = npub_at(last_lane, first_step_of_second_dispatch, 2);
    let across_32_bit_words = nip19::NPUB_PREFIX.len() + 5..nip19::NPUB_PREFIX.len() + 13;
    let contains = format!("contains:{}", &first[across_32_bit_words]);
    let suffix = format!("suffix:{}", &before[before.len() - 6..]);
    let tail = format!("contains:{}", &after[after.len() - 8..]);
    let groups = [&contains[..], &suffix, &tail];

    let patterns = patterns(&groups);
    assert!(!vanity_core::matcher::reports_candidates(&patterns));
    assert!(!vanity_core::matcher::queues_checks(&patterns));
    check_hits(gpu, &groups, batch, [1, 1], groups.len());
}

/// Suffixes of 8 or more characters: the kernel rules keys out from x's low bits before the
/// multiplication by BETA (fe_suffix_fracs), with each number of low bits it has, on keys under
/// each power (a, b and c). Taken from keys in the range, so that they match.
#[test]
fn long_suffixes() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    let (a, b, c) = (npub_at(3, 2, 0), npub_at(57, 4, 1), npub_at(99, 7, 2));
    let tail = |npub: &str, chars: usize| format!("suffix:{}", &npub[npub.len() - chars..]);
    for (groups, bits) in [
        (vec![tail(&a, 9)], 11),
        (vec![tail(&b, 10), tail(&c, 8)], 6),
        (vec![tail(&c, 12), tail(&a, 11), tail(&b, 9)], 11),
        (vec![tail(&c, 10)], 16),
    ] {
        let groups: Vec<&str> = groups.iter().map(String::as_str).collect();
        let wgsl = vanity_core::matcher::wgsl(&patterns(&groups));
        assert!(
            wgsl.contains(&format!("fe_suffix_fracs_{bits}(")),
            "{groups:?} should use the low {bits} bits"
        );
        check_hits(gpu, &groups, 5, [1, 1], groups.len());
    }
}

/// The endomorphism's λ: λ k G has x = BETA times that of k G.
fn lambda() -> BigUint {
    BigUint::parse_bytes(
        b"5363ad4cc05c30e0a5261c028812645a122e22ea20816678df02967c1b23bd72",
        16,
    )
    .unwrap()
}

/// Every key of `rounds` dispatches with this batch size is checked against the CPU matcher,
/// which finds at least `min_matches`.
fn check_hits(
    gpu: &vanity_core::gpu::Gpu,
    groups: &[&str],
    batch_size: u32,
    rounds: [u32; 2],
    min_matches: usize,
) {
    let patterns = patterns(groups);
    let base = &bases()[0];
    let mut search = new_search(gpu, &patterns, base, batch_size);
    let mut found = Vec::new();
    for rounds in rounds {
        let batch = advance(&mut search, rounds);
        assert_eq!(batch.dropped, 0, "no dispatch should overflow here");
        check_lanes(&search, base);
        found.extend(batch.found);
    }

    // Every point is three keys: λ^0, λ^1 and λ^2 times the lane's key.
    let lambda = lambda();
    let mut expected = Vec::new();
    for lane in 0..THREADS {
        for step in 0..search.position() {
            let mut key = lane_key(base, lane, step);
            for power in 0..3u8 {
                let npub = nip19::npub(&x_bytes(&key));
                if let Some(group) = patterns.matching_group(&npub) {
                    expected.push((lane, step, power, group));
                }
                key = key * &lambda % order();
            }
        }
    }
    let mut got: Vec<(u32, u64, u8, usize)> = found
        .iter()
        .map(|f| (f.lane, f.step, f.power, f.group))
        .collect();
    got.sort();
    if got != expected {
        let missing: Vec<_> = expected
            .iter()
            .filter(|e| !got.contains(e))
            .take(10)
            .collect();
        let extra: Vec<_> = got
            .iter()
            .filter(|g| !expected.contains(g))
            .take(10)
            .collect();
        panic!(
            "hits for {groups:?} with batch {batch_size}: expected {} matches, got {}\n  \
             missing (lane, step, power, group): {missing:?}\n  \
             extra   (lane, step, power, group): {extra:?}",
            expected.len(),
            got.len(),
        );
    }
    assert!(
        expected.len() >= min_matches,
        "the patterns should match more often than this"
    );

    for f in &found {
        let mut key = lane_key(base, f.lane, f.step);
        for _ in 0..f.power {
            key = key * &lambda % order();
        }
        assert_eq!(f.secret_key, be_bytes(&limbs(&key)), "secret key of {f:?}");
        assert_eq!(f.public_key, x_bytes(&key), "public key of {f:?}");
    }
}

/// More matches than fit in one dispatch: the rest are counted, and what fits is still right.
/// One group per possible last character makes every key match, each with a hit of its own;
/// one per possible first character does too, but the kernel only reports candidates for
/// prefixes, one hit for the three keys of a point.
#[test]
fn too_many_hits() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    for (kind, place, keys_per_hit) in [("suffix", NPUB_CHARS - 1, 1), ("prefix", 0, 3)] {
        let groups: Vec<String> = ALPHABET
            .iter()
            .map(|&c| format!("{kind}:{}", c as char))
            .collect();
        let groups: Vec<&str> = groups.iter().map(String::as_str).collect();
        let mut search = new_search(gpu, &patterns(&groups), &bases()[0], 6);

        let rounds = 4;
        let batch = advance(&mut search, rounds);
        let keys = THREADS * rounds * search.keys_per_round();
        assert_eq!(
            batch.found.len() as u32,
            HIT_CAPACITY * keys_per_hit,
            "{kind}"
        );
        assert_eq!(batch.dropped, keys / keys_per_hit - HIT_CAPACITY, "{kind}");
        for f in &batch.found {
            let c = f.npub().as_bytes()[nip19::NPUB_PREFIX.len() + place];
            assert_eq!(ALPHABET[f.group], c, "group of {f:?}");
        }
    }
}

/// restart puts every lane at the start of the new base, and reseed picks a new random base.
#[test]
fn restart() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    let [first, second] = bases();
    let mut search = new_search(gpu, &patterns(&["prefix:q"]), &first, 3);
    advance(&mut search, 3);
    search.restart(scalar(&second));
    assert_eq!(search.position(), 0);
    check_lanes(&search, &second);
    advance(&mut search, 2);
    check_lanes(&search, &second);

    let before = search.secret_key(0, 0, 0);
    search.reseed();
    assert_ne!(search.secret_key(0, 0, 0), before, "reseed kept the base");
}

#[test]
fn random_base() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    let new = || {
        vanity_core::block_on(Search::random(gpu, patterns(&["prefix:q"]), THREADS))
            .unwrap_or_else(|e| panic!("{e:?}"))
    };
    let (a, b) = (new(), new());
    assert_ne!(
        a.secret_key(0, 0, 0),
        b.secret_key(0, 0, 0),
        "two random searches share a base"
    );

    // The start points come from the CPU, so this holds even before the kernel walks.
    let got = vanity_core::block_on(a.read_points()).unwrap_or_else(|e| panic!("{e:?}"));
    let half = u64::from(a.batch() - 1);
    for (lane, got) in (0..THREADS).zip(&got) {
        let expected = point_words(&ProjectivePoint::mul_by_generator(
            &a.secret_key(lane, half, 0),
        ));
        assert_eq!(
            *got, expected,
            "lane {lane} does not start at its secret key's point"
        );
    }
}

/// An arbitrary base, and one just below n so that later lanes wrap around past 0
/// (lane 64 starts at key 12345).
fn bases() -> [BigUint; 2] {
    let arbitrary = BigUint::parse_bytes(
        b"3b9f1c0e5d7a2468ace0f13579bdf02468ace13579bdf0e2d4c6b8a0f1e3d5c7",
        16,
    )
    .unwrap();
    let near_n = order() - (BigUint::from(1u8) << 70) + 12345u32;
    [arbitrary, near_n]
}

fn patterns(groups: &[&str]) -> Patterns {
    let groups = groups
        .iter()
        .map(|g| g.parse().unwrap_or_else(|e| panic!("{g}: {e:?}")))
        .collect();
    Patterns::new(groups).unwrap()
}

fn new_search(
    gpu: &vanity_core::gpu::Gpu,
    patterns: &Patterns,
    base: &BigUint,
    batch: u32,
) -> Search {
    vanity_core::block_on(Search::with_batch(
        gpu,
        patterns.clone(),
        scalar(base),
        THREADS,
        batch,
    ))
    .unwrap_or_else(|e| panic!("{e:?}"))
}

fn advance(search: &mut Search, rounds: u32) -> Batch {
    vanity_core::block_on(search.advance(rounds)).unwrap_or_else(|e| panic!("{e:?}"))
}

/// k + lane·2^64 + step (mod n).
fn lane_key(base: &BigUint, lane: u32, step: u64) -> BigUint {
    (base + (BigUint::from(lane) << 64) + step) % order()
}

/// The x-only public key of `key`.
fn x_bytes(key: &BigUint) -> [u8; 32] {
    let words = point_words(&point(key));
    be_bytes(words[..8].try_into().unwrap())
}

/// Checks that every lane holds the public key of its next centre, k + lane·2^64 + position +
/// batch − 1.
fn check_lanes(search: &Search, base: &BigUint) {
    let position = search.position() + u64::from(search.batch() - 1);
    let keys: Vec<BigUint> = (0..THREADS)
        .map(|lane| lane_key(base, lane, position))
        .collect();
    let expected: Vec<PointWords> = keys.iter().map(|k| point_words(&point(k))).collect();

    // secret_key is what turns a hit back into a key, so it must agree with the lanes.
    for (lane, expected) in (0..THREADS).zip(&expected) {
        let from_secret_key = point_words(&ProjectivePoint::mul_by_generator(
            &search.secret_key(lane, position, 0),
        ));
        assert_eq!(
            from_secret_key, *expected,
            "secret_key({lane}, {position}) is not the lane's key"
        );
    }

    let got = vanity_core::block_on(search.read_points()).unwrap_or_else(|e| panic!("{e:?}"));
    let inputs: Vec<String> = keys
        .iter()
        .enumerate()
        .map(|(lane, k)| format!("lane {lane} after {position} steps, key {k:#x}"))
        .collect();
    check_points(
        &format!("walk from {base:#x}"),
        got.as_flattened(),
        &expected,
        &inputs,
    );
}

// Batch 64: independent positive hits at the ends and across the dispatch boundary.
#[test]
fn batch64_known_hits() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    known_hits(gpu, 64);
}

// The same for the batches the square filter is measured at (VANITY_SQUARE_FILTER=on).
#[test]
fn batch96_128_known_hits() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    for batch in [96, 128] {
        known_hits(gpu, batch);
    }
}

fn known_hits(gpu: &vanity_core::gpu::Gpu, batch: u32) {
    let keys_per_round = u64::from(2 * batch - 1);
    let half = u64::from(batch - 1);
    for (kind, start, len) in [
        ("prefix", 5, 8),
        ("suffix", 57, 6),
        ("contains", 22, 8),
        ("contains", 55, 6),
        ("suffix", 55, 8),
    ] {
        let mut groups = Vec::new();
        for (lane, step, power) in [
            (0, 0, 0),
            (50, keys_per_round - 1, 1),
            (99, keys_per_round, 2),
            (97, 2 * keys_per_round - 1, 1),
            (1, half, 2),
            (67, keys_per_round + half, 0),
        ] {
            let npub = npub_at(lane, step, power);
            groups.push(format!("{kind}:{}", &npub[start..start + len]));
        }
        let refs: Vec<_> = groups.iter().map(String::as_str).collect();
        check_hits(gpu, &refs, batch, [1, 1], 6);
    }
    let search = new_search(gpu, &patterns(&["prefix:q"]), &bases()[0], batch);
    eprintln!("batch {batch}: square filter {}", search.square_filter());
    check_hits(gpu, &["prefix:q"], batch, [1, 1], 100);
}
