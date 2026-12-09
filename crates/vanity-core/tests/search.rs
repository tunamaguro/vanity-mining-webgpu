//! Checks `vanity_core::search` (shaders/search.wgsl) against k256 and the CPU matcher.
//!
//! Lane i's key after t steps is k + i·2^64 + t (mod n). The tests work that out with plain
//! integers, let k256 turn it into a public key, and compare with what the GPU did.

mod common;

use common::{PointWords, be_bytes, check_points, limbs, order, point, point_words, scalar};
use k256::ProjectivePoint;
use num_bigint::BigUint;
use vanity_core::nip19::{self, ALPHABET};
use vanity_core::pattern::Patterns;
use vanity_core::search::{Batch, HIT_CAPACITY, Search};

/// Not a multiple of the workgroup size, so the last workgroup has threads without a lane.
const THREADS: u32 = 100;

#[test]
fn walk() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    for base in bases() {
        let mut search = new_search(gpu, &patterns(&["prefix:q"]), &base);
        check_lanes(&search, &base);
        for steps in [0, 1, 7, 24] {
            advance(&mut search, steps);
            check_lanes(&search, &base);
        }
    }
}

/// Every matching key is reported, with the right position, group and keys, across dispatches.
#[test]
fn hits() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    // Easy enough that 100 lanes × 16 keys give dozens of matches for every group.
    let patterns = patterns(&["prefix:q", "suffix:p,contains:z", "contains:x9"]);
    let base = &bases()[0];
    let mut search = new_search(gpu, &patterns, base);
    let mut found = Vec::new();
    for steps in [5, 11] {
        let batch = advance(&mut search, steps);
        assert_eq!(batch.dropped, 0, "no dispatch should overflow here");
        found.extend(batch.found);
    }

    let mut expected = Vec::new();
    for lane in 0..THREADS {
        for step in 0..search.position() {
            let npub = nip19::npub(&x_bytes(&lane_key(base, lane, step)));
            if let Some(group) = patterns.matching_group(&npub) {
                expected.push((lane, step, group));
            }
        }
    }
    let mut got: Vec<(u32, u64, usize)> = found.iter().map(|f| (f.lane, f.step, f.group)).collect();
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
            "hits: expected {} matches, got {}\n  \
             missing (lane, step, group): {missing:?}\n  \
             extra   (lane, step, group): {extra:?}",
            expected.len(),
            got.len(),
        );
    }
    assert!(
        expected.len() > 50,
        "the patterns should match more often than this"
    );

    for f in &found {
        let key = lane_key(base, f.lane, f.step);
        assert_eq!(f.secret_key, be_bytes(&limbs(&key)), "secret key of {f:?}");
        assert_eq!(f.public_key, x_bytes(&key), "public key of {f:?}");
    }
}

/// More matches than fit in one dispatch: the rest are counted, and what fits is still right.
#[test]
fn too_many_hits() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    // One group per possible first character, so every key matches.
    let groups: Vec<String> = ALPHABET
        .iter()
        .map(|&c| format!("prefix:{}", c as char))
        .collect();
    let groups: Vec<&str> = groups.iter().map(String::as_str).collect();
    let mut search = new_search(gpu, &patterns(&groups), &bases()[0]);

    let steps = 24;
    let batch = advance(&mut search, steps);
    assert_eq!(batch.found.len() as u32, HIT_CAPACITY);
    assert_eq!(batch.dropped, THREADS * steps - HIT_CAPACITY);
    for f in &batch.found {
        let first = f.npub().as_bytes()[nip19::NPUB_PREFIX.len()];
        assert_eq!(ALPHABET[f.group], first, "group of {f:?}");
    }
}

/// restart puts every lane at the start of the new base, and reseed picks a new random base.
#[test]
fn restart() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    let [first, second] = bases();
    let mut search = new_search(gpu, &patterns(&["prefix:q"]), &first);
    advance(&mut search, 3);
    search.restart(scalar(&second));
    assert_eq!(search.position(), 0);
    check_lanes(&search, &second);
    advance(&mut search, 2);
    check_lanes(&search, &second);

    let before = search.secret_key(0, 0);
    search.reseed();
    assert_ne!(search.secret_key(0, 0), before, "reseed kept the base");
}

#[test]
fn random_base() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    let new = || {
        pollster::block_on(Search::random(gpu, patterns(&["prefix:q"]), THREADS))
            .unwrap_or_else(|e| panic!("{e:?}"))
    };
    let (a, b) = (new(), new());
    assert_ne!(
        a.secret_key(0, 0),
        b.secret_key(0, 0),
        "two random searches share a base"
    );

    // The start points come from the CPU, so this holds even before the kernel walks.
    let got = pollster::block_on(a.read_points()).unwrap_or_else(|e| panic!("{e:?}"));
    for (lane, got) in (0..THREADS).zip(&got) {
        let expected = point_words(&ProjectivePoint::mul_by_generator(&a.secret_key(lane, 0)));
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

fn new_search(gpu: &vanity_core::gpu::Gpu, patterns: &Patterns, base: &BigUint) -> Search {
    pollster::block_on(Search::new(gpu, patterns.clone(), scalar(base), THREADS))
        .unwrap_or_else(|e| panic!("{e:?}"))
}

fn advance(search: &mut Search, steps: u32) -> Batch {
    pollster::block_on(search.advance(steps)).unwrap_or_else(|e| panic!("{e:?}"))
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

/// Checks that every lane holds the public key of k + lane·2^64 + position.
fn check_lanes(search: &Search, base: &BigUint) {
    let position = search.position();
    let keys: Vec<BigUint> = (0..THREADS)
        .map(|lane| lane_key(base, lane, position))
        .collect();
    let expected: Vec<PointWords> = keys.iter().map(|k| point_words(&point(k))).collect();

    // secret_key is what turns a hit back into a key, so it must agree with the lanes.
    for (lane, expected) in (0..THREADS).zip(&expected) {
        let from_secret_key = point_words(&ProjectivePoint::mul_by_generator(
            &search.secret_key(lane, position),
        ));
        assert_eq!(
            from_secret_key, *expected,
            "secret_key({lane}, {position}) is not the lane's key"
        );
    }

    let got = pollster::block_on(search.read_points()).unwrap_or_else(|e| panic!("{e:?}"));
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
