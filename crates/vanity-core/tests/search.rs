//! Checks the key walk of `vanity_core::search` (shaders/search.wgsl) against k256.
//!
//! Lane i's key after t steps is k + i·2^64 + t (mod n). The tests work that out with plain
//! integers, let k256 turn it into a public key, and compare with the points on the GPU.

mod common;

use common::{PointWords, check_points, order, point, point_words, scalar};
use k256::ProjectivePoint;
use num_bigint::BigUint;
use vanity_core::search::Search;

/// Not a multiple of the workgroup size, so the last workgroup has threads without a lane.
const THREADS: u32 = 100;

#[test]
fn walk() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    for base in bases() {
        let mut search = pollster::block_on(Search::new(gpu, scalar(&base), THREADS))
            .unwrap_or_else(|e| panic!("{e:?}"));
        check_lanes(&search, &base);
        for steps in [0, 1, 7, 24] {
            search.advance(steps);
            check_lanes(&search, &base);
        }
    }
}

#[test]
fn random_base() {
    let Some(gpu) = common::gpu() else {
        return;
    };
    let new =
        || pollster::block_on(Search::random(gpu, THREADS)).unwrap_or_else(|e| panic!("{e:?}"));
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

/// Checks that every lane holds the public key of k + lane·2^64 + position.
fn check_lanes(search: &Search, base: &BigUint) {
    let position = search.position();
    let keys: Vec<BigUint> = (0..THREADS)
        .map(|lane| (base + (BigUint::from(lane) << 64) + position) % order())
        .collect();
    let expected: Vec<PointWords> = keys.iter().map(|k| point_words(&point(k))).collect();

    // secret_key is what will turn a hit back into a key, so it must agree with the lanes.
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
