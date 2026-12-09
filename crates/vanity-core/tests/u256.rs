//! Checks shaders/u256.wgsl against num-bigint on edge values and random numbers.
//!
//! A failure prints the first wrong case with every number most significant word first.
//! For add/sub the leftmost word is the carry/borrow; for mul_wide each limb's product
//! is shown as `hi_lo`, from limb 7 down to limb 0.

mod common;

use common::{P, U256, big, check, limbs, pairs};
use num_bigint::BigUint;

const KERNELS: &str = include_str!("shaders/u256_test.wgsl");

#[test]
fn mul_wide() {
    let (a, b) = cases();
    let Some(got) = run("test_mul_wide", &a, &b, 16) else {
        return;
    };
    let expected: Vec<u32> = a
        .iter()
        .zip(&b)
        .flat_map(|(x, y)| x.iter().zip(y))
        .flat_map(|(&x, &y)| {
            let product = u64::from(x) * u64::from(y);
            [product as u32, (product >> 32) as u32]
        })
        .collect();
    check("mul_wide", &a, &b, &got, &expected, 16);
}

#[test]
fn add() {
    let (a, b) = cases();
    let Some(got) = run("test_add", &a, &b, 9) else {
        return;
    };
    // The 257-bit sum: 8 limbs, then the carry.
    let expected: Vec<u32> = a
        .iter()
        .zip(&b)
        .flat_map(|(x, y)| limbs::<9>(&(big(x) + big(y))))
        .collect();
    check("add", &a, &b, &got, &expected, 9);
}

#[test]
fn sub() {
    let (a, b) = cases();
    let Some(got) = run("test_sub", &a, &b, 9) else {
        return;
    };
    let two_256 = BigUint::from(1u8) << 256;
    let expected: Vec<u32> = a
        .iter()
        .zip(&b)
        .flat_map(|(x, y)| {
            let (x, y) = (big(x), big(y));
            let (difference, borrow) = if x >= y {
                (x - y, 0)
            } else {
                (x + &two_256 - y, 1)
            };
            let mut words = limbs::<9>(&difference);
            words[8] = borrow;
            words
        })
        .collect();
    check("sub", &a, &b, &got, &expected, 9);
}

#[test]
fn mul() {
    let (a, b) = cases();
    let Some(got) = run("test_mul", &a, &b, 16) else {
        return;
    };
    let expected: Vec<u32> = a
        .iter()
        .zip(&b)
        .flat_map(|(x, y)| limbs::<16>(&(big(x) * big(y))))
        .collect();
    check("mul", &a, &b, &got, &expected, 16);
}

/// Runs `entry_point` on every pair (a[i], b[i]); `None` when there is no GPU.
fn run(entry_point: &str, a: &[U256], b: &[U256], words_per_case: usize) -> Option<Vec<u32>> {
    let source = [vanity_core::shader::U256, KERNELS].join("\n");
    common::run_pairs(&source, entry_point, a, b, words_per_case)
}

/// Every pair of edge values, then random pairs.
fn cases() -> (Vec<U256>, Vec<U256>) {
    pairs(&edge_values(), |rng| rng.u256())
}

fn edge_values() -> Vec<U256> {
    let low = |limb0| [limb0, 0, 0, 0, 0, 0, 0, 0];
    let mut top_bit = [0; 8];
    top_bit[7] = 0x8000_0000;
    let mut all_but_limb0 = [u32::MAX; 8];
    all_but_limb0[0] = 0;
    vec![
        [0; 8],
        low(1),
        low(2),
        low(0xffff),
        low(0x1_0000),
        low(u32::MAX),
        [0, 1, 0, 0, 0, 0, 0, 0],
        top_bit,
        all_but_limb0,
        [u32::MAX; 8],
        P,
        [0xaaaa_aaaa; 8],
        [0x5555_5555; 8],
        [0xffff_0000; 8],
        [0x0000_ffff; 8],
    ]
}
