//! Checks shaders/field.wgsl (with the generated field_mul.wgsl) against num-bigint mod p.
//!
//! Inputs are reduced field elements (edge values and random ones). A failure prints the first
//! wrong case most significant word first; `b` is unused by `fe_sqr` and `fe_inv`.

mod common;

use common::{P, U256, big, check, limbs, pairs};
use num_bigint::BigUint;
use vanity_core::shader;

const KERNELS: &str = include_str!("shaders/field_test.wgsl");

#[test]
fn fe_add() {
    check_field("fe_add", |x, y, p| (x + y) % p);
}

#[test]
fn fe_sub() {
    check_field("fe_sub", |x, y, p| (x + p - y) % p);
}

#[test]
fn fe_mul() {
    check_field("fe_mul", |x, y, p| (x * y) % p);
}

#[test]
fn fe_sqr() {
    check_field("fe_sqr", |x, _, p| (x * x) % p);
}

#[test]
fn fe_inv() {
    // 0^(p-2) is 0, which is what the shader returns for 0 as well.
    check_field("fe_inv", |x, _, p| x.modpow(&(p - 2u8), p));
}

/// Runs `test_<name>` on field elements and compares with `reference(a, b, p)`.
fn check_field(name: &str, reference: impl Fn(&BigUint, &BigUint, &BigUint) -> BigUint) {
    let p = big(&P);
    let (a, b) = pairs(&field_edges(), |rng| limbs(&(big(&rng.u256()) % &p)));
    let Some(got) = run(&format!("test_{name}"), &a, &b) else {
        return;
    };
    let expected: Vec<u32> = a
        .iter()
        .zip(&b)
        .flat_map(|(x, y)| limbs::<8>(&reference(&big(x), &big(y), &p)))
        .collect();
    check(name, &a, &b, &got, &expected, 8);
}

fn run(entry_point: &str, a: &[U256], b: &[U256]) -> Option<Vec<u32>> {
    let source = [shader::U256, shader::FIELD, KERNELS].join("\n");
    common::run_pairs(&source, entry_point, a, b, 8)
}

/// Reduced values that tend to hit carries, borrows and the reduction's corner cases.
fn field_edges() -> Vec<U256> {
    let p = big(&P);
    let one = BigUint::from(1u8);
    let pow2 = |n: u32| BigUint::from(1u8) << n;
    let values = [
        BigUint::ZERO,
        one.clone(),
        BigUint::from(2u8),
        BigUint::from(3u8),
        pow2(32) - 1u8,
        pow2(32),
        // 2^256 mod p
        pow2(32) + 977u16,
        pow2(64) - 1u8,
        pow2(255),
        (&p - 1u8) / 2u8,
        (&p + 1u8) / 2u8,
        &p - pow2(32) - 977u16,
        &p - 2u8,
        &p - 1u8,
        // Around the 13-bit limbs of field_mul.wgsl: one full limb, the start of the top
        // limb (bit 247), and a full top limb.
        pow2(13) - 1u8,
        pow2(247) - 1u8,
        pow2(247),
        pow2(256) - pow2(247),
    ];
    let mut edges: Vec<U256> = values.iter().map(limbs).collect();
    edges.extend([[0xaaaa_aaaa; 8], [0x5555_5555; 8], [0xffff_0000; 8]]);
    edges
}
