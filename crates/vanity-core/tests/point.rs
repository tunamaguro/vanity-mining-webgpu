//! Checks shaders/point.wgsl against k256.
//!
//! Every test point is a multiple k·G of the generator. The test picks the scalars, lets k256
//! compute the points and the expected results, and compares the GPU's answer word by word.
//! A failure prints the scalars behind the inputs and the coordinates most significant word
//! first.

mod common;

use common::{SplitMix64, U256, big, check_with, hex, limbs};
use k256::elliptic_curve::PrimeField;
use k256::elliptic_curve::sec1::ToSec1Point;
use k256::{FieldBytes, ProjectivePoint, Scalar};
use num_bigint::BigUint;
use vanity_core::shader;

const KERNELS: &str = include_str!("shaders/point_test.wgsl");

/// A point as the shader stores it: the limbs of x, then the limbs of y.
type Words = [u32; 16];

#[test]
fn generator() {
    let Some(got) = run("test_generator", 1, &[], &[]) else {
        return;
    };
    let expected = words(&ProjectivePoint::GENERATOR);
    check_points("generator", &got, &[expected], &["G from k256".to_string()]);
}

#[test]
fn point_add() {
    let n = order();
    let mut scalars: Vec<(BigUint, BigUint)> = Vec::new();
    for a in edge_scalars() {
        for b in edge_scalars() {
            // point_add needs p != q and p != -q.
            if a != b && (&a + &b) % &n != BigUint::ZERO {
                scalars.push((a.clone(), b));
            }
        }
    }
    let mut rng = SplitMix64(0xadd);
    for _ in 0..300 {
        scalars.push((random_scalar(&mut rng), random_scalar(&mut rng)));
    }

    let ps: Vec<Words> = scalars.iter().map(|(a, _)| words(&point(a))).collect();
    let qs: Vec<Words> = scalars.iter().map(|(_, b)| words(&point(b))).collect();
    let Some(got) = run("test_point_add", scalars.len(), &ps, &qs) else {
        return;
    };
    let expected: Vec<Words> = scalars
        .iter()
        .map(|(a, b)| words(&(point(a) + point(b))))
        .collect();
    let inputs: Vec<String> = scalars
        .iter()
        .map(|(a, b)| format!("p = {a:#x}·G, q = {b:#x}·G"))
        .collect();
    check_points("point_add", &got, &expected, &inputs);
}

#[test]
fn point_double() {
    let mut scalars = edge_scalars();
    let mut rng = SplitMix64(0xd0b1e);
    for _ in 0..300 {
        scalars.push(random_scalar(&mut rng));
    }

    let ps: Vec<Words> = scalars.iter().map(|a| words(&point(a))).collect();
    let Some(got) = run("test_point_double", scalars.len(), &ps, &[]) else {
        return;
    };
    let expected: Vec<Words> = scalars.iter().map(|a| words(&point(a).double())).collect();
    let inputs: Vec<String> = scalars.iter().map(|a| format!("p = {a:#x}·G")).collect();
    check_points("point_double", &got, &expected, &inputs);
}

/// Runs a kernel over `cases` points. Inputs a kernel does not use may be empty.
fn run(entry_point: &str, cases: usize, ps: &[Words], qs: &[Words]) -> Option<Vec<u32>> {
    let gpu = common::gpu()?;
    let source = [shader::U256, shader::FIELD, shader::POINT, KERNELS].join("\n");
    // Every binding needs a buffer, even one the kernel ignores.
    const PLACEHOLDER: [u32; 16] = [0; 16];
    let inputs = [ps.as_flattened(), qs.as_flattened()].map(|words| {
        if words.is_empty() {
            &PLACEHOLDER[..]
        } else {
            words
        }
    });
    Some(common::run(
        gpu,
        &source,
        entry_point,
        &inputs,
        cases * 16,
        cases as u32,
    ))
}

fn check_points(name: &str, got: &[u32], expected: &[Words], inputs: &[String]) {
    let point = |words: &[u32]| {
        format!(
            "x {}\n             y {}",
            hex(&words[..8]),
            hex(&words[8..])
        )
    };
    check_with(
        name,
        got,
        expected.as_flattened(),
        16,
        |i, expected, got| {
            format!(
                "  input    = {}\n  expected = {}\n  got      = {}",
                inputs[i],
                point(expected),
                point(got),
            )
        },
    );
}

/// The number of points on secp256k1 (the order of G).
fn order() -> BigUint {
    BigUint::parse_bytes(
        b"fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141",
        16,
    )
    .unwrap()
}

/// Scalars in [1, n) that tend to find mistakes: tiny ones, powers of two, and ones near n
/// (whose points are the negatives of tiny ones).
fn edge_scalars() -> Vec<BigUint> {
    let n = order();
    let pow2 = |e: u32| BigUint::from(1u8) << e;
    let mut scalars: Vec<BigUint> = [1u8, 2, 3, 4, 7].map(BigUint::from).into();
    scalars.extend([pow2(32), pow2(128), pow2(255), (&n - 1u8) / 2u8]);
    scalars.extend([&n - 3u8, &n - 2u8, &n - 1u8]);
    scalars
}

fn random_scalar(rng: &mut SplitMix64) -> BigUint {
    big(&rng.u256()) % (order() - 1u8) + 1u8
}

fn scalar(k: &BigUint) -> Scalar {
    let digits = k.to_bytes_be();
    let mut bytes = [0u8; 32];
    bytes[32 - digits.len()..].copy_from_slice(&digits);
    Scalar::from_repr(FieldBytes::from(bytes)).expect("scalar below n")
}

fn point(k: &BigUint) -> ProjectivePoint {
    ProjectivePoint::mul_by_generator(&scalar(k))
}

fn words(point: &ProjectivePoint) -> Words {
    let encoded = point.to_affine().to_sec1_point(false);
    let x: U256 = limbs(&BigUint::from_bytes_be(encoded.x().expect("not infinity")));
    let y: U256 = limbs(&BigUint::from_bytes_be(encoded.y().expect("uncompressed")));
    let mut out = [0; 16];
    out[..8].copy_from_slice(&x);
    out[8..].copy_from_slice(&y);
    out
}
