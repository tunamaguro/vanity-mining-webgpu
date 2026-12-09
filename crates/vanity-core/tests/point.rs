//! Checks shaders/point.wgsl against k256.
//!
//! Every test point is a multiple k·G of the generator. The test picks the scalars, lets k256
//! compute the points and the expected results, and compares the GPU's answer word by word.
//! A failure prints the scalars behind the inputs and the coordinates most significant word
//! first.

mod common;

use common::{PointWords, SplitMix64, big, check_points, order, point, point_words};
use k256::ProjectivePoint;
use num_bigint::BigUint;
use vanity_core::shader;

const KERNELS: &str = include_str!("shaders/point_test.wgsl");

#[test]
fn generator() {
    let Some(got) = run("test_generator", 1, &[], &[]) else {
        return;
    };
    let expected = point_words(&ProjectivePoint::GENERATOR);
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

    let ps: Vec<PointWords> = scalars
        .iter()
        .map(|(a, _)| point_words(&point(a)))
        .collect();
    let qs: Vec<PointWords> = scalars
        .iter()
        .map(|(_, b)| point_words(&point(b)))
        .collect();
    let Some(got) = run("test_point_add", scalars.len(), &ps, &qs) else {
        return;
    };
    let expected: Vec<PointWords> = scalars
        .iter()
        .map(|(a, b)| point_words(&(point(a) + point(b))))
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

    let ps: Vec<PointWords> = scalars.iter().map(|a| point_words(&point(a))).collect();
    let Some(got) = run("test_point_double", scalars.len(), &ps, &[]) else {
        return;
    };
    let expected: Vec<PointWords> = scalars
        .iter()
        .map(|a| point_words(&point(a).double()))
        .collect();
    let inputs: Vec<String> = scalars.iter().map(|a| format!("p = {a:#x}·G")).collect();
    check_points("point_double", &got, &expected, &inputs);
}

/// Runs a kernel over `cases` points. Inputs a kernel does not use may be empty.
fn run(entry_point: &str, cases: usize, ps: &[PointWords], qs: &[PointWords]) -> Option<Vec<u32>> {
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
