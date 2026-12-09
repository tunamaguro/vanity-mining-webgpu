//! Checks shaders/u256.wgsl against num-bigint on edge values and random numbers.
//!
//! A failure prints the first wrong case with every number most significant word first.
//! For add/sub the leftmost word is the carry/borrow; for mul_wide each limb's product
//! is shown as `hi_lo`, from limb 7 down to limb 0.

mod common;

use num_bigint::BigUint;

type U256 = [u32; 8];

const KERNELS: &str = include_str!("shaders/u256_test.wgsl");

/// secp256k1's field prime, a handy number with a long run of ones.
const P: U256 = [
    0xffff_fc2f,
    0xffff_fffe,
    u32::MAX,
    u32::MAX,
    u32::MAX,
    u32::MAX,
    u32::MAX,
    u32::MAX,
];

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
    let gpu = common::gpu()?;
    let source = format!("{}\n{}", vanity_core::shader::U256, KERNELS);
    Some(common::run(
        gpu,
        &source,
        entry_point,
        &[a.as_flattened(), b.as_flattened()],
        a.len() * words_per_case,
        a.len() as u32,
    ))
}

/// Every pair of edge values, then random pairs.
fn cases() -> (Vec<U256>, Vec<U256>) {
    let edges = edge_values();
    let mut a = Vec::new();
    let mut b = Vec::new();
    for x in &edges {
        for y in &edges {
            a.push(*x);
            b.push(*y);
        }
    }
    let mut rng = SplitMix64(0x5eed);
    for _ in 0..2000 {
        a.push(rng.u256());
        b.push(rng.u256());
    }
    (a, b)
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

/// Panics with the first case whose words differ.
fn check(name: &str, a: &[U256], b: &[U256], got: &[u32], expected: &[u32], words: usize) {
    let case = |output: &[u32], i: usize| output[i * words..(i + 1) * words].to_vec();
    let wrong: Vec<usize> = (0..a.len())
        .filter(|&i| case(got, i) != case(expected, i))
        .collect();
    if let Some(&i) = wrong.first() {
        panic!(
            "{name}: {} of {} cases are wrong. First is case {i}:\n  \
             a        = {}\n  \
             b        = {}\n  \
             expected = {}\n  \
             got      = {}",
            wrong.len(),
            a.len(),
            hex(&a[i]),
            hex(&b[i]),
            hex(&case(expected, i)),
            hex(&case(got, i)),
        );
    }
}

fn hex(words: &[u32]) -> String {
    let words: Vec<String> = words.iter().rev().map(|w| format!("{w:08x}")).collect();
    words.join("_")
}

fn big(limbs: &[u32]) -> BigUint {
    BigUint::from_slice(limbs)
}

/// The value as N little-endian limbs; it must fit.
fn limbs<const N: usize>(value: &BigUint) -> [u32; N] {
    let digits = value.to_u32_digits();
    let mut out = [0; N];
    out[..digits.len()].copy_from_slice(&digits);
    out
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn u256(&mut self) -> U256 {
        std::array::from_fn(|_| self.next() as u32)
    }
}
