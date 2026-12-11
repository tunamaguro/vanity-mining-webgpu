//! Checks shaders/field.wgsl (with the generated field_limbs.wgsl) against num-bigint mod p.
//!
//! The `fe_*` tests give reduced field elements (edge values and random ones) as U256, turned
//! into limbs and the result back into its canonical U256 on the GPU. The `limbs_*` tests give
//! the limbs directly, anywhere within the bounds tests/fieldgen worked out (including all of
//! them at their bounds), which is what the field arithmetic sees in the middle of a
//! computation. A failure prints the first wrong case most significant word first; `b` is
//! unused by `fe_sqr` and `fe_inv`.

mod common;
mod fieldgen;

use common::{P, SplitMix64, U256, big, check, check_with, hex, limbs, pairs};
use fieldgen::{BITS, N, WORDS};
use num_bigint::BigUint;
use vanity_core::shader;

const KERNELS: &str = include_str!("shaders/field_test.wgsl");
const LIMB_KERNELS: &str = include_str!("shaders/limbs_test.wgsl");

/// Limbs, one per word.
type Limbs = [u32; N];

/// Limbs as the shader's `Fe`.
type Fe = [u32; WORDS];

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

/// -a - b mod p on canonical values (for a = b = 0 it gives p, which search.wgsl never meets:
/// no point has x = 0).
#[test]
fn u256_neg_sum() {
    check_field("u256_neg_sum", |x, y, p| {
        if *x == BigUint::ZERO && *y == BigUint::ZERO {
            p.clone()
        } else {
            (p * 2u8 - x - y) % p
        }
    });
}

#[test]
fn fe_inv() {
    // 0^(p-2) is 0, which is what the shader returns for 0 as well.
    check_field("fe_inv", |x, _, p| x.modpow(&(p - 2u8), p));
}

/// The safegcd steps of the generated fe_inv, run on the CPU with every bound the WGSL relies
/// on asserted (tests/fieldgen/inv.rs), give x^(p - 2).
#[test]
fn inv_steps() {
    let p = big(&P);
    let mut xs: Vec<BigUint> = field_edges().iter().map(|x| big(x)).collect();
    let mut rng = SplitMix64(0x1a5e);
    xs.extend((0..300).map(|_| big(&rng.u256()) % &p));
    for x in xs {
        let expected = x.modpow(&(&p - 2u8), &p);
        assert_eq!(fieldgen::inv::reference(&x), expected, "x = {x:x}");
    }
}

/// fe_inv on loose limbs.
#[test]
fn limbs_inv() {
    check_limbs("inv", |x, _, p| x.modpow(&(p - 2u8), p));
}

#[test]
fn limbs_to_u256() {
    check_limbs("to_u256", |x, _, p| x % p);
}

/// fe_beta_to_u256 is BETA * a made canonical, for limbs anywhere within the bounds.
#[test]
fn limbs_beta_to_u256() {
    let beta = fieldgen::beta();
    check_limbs("beta_to_u256", |x, _, p| (x * &beta) % p);
}

/// The same on the CPU, column by column as the generated code adds them, for many more limbs
/// than the GPU test: every column stays in its range, and the result is BETA * a mod p.
#[test]
fn beta_to_u256_columns() {
    let bounds = fieldgen::limb_bounds();
    let plan = fieldgen::beta_direct(&bounds);
    let (a, _) = limb_cases(&bounds, 0xbe7a);
    let mut rng = SplitMix64(0xbe7b);
    let random = (0..50_000)
        .map(|_| -> Limbs { std::array::from_fn(|k| (rng.next() % (bounds[k] + 1)) as u32) });
    let p = big(&P);
    let beta = fieldgen::beta();
    for x in a.into_iter().chain(random) {
        let mut low = BigUint::ZERO;
        let mut carry = 0u64;
        for j in 0..16 {
            let mut t = plan.bias[j] as i64 + carry as i64;
            for k in 0..N {
                t += plan.coefficients[j][k] * i64::from(x[k]);
            }
            let (lo, hi) = plan.ranges[j];
            assert!(
                (lo as i64..=hi as i64).contains(&t),
                "column {j} = {t} for {x:?}"
            );
            low += BigUint::from(t as u64 & 0xffff) << (16 * j);
            carry = t as u64 >> 16;
        }
        let total = low + (BigUint::from(carry) << 256u32);
        assert_eq!(total % &p, value(&x) * &beta % &p, "for {x:?}");
    }
}

#[test]
fn limbs_add() {
    check_limbs("add", |x, y, p| (x + y) % p);
}

#[test]
fn limbs_sub() {
    check_limbs("sub", |x, y, p| (x % p + p - y % p) % p);
}

#[test]
fn limbs_mul() {
    check_limbs("mul", |x, y, p| (x * y) % p);
}

#[test]
fn limbs_sqr() {
    check_limbs("sqr", |x, _, p| (x * x) % p);
}

/// fe_mul_wide with b anywhere within the wide bounds (what fe_add_wide and fe_sub_wide return).
#[test]
fn limbs_mul_wide() {
    let bounds = fieldgen::limb_bounds();
    let pairs = limb_pairs_within(&bounds, &fieldgen::wide_bounds(&bounds));
    check_limbs_on("mul_wide", pairs, |x, y, _, p| (x * y) % p);
}

/// fe_mul, fe_sqr and fe_mul_wide of field_mul_int64.wgsl like the tests above, on any GPU
/// with 64-bit integers in shaders (not only those that Gpu::field gives them to).
#[test]
fn int64_mul() {
    if !has_int64() {
        return;
    }
    let field = shader::FIELD_INT64;
    check_field_with(field, "fe_mul", |x, y, p| (x * y) % p);
    check_field_with(field, "fe_sqr", |x, _, p| (x * x) % p);
    check_limbs_with(field, "mul", limb_pairs(), |x, y, _, p| (x * y) % p);
    check_limbs_with(field, "sqr", limb_pairs(), |x, _, _, p| (x * x) % p);
    let bounds = fieldgen::limb_bounds();
    let pairs = limb_pairs_within(&bounds, &fieldgen::wide_bounds(&bounds));
    check_limbs_with(field, "mul_wide", pairs, |x, y, _, p| (x * y) % p);
}

/// Whether the test GPU can run shader::FIELD_INT64 (with a note when it cannot).
fn has_int64() -> bool {
    let Some(gpu) = common::gpu() else {
        return false;
    };
    let has = gpu.device.features().contains(wgpu::Features::SHADER_INT64);
    if !has {
        eprintln!("skipping: the GPU has no 64-bit integers in shaders");
    }
    has
}

#[test]
fn limbs_add_wide() {
    check_limbs("add_wide", |x, y, p| (x + y) % p);
}

#[test]
fn limbs_sub_wide() {
    check_limbs("sub_wide", |x, y, p| (x % p + p - y % p) % p);
}

/// fe_sub2(a, b, c), with c the case at the other end of the list (see test_sub2).
#[test]
fn limbs_sub2() {
    check_limbs_on("sub2", limb_pairs(), |x, y, z, p| {
        (x % p + p * 2u8 - y % p - z % p) % p
    });
}

/// fe_top_word is the top word of the canonical value or 1 below it, on the GPU and on the
/// CPU. The edge cases of [`limb_pairs`] include values where it is 1 below, from the fold of
/// 2^256 and from the canonical value wrapping through p.
#[test]
fn limbs_top_word() {
    let (a, _) = limb_pairs();
    let p = big(&P);
    let expected: Vec<u32> = a.iter().map(|x| limbs::<8>(&(value(x) % &p))[7]).collect();
    let mut seen = [false; 2];
    for (x, &top) in a.iter().zip(&expected) {
        let gap = top.wrapping_sub(top_word_estimate(x)) as usize;
        assert!(gap < 2, "fe_top_word is {gap} below for {x:?}");
        seen[gap] = true;
    }
    assert_eq!(seen, [true; 2], "the cases should hit both gaps");
    let Some(gpu) = common::gpu() else {
        return;
    };
    let words: Vec<u32> = a.iter().flat_map(fe_words).collect();
    let source = [shader::U256, shader::FIELD, LIMB_KERNELS].join("\n");
    let got = common::run(
        gpu,
        &source,
        "test_top_word",
        &[&words, &words],
        a.len() * 8,
        a.len() as u32,
    );
    for (i, x) in a.iter().enumerate() {
        let (estimate, top) = (got[i * 8], got[i * 8 + 1]);
        assert_eq!(top, expected[i], "fe_to_u256 for {x:?}");
        assert_eq!(estimate, top_word_estimate(x), "fe_top_word for {x:?}");
    }
}

/// fe_beta_top_words(a) gives, for BETA * a and BETA^2 * a, a range lo ..= lo + BETA_TOP_WIDTHS
/// that holds the top word of the canonical value. Checked on the CPU (with the same arithmetic) for the cases
/// of limb_pairs, which include every limb at its bound, 20000 more random limbs, and values
/// whose BETA multiples sit right at, just below and just above a change of top word, in exact
/// limbs and with multiples of p added; then the GPU against the CPU.
#[test]
fn limbs_beta_top_words() {
    let bounds = fieldgen::limb_bounds();
    let plan = fieldgen::beta_top(&bounds);
    let p = big(&P);
    let beta = fieldgen::beta();
    // x = t * BETA^-m = t * BETA^(3 - m) has BETA^m * x = t.
    let powers = [BigUint::from(1u8), beta.clone(), &beta * &beta % &p];
    let (mut cases, _) = limb_pairs();
    let mut rng = SplitMix64(0x11b7);
    let at_bound: Limbs = std::array::from_fn(|k| bounds[k] as u32);
    for _ in 0..20000 {
        cases.push(std::array::from_fn(|k| {
            (rng.next() % (bounds[k] + 1)) as u32
        }));
    }
    let mut targets = vec![BigUint::ZERO, BigUint::from(1u8), &p - 1u8];
    for i in 0..300u64 {
        let top = match i {
            0 => 0,
            1 => 0xffff_ffff,
            _ => rng.next() & 0xffff_ffff,
        };
        let edge: BigUint = BigUint::from(top) << 224;
        for t in [&edge + &p - 1u8, edge.clone(), &edge + 1u8] {
            targets.push(t % &p);
        }
    }
    for t in &targets {
        for m in 1..3 {
            let x = t * &powers[3 - m] % &p;
            for multiple in [0u8, 1, 7] {
                let fe = fe_from(&(&x + &p * multiple));
                assert!(fe.iter().zip(&at_bound).all(|(l, b)| l <= b));
                cases.push(fe);
            }
        }
    }
    // The lowest and highest place of the top word in each range, to see the cases spread.
    let mut seen = [[u64::MAX, 0]; 2];
    let mut seen_fine = [[u64::MAX, 0]; 2];
    for x in &cases {
        let estimate = plan.estimate(x);
        let fine = plan.estimate_fine(x);
        for m in 1..3 {
            let canonical = &powers[m] * value(x) % &p;
            let top = limbs::<8>(&canonical)[7];
            let gap = u64::from(top.wrapping_sub(estimate[m - 1]));
            let width = plan.widths[m - 1];
            assert!(
                gap <= width,
                "the top word of BETA^{m} * x is {gap} into a range of {width} for {x:?}"
            );
            seen[m - 1] = [seen[m - 1][0].min(gap), seen[m - 1][1].max(gap)];
            let gap = u64::from(top.wrapping_sub(fine[m - 1]));
            let width = plan.fine_widths[m - 1];
            assert!(
                gap <= width,
                "the top word of BETA^{m} * x is {gap} into a fine range of {width} for {x:?}"
            );
            seen_fine[m - 1] = [seen_fine[m - 1][0].min(gap), seen_fine[m - 1][1].max(gap)];
        }
    }
    for (m, [low, high]) in seen.iter().enumerate() {
        let width = plan.widths[m];
        assert!(
            *low < width / 8 && *high > width - width / 8,
            "the cases should reach both ends of the range for BETA^{}: {low}..={high} of {width}",
            m + 1
        );
    }
    // The fine ranges are only a few dozen wide, with slack for 20 roundings that cases do not
    // all take to one end (and for BETA^2, for the low limbs as well); the cases should still
    // spread over half of each.
    for (m, [low, high]) in seen_fine.iter().enumerate() {
        let width = plan.fine_widths[m];
        assert!(
            high - low >= width / 2,
            "the cases should spread over the fine range for BETA^{}: {low}..={high} of {width}",
            m + 1
        );
    }
    let Some(gpu) = common::gpu() else {
        return;
    };
    let words: Vec<u32> = cases.iter().flat_map(fe_words).collect();
    let source = [shader::U256, shader::FIELD, LIMB_KERNELS].join("\n");
    let got = common::run(
        gpu,
        &source,
        "test_beta_top_words",
        &[&words, &words],
        cases.len() * 8,
        cases.len() as u32,
    );
    for (i, x) in cases.iter().enumerate() {
        assert_eq!(
            [got[i * 8], got[i * 8 + 1]],
            plan.estimate(x),
            "fe_beta_top_words for {x:?}"
        );
        assert_eq!(
            [got[i * 8 + 2], got[i * 8 + 3]],
            plan.estimate_fine(x),
            "fe_beta_top_words_fine for {x:?}"
        );
    }
}

/// fe_suffix_fracs_<r>(a) gives, for BETA^m * a (m = 0, 1, 2), a range lo ..= lo + widths[m]
/// that holds floor(2^32 frac(2^-r y / p)) for the canonical value y, and the top r bits of
/// that are -y / p mod 2^r, so they tell the low r bits of y. Checked on the CPU for the cases of
/// limb_pairs, 20000 random limbs, and values whose fraction sits right at, just below and just
/// above the edge of a range of the top r bits, with multiples of p added; then the GPU against
/// the CPU.
#[test]
fn limbs_suffix_fracs() {
    let bounds = fieldgen::limb_bounds();
    let p = big(&P);
    let beta = fieldgen::beta();
    let powers = [BigUint::from(1u8), beta.clone(), &beta * &beta % &p];
    let (base_cases, _) = limb_pairs();
    let mut rng = SplitMix64(0x5f1c);
    let at_bound: Limbs = std::array::from_fn(|k| bounds[k] as u32);
    // 1 / p mod 2^32, from p's low word.
    let p0 = limbs::<8>(&p)[0];
    let p_inv = (0..5).fold(p0, |inv, _| {
        inv.wrapping_mul(2u32.wrapping_sub(p0.wrapping_mul(inv)))
    });
    assert_eq!(p0.wrapping_mul(p_inv), 1);
    let mut all_cases = Vec::new();
    for r in fieldgen::SUFFIX_BITS {
        let plan = fieldgen::suffix_fracs(&bounds, r);
        let m_r = BigUint::from(1u8) << r;
        let mut cases = base_cases.clone();
        for _ in 0..20000 {
            cases.push(std::array::from_fn(|k| {
                (rng.next() % (bounds[k] + 1)) as u32
            }));
        }
        // z / p at j / 2^r, the edge of a range of the top r bits, and y = 2^r z mod p.
        for i in 0..200u64 {
            let j = match i {
                0 => 0,
                1 => (1 << r) - 1,
                _ => rng.next() % (1 << r),
            };
            let edge = (&p * j + &m_r - 1u8) / &m_r;
            for z in [&edge + &p - 1u8, edge.clone(), &edge + 1u8] {
                let y = (z % &p) * &m_r % &p;
                for m in 0..3 {
                    let x = &y * &powers[(3 - m) % 3] % &p;
                    for multiple in [0u8, 1, 7] {
                        let fe = fe_from(&(&x + &p * multiple));
                        assert!(fe.iter().zip(&at_bound).all(|(l, b)| l <= b));
                        cases.push(fe);
                    }
                }
            }
        }
        let mut seen = [[u64::MAX, 0]; 3];
        for x in &cases {
            let estimate = plan.estimate(x);
            for m in 0..3 {
                let y = &powers[m] * value(x) % &p;
                let z = &plan.t * &y % &p;
                let fraction = u32::try_from((&z << 32) / &p).unwrap();
                let gap = u64::from(fraction.wrapping_sub(estimate[m]));
                let width = plan.widths[m];
                assert!(
                    gap <= width,
                    "r = {r}: the fraction of BETA^{m} * x is {gap} into a range of {width} for {x:?}"
                );
                seen[m] = [seen[m][0].min(gap), seen[m][1].max(gap)];
                // The top r bits against the low r bits of y.
                let low = limbs::<8>(&y)[0] & ((1 << r) - 1);
                let j = 0u32.wrapping_sub(low.wrapping_mul(p_inv)) & ((1 << r) - 1);
                assert_eq!(fraction >> (32 - r), j, "r = {r}: top bits for {y:x}");
            }
        }
        for (m, [low, high]) in seen.iter().enumerate() {
            let width = plan.widths[m];
            assert!(
                high - low >= width / 2,
                "r = {r}: the cases should spread over the range for BETA^{m}: {low}..={high} of {width}"
            );
        }
        all_cases.push((plan, cases));
    }
    let Some(gpu) = common::gpu() else {
        return;
    };
    // One run for every case of every r: each case gets all three functions.
    let cases: Vec<&Limbs> = all_cases.iter().flat_map(|(_, cases)| cases).collect();
    let words: Vec<u32> = cases.iter().flat_map(|x| fe_words(x)).collect();
    let source = [shader::U256, shader::FIELD, LIMB_KERNELS].join("\n");
    let got = common::run(
        gpu,
        &source,
        "test_suffix_fracs",
        &[&words, &words],
        cases.len() * 8,
        cases.len() as u32,
    );
    for (i, x) in cases.iter().enumerate() {
        let expected: Vec<u32> = all_cases
            .iter()
            .flat_map(|(plan, _)| plan.estimate(x))
            .take(8)
            .collect();
        assert_eq!(
            &got[i * 8..i * 8 + 8],
            &expected[..],
            "fe_suffix_fracs for {x:?}"
        );
    }
}

/// What fe_top_word computes, from the generated WGSL's formula: limbs 17, 18 and 19 shifted
/// to bit 224, wrapping.
fn top_word_estimate(x: &Limbs) -> u32 {
    (x[17] >> 3)
        .wrapping_add(x[18] << 10)
        .wrapping_add(x[19] << 23)
}

/// Runs `test_<name>` of limbs_test.wgsl on loose limbs and compares with
/// `reference(a, b, p)`, where a and b are the values of the limbs.
fn check_limbs(name: &str, reference: impl Fn(&BigUint, &BigUint, &BigUint) -> BigUint) {
    check_limbs_on(name, limb_pairs(), |x, y, _, p| reference(x, y, p));
}

/// Runs `test_<name>` on the cases `(a, b)` and compares case i with `reference(a, b, c, p)`,
/// where a and b are the values of case i and c that of a at the other end (case n - 1 - i).
fn check_limbs_on(
    name: &str,
    cases: (Vec<Limbs>, Vec<Limbs>),
    reference: impl Fn(&BigUint, &BigUint, &BigUint, &BigUint) -> BigUint,
) {
    check_limbs_with(shader::FIELD, name, cases, reference);
}

/// [`check_limbs_on`] with `field` for shader::FIELD.
fn check_limbs_with(
    field: &str,
    name: &str,
    (a, b): (Vec<Limbs>, Vec<Limbs>),
    reference: impl Fn(&BigUint, &BigUint, &BigUint, &BigUint) -> BigUint,
) {
    let Some(gpu) = common::gpu() else {
        return;
    };
    let words = |limbs: &[Limbs]| -> Vec<u32> { limbs.iter().flat_map(fe_words).collect() };
    let (a_words, b_words) = (words(&a), words(&b));
    let source = [shader::U256, field, LIMB_KERNELS].join("\n");
    let got = common::run(
        gpu,
        &source,
        &format!("test_{name}"),
        &[&a_words, &b_words],
        a.len() * 8,
        a.len() as u32,
    );
    let p = big(&P);
    let expected: Vec<u32> = a
        .iter()
        .zip(&b)
        .zip(a.iter().rev())
        .flat_map(|((x, y), z)| limbs::<8>(&reference(&value(x), &value(y), &value(z), &p)))
        .collect();
    check_with(name, &got, &expected, 8, |i, expected, got| {
        format!(
            "  a        = {:?}\n  \
             b        = {:?}\n  \
             expected = {}\n  \
             got      = {}",
            a[i],
            b[i],
            hex(expected),
            hex(got),
        )
    });
}

/// The limbs as the words of an `Fe`: two to a word.
fn fe_words(limbs: &Limbs) -> Fe {
    std::array::from_fn(|w| limbs[2 * w] | (limbs[2 * w + 1] << 16))
}

/// The number the limbs stand for: the sum of limb k · 2^(13k).
fn value(fe: &Limbs) -> BigUint {
    fe.iter()
        .enumerate()
        .map(|(k, &limb)| BigUint::from(limb) << (BITS as usize * k))
        .sum()
}

/// Every pair of some edge cases (zero, every limb at its bound, one limb at its bound, ...),
/// then 2000 pairs of random limbs within the bounds.
fn limb_pairs() -> (Vec<Limbs>, Vec<Limbs>) {
    let bounds = fieldgen::limb_bounds();
    limb_pairs_within(&bounds, &bounds)
}

/// [`limb_pairs`] with a within `a_bounds` and b within `b_bounds`.
fn limb_pairs_within(a_bounds: &[u64; N], b_bounds: &[u64; N]) -> (Vec<Limbs>, Vec<Limbs>) {
    let (a_edges, a_random) = limb_cases(a_bounds, 0x11b5);
    let (b_edges, b_random) = limb_cases(b_bounds, 0x11b6);
    let mut a = Vec::new();
    let mut b = Vec::new();
    for x in &a_edges {
        for y in &b_edges {
            a.push(*x);
            b.push(*y);
        }
    }
    a.extend(a_random);
    b.extend(b_random);
    (a, b)
}

/// The edge cases within `bounds`, and 2000 random limbs within them (from `seed`).
fn limb_cases(bounds: &[u64; N], seed: u64) -> (Vec<Limbs>, Vec<Limbs>) {
    let at_bound: Limbs = std::array::from_fn(|k| bounds[k] as u32);
    let mut edges: Vec<Limbs> = vec![
        [0; N],
        at_bound,
        std::array::from_fn(|k| if k % 2 == 0 { at_bound[k] } else { 0 }),
        std::array::from_fn(|k| if k % 2 == 1 { at_bound[k] } else { 0 }),
        std::array::from_fn(|k| if k + 1 == N { at_bound[k] } else { 0 }),
        // p itself, and p - 1, in exact limbs.
        fe_from(&big(&P)),
        fe_from(&(big(&P) - 1u8)),
        // For fe_top_word: values whose canonical form wraps through p (2^260 - 1, 2^256 - 1),
        // and 5 * 2^224 - 1 + 2^256, whose top word goes up by one when 2^256 is folded in.
        fe_from(&((BigUint::from(1u8) << 260) - 1u8)),
        fe_from(&((BigUint::from(1u8) << 256) - 1u8)),
        fe_from(&((BigUint::from(5u8) << 224) - 1u8 + (BigUint::from(1u8) << 256))),
    ];
    for k in 0..N {
        let mut fe = [0; N];
        fe[k] = at_bound[k];
        edges.push(fe);
    }
    let mut rng = SplitMix64(seed);
    let random = (0..2000)
        .map(|_| std::array::from_fn(|k| (rng.next() % (bounds[k] + 1)) as u32))
        .collect();
    (edges, random)
}

/// The exact 13-bit limbs of a value below 2^260.
fn fe_from(value: &BigUint) -> Limbs {
    std::array::from_fn(|k| {
        let limb = (value >> (BITS as usize * k)) & BigUint::from(fieldgen::MASK);
        u32::try_from(limb).unwrap()
    })
}

/// Runs `test_<name>` on field elements and compares with `reference(a, b, p)`.
fn check_field(name: &str, reference: impl Fn(&BigUint, &BigUint, &BigUint) -> BigUint) {
    check_field_with(shader::FIELD, name, reference);
}

/// [`check_field`] with `field` for shader::FIELD.
fn check_field_with(
    field: &str,
    name: &str,
    reference: impl Fn(&BigUint, &BigUint, &BigUint) -> BigUint,
) {
    let p = big(&P);
    let (a, b) = pairs(&field_edges(), |rng| limbs(&(big(&rng.u256()) % &p)));
    let source = [shader::U256, field, KERNELS].join("\n");
    let Some(got) = common::run_pairs(&source, &format!("test_{name}"), &a, &b, 8) else {
        return;
    };
    let expected: Vec<u32> = a
        .iter()
        .zip(&b)
        .flat_map(|(x, y)| limbs::<8>(&reference(&big(x), &big(y), &p)))
        .collect();
    check(name, &a, &b, &got, &expected, 8);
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
        // Two of the few inputs whose inverse needs more than the 532 divsteps after which
        // fe_inv stops if it can (533 and 534; see EARLY_BATCHES in tests/fieldgen/inv.rs).
        BigUint::parse_bytes(
            b"10235d2803d75e0cd8a1ca65aaa6f3b0abb089bdb2975257d8d33d48940a0933",
            16,
        )
        .unwrap(),
        BigUint::parse_bytes(
            b"e0b9fea5b638a23efb375c855ecf9cfa61e290a6ee8c7d43704abe2125145579",
            16,
        )
        .unwrap(),
    ];
    let mut edges: Vec<U256> = values.iter().map(limbs).collect();
    edges.extend([[0xaaaa_aaaa; 8], [0x5555_5555; 8], [0xffff_0000; 8]]);
    edges
}
