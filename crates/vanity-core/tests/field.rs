//! Checks shaders/field.wgsl (with the generated field_limbs.wgsl) against num-bigint mod p.
//!
//! The `fe_*` tests give reduced field elements as U256, turned into limbs and the result back
//! into its canonical U256 on the GPU. The `limbs_*` tests give the limbs directly, anywhere
//! within the bounds crates/fieldgen worked out, which is what the field arithmetic sees in the
//! middle of a computation.
//!
//! Each function has two tests. `_on_edges` runs cases chosen for it (zero, p - 1, every limb
//! at its bound, ...), every pair of them where it takes two inputs. `_on_random` runs batches
//! of random cases that proptest draws, and shrinks a failing batch. A failure shows the first
//! wrong case, numbers most significant word first; `b` is unused by `fe_sqr` and `fe_inv`.

mod common;

use std::cell::Cell;

use common::{Kernel, P, U256, big, hex, limbs};
use fieldgen::{BITS, N, SUFFIX_BITS, WORDS};
use num_bigint::BigUint;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use proptest::test_runner::{Config, TestCaseResult, TestError, TestRunner};
use vanity_core::shader;

const KERNELS: &str = include_str!("shaders/field_test.wgsl");
const LIMB_KERNELS: &str = include_str!("shaders/limbs_test.wgsl");

/// Batches that proptest draws for each `_on_random` test, and the most cases in a batch (one
/// dispatch).
const BATCHES: u32 = 32;
const BATCH: usize = 256;

/// Limbs, one per word.
type Limbs = [u32; N];

/// Limbs as the shader's `Fe`.
type Fe = [u32; WORDS];

#[test]
fn fe_sub_on_edges() {
    field_on_edges("fe_sub", |x, y, p| (x + p - y) % p);
}

#[test]
fn fe_sub_on_random() {
    field_on_random("fe_sub", |x, y, p| (x + p - y) % p);
}

#[test]
fn fe_mul_on_edges() {
    field_on_edges("fe_mul", |x, y, p| (x * y) % p);
}

#[test]
fn fe_mul_on_random() {
    field_on_random("fe_mul", |x, y, p| (x * y) % p);
}

#[test]
fn fe_sqr_on_edges() {
    field_on_edges("fe_sqr", |x, _, p| (x * x) % p);
}

#[test]
fn fe_sqr_on_random() {
    field_on_random("fe_sqr", |x, _, p| (x * x) % p);
}

/// -a - b mod p on canonical values (for a = b = 0 it gives p, which search.wgsl never meets:
/// no point has x = 0).
#[test]
fn u256_neg_sum_on_edges() {
    field_on_edges("u256_neg_sum", neg_sum);
}

/// Exercise both values of k in u256_neg_sum. At each boundary the correction
/// either stays in the low two words, borrows into word 2, or borrows past bit 255.
#[test]
fn u256_neg_sum_across_borrows() {
    let Some(kernel) = field_kernel("u256_neg_sum") else {
        return;
    };
    let p = big(&P);
    let u = BigUint::from(1u8) << 256usize;
    let w = BigUint::from(1u8) << 64usize;
    let mut cases = Vec::new();
    for boundary in [&p - &w, p.clone(), u.clone(), &u + &p - &w, &p * 2u8 - &w] {
        for sum in [&boundary - 1u8, boundary.clone(), &boundary + 1u8] {
            let a = &sum >> 1usize;
            cases.push((limbs(&a), limbs(&(&sum - &a))));
        }
    }
    on_edges(&cases, |cases| {
        compare_field(&kernel, "u256_neg_sum", &neg_sum, cases)
    });
}

#[test]
fn u256_neg_sum_on_random() {
    field_on_random("u256_neg_sum", neg_sum);
}

fn neg_sum(x: &BigUint, y: &BigUint, p: &BigUint) -> BigUint {
    if *x == BigUint::ZERO && *y == BigUint::ZERO {
        p.clone()
    } else {
        (p * 2u8 - x - y) % p
    }
}

/// 0^(p-2) is 0, which is what the shader returns for 0 as well.
#[test]
fn fe_inv_on_edges() {
    field_on_edges("fe_inv", |x, _, p| x.modpow(&(p - 2u8), p));
}

#[test]
fn fe_inv_on_random() {
    field_on_random("fe_inv", |x, _, p| x.modpow(&(p - 2u8), p));
}

/// fe_inv on loose limbs.
#[test]
fn limbs_inv_on_edges() {
    limbs_on_edges("inv", |x, _, p| x.modpow(&(p - 2u8), p));
}

#[test]
fn limbs_inv_on_random() {
    limbs_on_random("inv", |x, _, p| x.modpow(&(p - 2u8), p));
}

#[test]
fn limbs_to_u256_on_edges() {
    limbs_on_edges("to_u256", |x, _, p| x % p);
}

#[test]
fn limbs_to_u256_on_random() {
    limbs_on_random("to_u256", |x, _, p| x % p);
}

/// fe_beta_to_u256 is BETA * a made canonical.
#[test]
fn limbs_beta_to_u256_on_edges() {
    let beta = fieldgen::beta();
    limbs_on_edges("beta_to_u256", |x, _, p| (x * &beta) % p);
}

#[test]
fn limbs_beta_to_u256_on_random() {
    let beta = fieldgen::beta();
    limbs_on_random("beta_to_u256", |x, _, p| (x * &beta) % p);
}

#[test]
fn limbs_sub_on_edges() {
    limbs_on_edges("sub", |x, y, p| (x % p + p - y % p) % p);
}

#[test]
fn limbs_sub_on_random() {
    limbs_on_random("sub", |x, y, p| (x % p + p - y % p) % p);
}

#[test]
fn limbs_mul_on_edges() {
    limbs_on_edges("mul", |x, y, p| (x * y) % p);
}

#[test]
fn limbs_mul_on_random() {
    limbs_on_random("mul", |x, y, p| (x * y) % p);
}

#[test]
fn limbs_sqr_on_edges() {
    limbs_on_edges("sqr", |x, _, p| (x * x) % p);
}

#[test]
fn limbs_sqr_on_random() {
    limbs_on_random("sqr", |x, _, p| (x * x) % p);
}

/// fe_mul_wide with b within the wide bounds (what fe_add_wide and fe_sub_wide return).
#[test]
fn limbs_mul_wide_on_edges() {
    let bounds = fieldgen::limb_bounds();
    let wide = fieldgen::wide_bounds(&bounds);
    limb_pairs_on_edges("mul_wide", &bounds, &wide, |x, y, _, p| (x * y) % p);
}

#[test]
fn limbs_mul_wide_on_random() {
    let bounds = fieldgen::limb_bounds();
    let wide = fieldgen::wide_bounds(&bounds);
    limb_pairs_on_random("mul_wide", &bounds, &wide, |x, y, _, p| (x * y) % p);
}

#[test]
fn limbs_add_wide_on_edges() {
    limbs_on_edges("add_wide", |x, y, p| (x + y) % p);
}

#[test]
fn limbs_add_wide_on_random() {
    limbs_on_random("add_wide", |x, y, p| (x + y) % p);
}

#[test]
fn limbs_sub_wide_on_edges() {
    limbs_on_edges("sub_wide", |x, y, p| (x % p + p - y % p) % p);
}

#[test]
fn limbs_sub_wide_on_random() {
    limbs_on_random("sub_wide", |x, y, p| (x % p + p - y % p) % p);
}

/// fe_spread2(fe_sub2_raw(a, b, c)), with c the a of the case at the other end of the list (see
/// test_sub2).
#[test]
fn limbs_sub2_on_edges() {
    let bounds = fieldgen::limb_bounds();
    limb_pairs_on_edges("sub2", &bounds, &bounds, |x, y, z, p| {
        (x % p + p * 2u8 - y % p - z % p) % p
    });
}

#[test]
fn limbs_sub2_on_random() {
    let bounds = fieldgen::limb_bounds();
    limb_pairs_on_random("sub2", &bounds, &bounds, |x, y, z, p| {
        (x % p + p * 2u8 - y % p - z % p) % p
    });
}

/// fe_top_word is the top word of the canonical value or 1 below it, for limbs within the
/// bounds of fe_sub2_raw's difference, which the candidate check estimates from before
/// carrying. The edge cases include values where it is 1 below, from the fold of 2^256 and from
/// the canonical value wrapping through p.
#[test]
fn limbs_top_word_on_edges() {
    let Some(kernel) = limb_kernel("test_top_word") else {
        return;
    };
    let gaps = Cell::new([false; 2]);
    on_edges(&limb_edges(&sub2_bounds()), |cases| {
        compare_top_word(&kernel, cases, &gaps)
    });
    assert_eq!(gaps.get(), [true; 2], "the edge cases should hit both gaps");
}

#[test]
fn limbs_top_word_on_random() {
    let Some(kernel) = limb_kernel("test_top_word") else {
        return;
    };
    on_random(random_limbs(&sub2_bounds()), |cases| {
        compare_top_word(&kernel, cases, &Cell::default())
    });
}

/// fe_beta_top_words(a) gives, for BETA * a and BETA^2 * a, a range lo ..= lo + BETA_TOP_WIDTHS
/// that holds the top word of the canonical value, and fe_beta_top_words_fine a narrower one,
/// for limbs within the bounds of fe_sub2_raw's difference, which the candidate check estimates
/// from before carrying. Besides the edge cases of the limbs, values whose BETA multiples sit
/// just below, at and just above where the top word turns 0 (from p - 1) and 2^32 - 1, in exact
/// limbs and with multiples of p added. These cases reach both ends of each range, so that a
/// range one off would show.
#[test]
fn limbs_beta_top_words_on_edges() {
    let Some(kernel) = limb_kernel("test_beta_top_words") else {
        return;
    };
    let tops = BetaTopCases::new();
    let mut cases = limb_edges(&tops.bounds);
    for top in [0, u32::MAX] {
        for step in 0..3 {
            for m in 1..3 {
                for multiple in [0, 1, 7] {
                    cases.push(tops.near_change(top, step, m, multiple));
                }
            }
        }
    }
    let spread = Cell::new([[u64::MAX, 0]; 4]);
    on_edges(&cases, |cases| tops.compare(&kernel, cases, &spread));
    for (k, [low, high]) in spread.get().iter().enumerate() {
        let (width, m) = (tops.widths[k], k % 2 + 1);
        if k < 2 {
            assert!(
                *low < width / 8 && *high > width - width / 8,
                "the cases should reach both ends of the range for BETA^{m}: {low}..={high} of {width}"
            );
        } else {
            // The fine ranges are only a few dozen wide, with slack for 20 roundings that cases
            // do not all take to one end (and for BETA^2, for the low limbs as well); the cases
            // should still spread over half of each.
            assert!(
                high - low >= width / 2,
                "the cases should spread over the fine range for BETA^{m}: {low}..={high} of {width}"
            );
        }
    }
}

/// The same on random limbs, and on values around a change to a random top word.
#[test]
fn limbs_beta_top_words_on_random() {
    let Some(kernel) = limb_kernel("test_beta_top_words") else {
        return;
    };
    let tops = BetaTopCases::new();
    let cases = prop_oneof![
        random_limbs(&tops.bounds),
        (any::<u32>(), 0..3u8, 1..3usize, select(&[0u8, 1, 7][..]))
            .prop_map(|(top, step, m, multiple)| tops.near_change(top, step, m, multiple)),
    ];
    on_random(cases, |cases| {
        tops.compare(&kernel, cases, &Cell::default())
    });
}

/// fe_suffix_fracs_<r>(a) gives, for BETA^m * a (m = 0, 1, 2), a range lo ..= lo + widths[m]
/// that holds floor(2^32 frac(2^-r y / p)) for the canonical value y. Besides the edge cases of
/// the limbs, values whose fraction sits just below, at and just above the first and the last
/// edge of a range of the top r bits, with multiples of p added. These cases spread over at least
/// half of each range.
#[test]
fn limbs_suffix_fracs_on_edges() {
    let Some(kernel) = limb_kernel("test_suffix_fracs") else {
        return;
    };
    let fracs = SuffixFracCases::new();
    let mut cases = limb_edges(&fracs.bounds);
    for r in SUFFIX_BITS {
        for j in [0, (1 << r) - 1] {
            for step in 0..3 {
                for m in 0..3 {
                    for multiple in [0, 1, 7] {
                        cases.push(fracs.near_edge(r, j, step, m, multiple));
                    }
                }
            }
        }
    }
    let spread = Cell::new([[[u64::MAX, 0]; 3]; 3]);
    on_edges(&cases, |cases| fracs.compare(&kernel, cases, &spread));
    for (n, plan) in fracs.plans.iter().enumerate() {
        let r = SUFFIX_BITS[n];
        for (m, [low, high]) in spread.get()[n].iter().enumerate() {
            let width = plan.widths[m];
            assert!(
                high - low >= width / 2,
                "r = {r}: the cases should spread over the range for BETA^{m}: {low}..={high} of {width}"
            );
        }
    }
}

/// The same on random limbs, and on values around a random edge of a range of the top r bits.
#[test]
fn limbs_suffix_fracs_on_random() {
    let Some(kernel) = limb_kernel("test_suffix_fracs") else {
        return;
    };
    let fracs = SuffixFracCases::new();
    let near_edge = (
        select(&SUFFIX_BITS[..]),
        any::<u64>(),
        0..3u8,
        0..3usize,
        select(&[0u8, 1, 7][..]),
    )
        .prop_map(|(r, j, step, m, multiple)| fracs.near_edge(r, j % (1 << r), step, m, multiple));
    let cases = prop_oneof![random_limbs(&fracs.bounds), near_edge];
    on_random(cases, |cases| {
        fracs.compare(&kernel, cases, &Cell::default())
    });
}

/// Runs `check` on the edge cases, all in one dispatch, and panics with its failure.
fn on_edges<T>(cases: &[T], check: impl Fn(&[T]) -> TestCaseResult) {
    if let Err(e) = check(cases) {
        panic!("{e}");
    }
}

/// Runs `check` on BATCHES batches of up to BATCH cases that proptest draws from `cases`, each
/// in one dispatch, and panics with the failure of the smallest batch that proptest shrinks a
/// failing one to.
fn on_random<S: Strategy>(cases: S, check: impl Fn(&[S::Value]) -> TestCaseResult) {
    let mut runner = TestRunner::new(Config {
        cases: BATCHES,
        // Not proptest's default of 4 per batch drawn, which stops with dozens of cases left:
        // enough to drop all but one case and shrink its limbs.
        max_shrink_iters: 2048,
        // No file of failing cases: the panic shows the case, and a test run writes no files.
        failure_persistence: None,
        ..Config::default()
    });
    match runner.run(&vec(cases, 1..=BATCH), |batch| check(&batch)) {
        Ok(()) => {}
        // Run again, because the reason proptest reports can be that of a larger batch it
        // failed on while shrinking.
        Err(TestError::Fail(_, batch)) => match check(&batch) {
            Err(e) => panic!(
                "{e}\n(cases in the smallest failing batch proptest found: {})",
                batch.len()
            ),
            Ok(()) => panic!("a batch of {} cases failed, then passed", batch.len()),
        },
        Err(e) => panic!("{e}"),
    }
}

/// Runs `test_<name>` of field_test.wgsl on every pair of [`field_edges`] and compares with
/// `reference(a, b, p)`.
fn field_on_edges(name: &str, reference: impl Fn(&BigUint, &BigUint, &BigUint) -> BigUint) {
    let Some(kernel) = field_kernel(name) else {
        return;
    };
    let edges = field_edges();
    on_edges(&all_pairs(&edges, &edges), |cases| {
        compare_field(&kernel, name, &reference, cases)
    });
}

/// The same on pairs of random field elements that proptest draws.
fn field_on_random(name: &str, reference: impl Fn(&BigUint, &BigUint, &BigUint) -> BigUint) {
    let Some(kernel) = field_kernel(name) else {
        return;
    };
    let p = big(&P);
    let value = any::<U256>().prop_map(move |x| limbs(&(big(&x) % &p)));
    on_random((value.clone(), value), |cases| {
        compare_field(&kernel, name, &reference, cases)
    });
}

/// `test_<name>` of field_test.wgsl, or `None` when there is no GPU.
fn field_kernel(name: &str) -> Option<Kernel<'static>> {
    let source = [shader::U256, shader::FIELD, KERNELS].join("\n");
    Some(Kernel::new(
        common::gpu()?,
        &source,
        &format!("test_{name}"),
        2,
    ))
}

/// Runs the kernel on the cases (a, b) and compares each with `reference(a, b, p)`.
fn compare_field(
    kernel: &Kernel,
    name: &str,
    reference: &impl Fn(&BigUint, &BigUint, &BigUint) -> BigUint,
    cases: &[(U256, U256)],
) -> TestCaseResult {
    let (a, b): (Vec<U256>, Vec<U256>) = cases.iter().copied().unzip();
    let got = kernel.run(
        &[a.as_flattened(), b.as_flattened()],
        a.len() * 8,
        a.len() as u32,
    );
    let p = big(&P);
    for (i, (x, y)) in cases.iter().enumerate() {
        let expected = limbs::<8>(&reference(&big(x), &big(y), &p));
        let got = &got[i * 8..i * 8 + 8];
        prop_assert!(
            got == expected,
            "{name}:\n  a        = {}\n  b        = {}\n  expected = {}\n  got      = {}",
            hex(x),
            hex(y),
            hex(&expected),
            hex(got),
        );
    }
    Ok(())
}

/// Runs `test_<name>` of limbs_test.wgsl on every pair of [`limb_edges`] within the limb bounds
/// and compares with `reference(a, b, p)`, where a and b are the values of the limbs.
fn limbs_on_edges(name: &str, reference: impl Fn(&BigUint, &BigUint, &BigUint) -> BigUint) {
    let bounds = fieldgen::limb_bounds();
    limb_pairs_on_edges(name, &bounds, &bounds, |x, y, _, p| reference(x, y, p));
}

/// The same on pairs of [`random_limbs`] within the limb bounds.
fn limbs_on_random(name: &str, reference: impl Fn(&BigUint, &BigUint, &BigUint) -> BigUint) {
    let bounds = fieldgen::limb_bounds();
    limb_pairs_on_random(name, &bounds, &bounds, |x, y, _, p| reference(x, y, p));
}

/// Runs `test_<name>` on every pair of the [`limb_edges`] within `a_bounds` and within
/// `b_bounds`, and compares with `reference(a, b, c, p)` (see [`compare_limbs`]).
fn limb_pairs_on_edges(
    name: &str,
    a_bounds: &[u64; N],
    b_bounds: &[u64; N],
    reference: impl Fn(&BigUint, &BigUint, &BigUint, &BigUint) -> BigUint,
) {
    let Some(kernel) = limb_kernel(&format!("test_{name}")) else {
        return;
    };
    let edges = all_pairs(&limb_edges(a_bounds), &limb_edges(b_bounds));
    on_edges(&edges, |cases| {
        compare_limbs(&kernel, name, &reference, cases)
    });
}

/// The same on pairs of [`random_limbs`] within `a_bounds` and within `b_bounds`.
fn limb_pairs_on_random(
    name: &str,
    a_bounds: &[u64; N],
    b_bounds: &[u64; N],
    reference: impl Fn(&BigUint, &BigUint, &BigUint, &BigUint) -> BigUint,
) {
    let Some(kernel) = limb_kernel(&format!("test_{name}")) else {
        return;
    };
    let cases = (random_limbs(a_bounds), random_limbs(b_bounds));
    on_random(cases, |cases| {
        compare_limbs(&kernel, name, &reference, cases)
    });
}

/// A kernel of limbs_test.wgsl, or `None` when there is no GPU.
fn limb_kernel(entry_point: &str) -> Option<Kernel<'static>> {
    let source = [shader::U256, shader::FIELD, LIMB_KERNELS].join("\n");
    Some(Kernel::new(common::gpu()?, &source, entry_point, 2))
}

/// Runs the kernel on the cases (a, b) and compares case i with `reference(a, b, c, p)`, where a
/// and b are the values of case i and c that of a at the other end (case n - 1 - i).
fn compare_limbs(
    kernel: &Kernel,
    name: &str,
    reference: &impl Fn(&BigUint, &BigUint, &BigUint, &BigUint) -> BigUint,
    cases: &[(Limbs, Limbs)],
) -> TestCaseResult {
    let (a, b): (Vec<Limbs>, Vec<Limbs>) = cases.iter().copied().unzip();
    let got = run_limbs(kernel, &a, &b);
    let p = big(&P);
    for (i, ((x, y), z)) in a.iter().zip(&b).zip(a.iter().rev()).enumerate() {
        let expected = limbs::<8>(&reference(&value(x), &value(y), &value(z), &p));
        let got = &got[i * 8..i * 8 + 8];
        prop_assert!(
            got == expected,
            "{name}:\n  a        = {x:?}\n  b        = {y:?}\n  expected = {}\n  got      = {}",
            hex(&expected),
            hex(got),
        );
    }
    Ok(())
}

/// Runs test_top_word on the cases, checks that each is the top word of the canonical value or
/// 1 below it, and marks in `gaps` which of the two came up.
fn compare_top_word(kernel: &Kernel, cases: &[Limbs], gaps: &Cell<[bool; 2]>) -> TestCaseResult {
    let got = run_limbs(kernel, cases, cases);
    let p = big(&P);
    let mut hit = gaps.get();
    for (i, x) in cases.iter().enumerate() {
        let top = limbs::<8>(&(value(x) % &p))[7];
        let gap = top.wrapping_sub(got[i * 8]) as usize;
        prop_assert!(gap < 2, "fe_top_word is {gap} below for {x:?}");
        hit[gap] = true;
    }
    gaps.set(hit);
    Ok(())
}

/// What the tests of fe_beta_top_words share.
struct BetaTopCases {
    bounds: [u64; N],
    p: BigUint,
    /// 1, BETA and BETA^2 mod p.
    powers: [BigUint; 3],
    /// The widths of the ranges for BETA * x and BETA^2 * x, then of the fine ones, in the order
    /// test_beta_top_words writes the ranges.
    widths: [u64; 4],
}

impl BetaTopCases {
    fn new() -> Self {
        let bounds = sub2_bounds();
        let plan = fieldgen::beta_top(&bounds);
        let p = big(&P);
        let beta = fieldgen::beta();
        let powers = [BigUint::from(1u8), beta.clone(), &beta * &beta % &p];
        let ([w1, w2], [f1, f2]) = (plan.widths, plan.fine_widths);
        Self {
            bounds,
            p,
            powers,
            widths: [w1, w2, f1, f2],
        }
    }

    /// The limbs of an x whose BETA^m * x (m = 1, 2) is just below (step 0), at (1) or just
    /// above (2) top * 2^224 mod p, with `multiple` p added to x.
    fn near_change(&self, top: u32, step: u8, m: usize, multiple: u8) -> Limbs {
        let p = &self.p;
        let t = ((BigUint::from(top) << 224) + p - 1u8 + step) % p;
        // x = t * BETA^-m = t * BETA^(3 - m) has BETA^m * x = t.
        let x = t * &self.powers[3 - m] % p;
        within(&self.bounds, fe_from(&(x + p * multiple)))
    }

    /// Runs test_beta_top_words on the cases, checks that each range holds the top word, and
    /// widens `spread` to where in the ranges the top words fall.
    fn compare(
        &self,
        kernel: &Kernel,
        cases: &[Limbs],
        spread: &Cell<[[u64; 2]; 4]>,
    ) -> TestCaseResult {
        let got = run_limbs(kernel, cases, cases);
        let mut seen = spread.get();
        for (i, x) in cases.iter().enumerate() {
            for (k, width) in self.widths.iter().enumerate() {
                let m = k % 2 + 1;
                let top = limbs::<8>(&(&self.powers[m] * value(x) % &self.p))[7];
                let gap = u64::from(top.wrapping_sub(got[i * 8 + k]));
                let range = if k < 2 { "range" } else { "fine range" };
                prop_assert!(
                    gap <= *width,
                    "the top word of BETA^{m} * x is {gap} into a {range} of {width} for {x:?}"
                );
                seen[k] = [seen[k][0].min(gap), seen[k][1].max(gap)];
            }
        }
        spread.set(seen);
        Ok(())
    }
}

/// What the tests of fe_suffix_fracs share.
struct SuffixFracCases {
    bounds: [u64; N],
    p: BigUint,
    /// 1, BETA and BETA^2 mod p.
    powers: [BigUint; 3],
    /// fieldgen's plans of fe_suffix_fracs_<r>, for each r of SUFFIX_BITS.
    plans: [fieldgen::SuffixFracs; 3],
}

impl SuffixFracCases {
    fn new() -> Self {
        let bounds = sub2_bounds();
        let p = big(&P);
        let beta = fieldgen::beta();
        let powers = [BigUint::from(1u8), beta.clone(), &beta * &beta % &p];
        let plans = SUFFIX_BITS.map(|r| fieldgen::suffix_fracs(&bounds, r));
        Self {
            bounds,
            p,
            powers,
            plans,
        }
    }

    /// The limbs of an x whose BETA^m * x = y (m = 0, 1, 2) has 2^-r y mod p just below
    /// (step 0), at (1) or just above (2) the edge between ranges j - 1 and j of the top r bits,
    /// with `multiple` p added to x.
    fn near_edge(&self, r: u32, j: u64, step: u8, m: usize, multiple: u8) -> Limbs {
        let p = &self.p;
        let m_r = BigUint::from(1u8) << r;
        let edge = (p * j + &m_r - 1u8) / &m_r;
        let z = (edge + p - 1u8 + step) % p;
        let y = z * &m_r % p;
        let x = y * &self.powers[(3 - m) % 3] % p;
        within(&self.bounds, fe_from(&(x + p * multiple)))
    }

    /// Runs test_suffix_fracs on the cases, checks that each range holds the fraction, and widens
    /// `spread` to where in the ranges the fractions fall.
    fn compare(
        &self,
        kernel: &Kernel,
        cases: &[Limbs],
        spread: &Cell<[[[u64; 2]; 3]; 3]>,
    ) -> TestCaseResult {
        let words: Vec<u32> = cases.iter().flat_map(fe_words).collect();
        let got = kernel.run(&[&words, &words], cases.len() * 9, cases.len() as u32);
        let mut seen = spread.get();
        for (i, x) in cases.iter().enumerate() {
            for (n, plan) in self.plans.iter().enumerate() {
                let r = SUFFIX_BITS[n];
                for (m, place) in seen[n].iter_mut().enumerate() {
                    let lo = got[i * 9 + 3 * n + m];
                    let y = &self.powers[m] * value(x) % &self.p;
                    let fraction =
                        u32::try_from(((&plan.t * y % &self.p) << 32) / &self.p).unwrap();
                    let gap = u64::from(fraction.wrapping_sub(lo));
                    let width = plan.widths[m];
                    prop_assert!(
                        gap <= width,
                        "r = {r}: the fraction of BETA^{m} * x is {gap} into a range of {width} for {x:?}"
                    );
                    *place = [place[0].min(gap), place[1].max(gap)];
                }
            }
        }
        spread.set(seen);
        Ok(())
    }
}

/// The bounds of fe_sub2_raw's difference.
fn sub2_bounds() -> [u64; N] {
    fieldgen::sub2_bounds(&fieldgen::limb_bounds())
}

/// Runs a kernel of limbs_test.wgsl on the cases (a[i], b[i]): 8 words of output for each.
fn run_limbs(kernel: &Kernel, a: &[Limbs], b: &[Limbs]) -> Vec<u32> {
    let words = |limbs: &[Limbs]| -> Vec<u32> { limbs.iter().flat_map(fe_words).collect() };
    kernel.run(&[&words(a), &words(b)], a.len() * 8, a.len() as u32)
}

/// Every pair of one of `a` and one of `b`.
fn all_pairs<T: Copy>(a: &[T], b: &[T]) -> Vec<(T, T)> {
    a.iter()
        .flat_map(|&x| b.iter().map(move |&y| (x, y)))
        .collect()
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

/// Random limbs within `bounds`: each 0, at its bound or anywhere between, a third of the time
/// each. Not uniform alone, with which limbs near their bounds, where sums overflow if anywhere,
/// would rarely come together.
fn random_limbs(bounds: &[u64; N]) -> impl Strategy<Value = Limbs> + Clone {
    let limbs: [_; N] = std::array::from_fn(|k| {
        let bound = bounds[k] as u32;
        prop_oneof![0..=bound, Just(0), Just(bound)]
    });
    limbs
}

/// Edge cases within `bounds`: zero, every limb at its bound, every other one, one at a time,
/// and a few values in exact limbs.
fn limb_edges(bounds: &[u64; N]) -> Vec<Limbs> {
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
    edges.into_iter().map(|fe| within(bounds, fe)).collect()
}

/// The exact 13-bit limbs of a value below 2^260.
fn fe_from(value: &BigUint) -> Limbs {
    std::array::from_fn(|k| {
        let limb = (value >> (BITS as usize * k)) & BigUint::from(fieldgen::MASK);
        u32::try_from(limb).unwrap()
    })
}

/// `fe`, after checking that its limbs are within `bounds`.
fn within(bounds: &[u64; N], fe: Limbs) -> Limbs {
    assert!(
        fe.iter().zip(bounds).all(|(&l, &b)| u64::from(l) <= b),
        "{fe:?} is not within the bounds"
    );
    fe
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
        // Around the 13-bit limbs of field_limbs.wgsl's fe_mul: one full limb, the start of the
        // top limb (bit 247), and a full top limb.
        pow2(13) - 1u8,
        pow2(247) - 1u8,
        pow2(247),
        pow2(256) - pow2(247),
        // Two of the few inputs whose inverse needs more than the 532 divsteps after which
        // fe_inv stops if it can (533 and 534; see EARLY_BATCHES in crates/fieldgen/src/inv.rs).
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

/// Try loose limbs for the slope and centre, including wrap at zero.
/// The shader also subtracts the top words of the generator as a table point.
#[test]
fn square_tops_cover_all_three_powers() {
    let Some(kernel) = limb_kernel("test_square_tops") else {
        return;
    };
    let p = big(&P);
    let beta = fieldgen::beta();
    let gx = BigUint::parse_bytes(
        b"79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798",
        16,
    )
    .unwrap();
    let compare = |cases: &[(Limbs, Limbs)]| -> TestCaseResult {
        let (slopes, centres): (Vec<_>, Vec<_>) = cases.iter().copied().unzip();
        let got = run_limbs(&kernel, &slopes, &centres);
        for ((slope, centre), result) in cases.iter().zip(got.as_chunks::<8>().0) {
            let mut x = (value(slope).pow(2) + 2u32 * &p - value(centre) % &p - &gx) % &p;
            for j in 0..3 {
                let top = limbs::<8>(&x)[7];
                prop_assert!(
                    top.wrapping_sub(result[j]) <= result[j + 3],
                    "missed power {j} of {x}"
                );
                x = x * &beta % &p;
            }
        }
        Ok(())
    };
    let bounds = fieldgen::limb_bounds();
    let edges = limb_edges(&bounds);
    on_edges(&all_pairs(&edges, &edges), compare);
    on_random((random_limbs(&bounds), random_limbs(&bounds)), compare);
}
