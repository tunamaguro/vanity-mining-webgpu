//! fe_mul, fe_sqr and fe_mul_wide on 64-bit integers, for `src/shaders/field_mul_int64.wgsl`.
//!
//! With `SHADER_INT64`, WGSL has u64, and the product of two u32 widened to u64 is one
//! 32 x 32 -> 64-bit multiply-add on GPUs that have one (NVIDIA's IMAD.WIDE). A word of an Fe,
//! limb 2i + limb (2i + 1) · 2^13, then goes into the product whole, as one of ten 26-bit limbs
//! (a little over 26 bits, as the 13-bit limbs are a little over 13): 100 partial products
//! instead of fe_mul's 300, and 55 instead of fe_sqr's 210, each added into a u64 column.
//!
//! Every value is tracked with an upper bound, like in the 32-bit functions: a u64 may not reach
//! 2^64 and a u32 may not reach 2^32, and the limbs returned must be within the limb bounds.

use std::fmt::Write as _;

use super::{BITS, FOLD_LOW, FOLD_SHIFT, N, WORDS, wide_bounds};

/// Bits of a word's limb: two 13-bit limbs.
const WB: u32 = 2 * BITS;
const WMASK: u128 = (1 << WB) - 1;

/// A WGSL expression, its type and an upper bound of its value.
#[derive(Clone)]
struct X {
    e: String,
    max: u128,
}

#[derive(Default)]
struct Body {
    out: String,
}

impl Body {
    /// `let name = e;` for a u32.
    fn u32(&mut self, name: impl Into<String>, e: String, max: u128) -> X {
        self.bind(name.into(), e, max, 32)
    }

    /// `let name = e;` for a u64.
    fn u64(&mut self, name: impl Into<String>, e: String, max: u128) -> X {
        self.bind(name.into(), e, max, 64)
    }

    fn bind(&mut self, name: String, e: String, max: u128, bits: u32) -> X {
        assert!(
            max < 1 << bits,
            "{name} = {e} can be up to {max}, more than {bits} bits"
        );
        let _ = writeln!(self.out, "    let {name} = {e};");
        X { e: name, max }
    }
}

/// The words of the Fe parameter `name` as u32 26-bit limbs (expressions, not bound), with
/// their bounds.
fn word_limbs(name: &str, bounds: &[u64; N]) -> Vec<X> {
    (0..WORDS)
        .map(|i| {
            let (lo, hi) = (u128::from(bounds[2 * i]), u128::from(bounds[2 * i + 1]));
            assert!(lo < 1 << 16 && hi < 1 << 16);
            X {
                e: format!("({name}[{i}] & 0xffffu) + (({name}[{i}] >> 16u) << {BITS}u)"),
                max: lo + (hi << BITS),
            }
        })
        .collect()
}

/// `let {prefix}{i} = u64(limb i);` for every limb.
fn widen(b: &mut Body, prefix: &str, limbs: &[X]) -> Vec<X> {
    limbs
        .iter()
        .enumerate()
        .map(|(i, l)| b.u64(format!("{prefix}{i}"), format!("u64({})", l.e), l.max))
        .collect()
}

/// Column k of a product: the sum of the terms, bound as `c{k}`.
fn column(b: &mut Body, k: usize, terms: &[(&X, &X)]) -> X {
    let e = terms
        .iter()
        .map(|(x, y)| format!("{} * {}", x.e, y.e))
        .collect::<Vec<_>>()
        .join(" + ");
    let max = terms.iter().map(|(x, y)| x.max * y.max).sum();
    b.u64(format!("c{k}"), e, max)
}

/// The 19 columns of a · b, for b within `b_bounds`.
fn mul_columns(b: &mut Body, a_bounds: &[u64; N], b_bounds: &[u64; N]) -> Vec<X> {
    let x = widen(b, "A", &word_limbs("a", a_bounds));
    let y = widen(b, "B", &word_limbs("b", b_bounds));
    (0..2 * WORDS - 1)
        .map(|k| {
            let terms: Vec<(&X, &X)> = (0..WORDS)
                .filter(|&i| k >= i && k - i < WORDS)
                .map(|i| (&x[i], &y[k - i]))
                .collect();
            column(b, k, &terms)
        })
        .collect()
}

/// The 19 columns of a · a: a_i · a_j and a_j · a_i once, as a_i · 2a_j, with 2a_j doubled in
/// 32 bits so that it still goes into the product as a u32.
fn sqr_columns(b: &mut Body, bounds: &[u64; N]) -> Vec<X> {
    let limbs = word_limbs("a", bounds);
    let x = widen(b, "A", &limbs);
    let doubled: Vec<X> = limbs
        .iter()
        .enumerate()
        .map(|(i, l)| {
            assert!(2 * l.max < 1 << 32);
            if i == 0 {
                l.clone() // not used
            } else {
                b.u64(format!("D{i}"), format!("u64(({}) << 1u)", l.e), 2 * l.max)
            }
        })
        .collect();
    (0..2 * WORDS - 1)
        .map(|k| {
            let mut terms: Vec<(&X, &X)> = (0..WORDS)
                .filter(|&i| k > 2 * i && k - i < WORDS)
                .map(|i| (&x[i], &doubled[k - i]))
                .collect();
            if k % 2 == 0 {
                terms.push((&x[k / 2], &x[k / 2]));
            }
            column(b, k, &terms)
        })
        .collect()
}

/// Reduces the columns and returns the Fe, with the bounds of its 13-bit limbs. Limb 10 + k
/// stands for 2^(260 + 26k) = (2^36 + 15632) · 2^(26k) (mod p): 15632 times it goes to limb k
/// and 2^10 times it to limb k + 1. The columns are too big for that, so first columns 10..18
/// are carried into 26-bit limbs h0..h8 and what is left above them (h9), those folded into
/// columns 0..9 and a limb 10 (u), the result carried again (r, with what passes limb 9 in s10),
/// and s10 folded in the same way; that leaves no limb over 26 bits but limb 3, which takes the
/// last carry.
fn reduce(b: &mut Body, c: &[X]) -> (String, [u64; N]) {
    let words = WORDS;
    assert_eq!(c.len(), 2 * words - 1);
    let m = format!("{WMASK:#x}u");
    let and = |x: &X| (format!("{} & u64({m})", x.e), x.max.min(WMASK));
    let shr = |x: &X| (format!("({} >> {WB}u)", x.e), x.max >> WB);
    let fold_low = u128::from(FOLD_LOW);
    let mut h = Vec::new();
    let mut t = c[words].clone();
    for k in 0..words - 1 {
        let (e, max) = and(&t);
        h.push(b.u64(format!("h{k}"), e, max));
        let (e, max) = shr(&t);
        t = match c.get(words + k + 1) {
            Some(next) => b.u64(
                format!("t{}", words + k + 1),
                format!("{e} + {}", next.e),
                max + next.max,
            ),
            None => b.u64(format!("h{}", words - 1), format!("{} >> {WB}u", t.e), max),
        };
    }
    h.push(t);
    let mut u = Vec::new();
    for k in 0..words {
        let mut e = format!("{} + {} * u64({FOLD_LOW}u)", c[k].e, h[k].e);
        let mut max = c[k].max + h[k].max * fold_low;
        if k > 0 {
            e += &format!(" + ({} << {FOLD_SHIFT}u)", h[k - 1].e);
            max += h[k - 1].max << FOLD_SHIFT;
        }
        u.push(b.u64(format!("u{k}"), e, max));
    }
    let last = &h[words - 1];
    u.push(b.u64(
        format!("u{words}"),
        format!("{} << {FOLD_SHIFT}u", last.e),
        last.max << FOLD_SHIFT,
    ));
    let mut r = Vec::new();
    let mut s = u[0].clone();
    for k in 0..words {
        let (e, max) = and(&s);
        r.push(b.u64(format!("r{k}"), e, max));
        let (e, max) = shr(&s);
        s = b.u64(
            format!("s{}", k + 1),
            format!("{e} + {}", u[k + 1].e),
            max + u[k + 1].max,
        );
    }
    let w0 = b.u64(
        "w0",
        format!("r0 + {} * u64({FOLD_LOW}u)", s.e),
        r[0].max + s.max * fold_low,
    );
    let w1 = b.u64(
        "w1",
        format!("r1 + ({} << {FOLD_SHIFT}u) + (w0 >> {WB}u)", s.e),
        r[1].max + (s.max << FOLD_SHIFT) + (w0.max >> WB),
    );
    let w2 = b.u64(
        "w2",
        format!("r2 + (w1 >> {WB}u)"),
        r[2].max + (w1.max >> WB),
    );
    let w3 = b.u64(
        "w3",
        format!("r3 + (w2 >> {WB}u)"),
        r[3].max + (w2.max >> WB),
    );
    let mut limbs = Vec::new();
    for (k, w) in [&w0, &w1, &w2].into_iter().enumerate() {
        limbs.push(b.u32(format!("l{k}"), format!("u32({}) & {m}", w.e), WMASK));
    }
    limbs.push(b.u32("l3", format!("u32({})", w3.e), w3.max));
    for (k, rk) in r.iter().enumerate().skip(4) {
        limbs.push(b.u32(format!("l{k}"), format!("u32({})", rk.e), rk.max));
    }
    let low = (1u128 << BITS) - 1;
    let mut bounds = [0; N];
    let mut words_out = Vec::new();
    for (k, l) in limbs.iter().enumerate() {
        bounds[2 * k] = l.max.min(low) as u64;
        bounds[2 * k + 1] = (l.max >> BITS) as u64;
        assert!(bounds[2 * k + 1] < 1 << 16);
        words_out.push(format!("({0} & {low}u) | (({0} >> {BITS}u) << 16u)", l.e));
    }
    (
        format!("    return Fe({});\n", words_out.join(", ")),
        bounds,
    )
}

/// The three functions, for limbs within `bounds`; asserts that they return limbs within them.
pub fn generate(bounds: &[u64; N]) -> String {
    let mut out = String::new();
    let check = |ret: [u64; N]| {
        assert!(
            (0..N).all(|k| ret[k] <= bounds[k]),
            "limbs {ret:?} out of the bounds {bounds:?}"
        );
    };
    let mut b = Body::default();
    let c = mul_columns(&mut b, bounds, &wide_bounds(bounds));
    let (ret, limbs) = reduce(&mut b, &c);
    check(limbs);
    let _ = write!(
        out,
        "// (a * b) mod p, for b within the limb bounds or from fe_add_wide or fe_sub_wide.\n\
         fn fe_mul(a: Fe, b: Fe) -> Fe {{\n{}{ret}}}\n\n",
        b.out
    );
    let mut b = Body::default();
    let c = sqr_columns(&mut b, bounds);
    let (ret, limbs) = reduce(&mut b, &c);
    check(limbs);
    let _ = write!(
        out,
        "// (a * a) mod p.\nfn fe_sqr(a: Fe) -> Fe {{\n{}{ret}}}\n\n",
        b.out
    );
    out.push_str(
        "// (a * b) mod p, for b from fe_add_wide or fe_sub_wide: fe_mul takes those already.\n\
         fn fe_mul_wide(a: Fe, b: Fe) -> Fe {\n    return fe_mul(a, b);\n}\n",
    );
    out
}
