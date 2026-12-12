//! fe_inv by safegcd (Bernstein and Yang, "Fast constant-time gcd computation and modular
//! inversion"), as libsecp256k1's constant-time modinv32 does it, on 14-bit limbs instead of
//! 30-bit ones so that WGSL needs nothing wider than i32. Unlike modinv32, it stops early once
//! g is 0 (see [`EARLY_BATCHES`]), so its time depends a little on the input.
//!
//! [`reference`] runs the same steps on the CPU with every bound the WGSL relies on checked.

use std::fmt::Write as _;

use num_bigint::{BigInt, BigUint};

use super::{BITS, MASK, N, p};

/// Bits per limb of f, g, d and e. Wider than the 13 of an Fe: a batch of IB divsteps shifts out
/// one limb, so wider limbs mean fewer batches (and fewer limbs), and the products of a
/// matrix entry (up to 2^14) and a limb (below 2^14) stay far from 2^31.
const IB: u32 = 14;
/// Limbs of f, g, d and e: 19 · 14 = 266 bits, for values up to 2p in size and a sign.
const IN: usize = 19;
const IMASK: u64 = (1 << IB) - 1;

/// Divsteps per batch: the matrix of a batch has |u| + |v| <= 2^STEPS and |q| + |r| <= 2^STEPS,
/// and dividing by 2^STEPS shifts out exactly one limb.
pub const STEPS: u32 = IB;

/// Batches: 43 · 14 = 602 divsteps, and 590 are enough for any input below 2^256 with this
/// variant of divstep (zeta starting at -1, that is delta at 1/2; libsecp256k1 proves the
/// bound in doc/safegcd_implementation.md).
pub const BATCHES: u32 = 590u32.div_ceil(STEPS);

/// The batch after which fe_inv stops if g is 0 already. Random inputs need 517 divsteps on
/// average, and in 200000 tries at most 534; after 38 · 14 = 532, only about one in 30000 has
/// g left, and one warp of 32 in 1000 runs the last 5 batches. With g at 0, those would only
/// add multiples of p to d (and change e, which is not used).
pub const EARLY_BATCHES: u32 = 38;

/// p^-1 mod 2^STEPS.
fn p_inv() -> i64 {
    let p = p();
    let m = 1u64 << STEPS;
    let p_low = u64::try_from(&p % m).unwrap();
    (1..m).find(|x| (x * p_low) % m == 1).unwrap() as i64
}

/// p's exact limbs.
fn p_limbs() -> [i64; IN] {
    let p = p();
    std::array::from_fn(|k| {
        i64::try_from((&p >> (IB as usize * k)) & BigUint::from(IMASK)).unwrap()
    })
}

/// The STEPS divsteps of a batch on the low limbs f0 and g0: the new zeta and the matrix
/// (u, v, q, r), with u f0 + v g0 = f 2^STEPS and q f0 + r g0 = g 2^STEPS for the f and g after
/// them.
///
/// The WGSL keeps each row of the matrix in one i32, u + v 2^16 and q + r 2^16: every step only
/// negates, adds, masks and doubles a row, which works on both entries at once (they stay within
/// 2^STEPS in size, so neither half spills into the other for good). This checks that the packed
/// rows give the same matrix.
fn divsteps(mut zeta: i64, f0: i64, g0: i64) -> (i64, [i64; 4]) {
    let (mut u, mut v, mut q, mut r) = (1i64, 0i64, 0i64, 1i64);
    let (mut uv, mut qr) = (1i64, 1i64 << 16);
    let (mut f, mut g) = (f0, g0);
    let i32_range = |v: i64| assert!(i64::from(i32::MIN) <= v && v <= i64::from(i32::MAX));
    for _ in 0..STEPS {
        assert_eq!(f & 1, 1, "f stays odd");
        let c1 = if zeta < 0 { -1 } else { 0 };
        let c2 = -(g & 1);
        let x = (f ^ c1) - c1;
        let y = (u ^ c1) - c1;
        let z = (v ^ c1) - c1;
        let yz = (uv ^ c1) - c1;
        g += x & c2;
        q += y & c2;
        r += z & c2;
        qr += yz & c2;
        let c3 = c1 & c2;
        zeta = (zeta ^ c3) - 1;
        f += g & c3;
        u += q & c3;
        v += r & c3;
        uv += qr & c3;
        g >>= 1;
        u <<= 1;
        v <<= 1;
        uv <<= 1;
        i32_range(uv);
        i32_range(qr);
    }
    let bound = 1 << STEPS;
    assert!(u.abs() + v.abs() <= bound && q.abs() + r.abs() <= bound);
    // The WGSL's unpacking: the low half sign-extended, then the rest.
    let unpack = |packed: i64| {
        let low = i64::from(((packed as i32) << 16) >> 16);
        (low, (packed - low) >> 16)
    };
    assert_eq!(unpack(uv), (u, v));
    assert_eq!(unpack(qr), (q, r));
    (zeta, [u, v, q, r])
}

/// The value of signed limbs.
fn value(l: &[i64; IN]) -> BigInt {
    l.iter()
        .enumerate()
        .map(|(k, &x)| BigInt::from(x) << (IB as usize * k))
        .sum()
}

/// What the generated fe_inv computes for the canonical x (exact limbs), with the ranges the
/// WGSL depends on asserted: every intermediate within i32, limbs 0..17 in [0, 2^14) (they are
/// stored two to a word; the signed top limb has a word of its own), d, e in (-2p, p), and the
/// limbs of the Fe it returns.
pub fn reference(x: &BigUint) -> BigUint {
    let p = p();
    let pl = p_limbs();
    let p_inv = p_inv();
    let limbs = |v: &BigUint| -> [i64; IN] {
        std::array::from_fn(|k| {
            i64::try_from((v >> (IB as usize * k)) & BigUint::from(IMASK)).unwrap()
        })
    };
    let i32_range = |v: i64| {
        assert!(
            i64::from(i32::MIN) <= v && v <= i64::from(i32::MAX),
            "{v} leaves i32"
        )
    };
    let stored = |l: &[i64; IN]| {
        assert!(l[..IN - 1].iter().all(|&x| (0..1 << IB).contains(&x)));
        i32_range(l[IN - 1]);
    };
    let mut f = pl;
    let mut g = limbs(x);
    let mut d = [0i64; IN];
    let mut e = [0i64; IN];
    e[0] = 1;
    let mut zeta = -1;
    let (low, high) = (-2 * BigInt::from(p.clone()), BigInt::from(p.clone()));
    for batch in 0..BATCHES {
        if batch == EARLY_BATCHES && value(&g) == BigInt::from(0) {
            break;
        }
        let t;
        (zeta, t) = divsteps(zeta, f[0], g[0]);
        let [u, v, q, r] = t;
        // d, e.
        let sd = if d[IN - 1] < 0 { -1 } else { 0 };
        let se = if e[IN - 1] < 0 { -1 } else { 0 };
        let mut md = (u & sd) + (v & se);
        let mut me = (q & sd) + (r & se);
        let mut cd = u * d[0] + v * e[0];
        let mut ce = q * d[0] + r * e[0];
        // The WGSL multiplies by p_inv in wrapping i32; only the low 13 bits matter.
        md -= ((p_inv * cd + md) as i32 as i64) & IMASK as i64;
        me -= ((p_inv * ce + me) as i32 as i64) & IMASK as i64;
        cd += pl[0] * md;
        ce += pl[0] * me;
        i32_range(cd);
        i32_range(ce);
        assert_eq!(cd & IMASK as i64, 0);
        assert_eq!(ce & IMASK as i64, 0);
        cd >>= IB;
        ce >>= IB;
        let (mut nd, mut ne) = ([0i64; IN], [0i64; IN]);
        for i in 1..IN {
            cd += u * d[i] + v * e[i] + pl[i] * md;
            ce += q * d[i] + r * e[i] + pl[i] * me;
            i32_range(cd);
            i32_range(ce);
            nd[i - 1] = cd & IMASK as i64;
            ne[i - 1] = ce & IMASK as i64;
            cd >>= IB;
            ce >>= IB;
        }
        nd[IN - 1] = cd;
        ne[IN - 1] = ce;
        // f, g.
        let mut cf = u * f[0] + v * g[0];
        let mut cg = q * f[0] + r * g[0];
        assert_eq!(cf & IMASK as i64, 0);
        assert_eq!(cg & IMASK as i64, 0);
        cf >>= IB;
        cg >>= IB;
        let (mut nf, mut ng) = ([0i64; IN], [0i64; IN]);
        for i in 1..IN {
            cf += u * f[i] + v * g[i];
            cg += q * f[i] + r * g[i];
            i32_range(cf);
            i32_range(cg);
            nf[i - 1] = cf & IMASK as i64;
            ng[i - 1] = cg & IMASK as i64;
            cf >>= IB;
            cg >>= IB;
        }
        nf[IN - 1] = cf;
        ng[IN - 1] = cg;
        (d, e, f, g) = (nd, ne, nf, ng);
        for l in [&d, &e, &f, &g] {
            stored(l);
        }
        for l in [&d, &e] {
            let v = value(l);
            assert!(low < v && v < high, "d, e leave (-2p, p)");
        }
    }
    assert!(value(&g) == BigInt::from(0), "g reaches 0");
    let f_value = value(&f);
    assert!(f_value == BigInt::from(1) || f_value == BigInt::from(-1) || *x == BigUint::from(0u8));
    // Normalize: d times the sign of f, plus 2p, carried.
    let sf = if f[IN - 1] < 0 { -1 } else { 0 };
    let mut out = [0i64; IN];
    let mut c = 0;
    for i in 0..IN {
        let t = ((d[i] ^ sf) - sf) + 2 * pl[i] + c;
        i32_range(t);
        if i + 1 < IN {
            out[i] = t & IMASK as i64;
            c = t >> IB;
        } else {
            out[i] = t;
        }
    }
    // d times the sign of f is in (-2p, 2p), so this is in (0, 4p), below 2^258: the top limb
    // holds bits 252 and up.
    assert!(
        (0..1 << 6).contains(&out[IN - 1]),
        "the result is positive and below 2^258"
    );
    // The Fe's 13-bit limbs, cut out of the 14-bit ones as the WGSL does.
    let fe: Vec<i64> = (0..N)
        .map(|j| {
            let (i, s) = fe_limb_source(j);
            let mut t = out[i] >> s;
            if s + BITS > IB {
                t |= out[i + 1] << (IB - s);
            }
            if j + 1 < N { t & MASK as i64 } else { t }
        })
        .collect();
    assert!(
        fe[N - 1] < 1 << 11,
        "the top limb of the Fe is within its bound"
    );
    let result: BigInt = fe
        .iter()
        .enumerate()
        .map(|(j, &t)| BigInt::from(t) << (BITS as usize * j))
        .sum();
    assert_eq!(result, value(&out));
    BigUint::try_from(result).unwrap() % &p
}

/// Limb j of an Fe (bits 13 j and up) starts in limb i of the 14-bit limbs, s bits in.
fn fe_limb_source(j: usize) -> (usize, u32) {
    let b = BITS as usize * j;
    (b / IB as usize, (b % IB as usize) as u32)
}

/// The WGSL of fe_inv.
pub fn fe_inv() -> String {
    let pl = p_limbs();
    let p_inv = p_inv();
    let n = IN;
    // inv_limbs first, then fe_inv.
    let mut w = inv_limbs();
    w.push('\n');
    // Limbs 0..17 two to a word, and the top limb in a word of its own.
    let words = |l: &[i64; IN]| -> String {
        (0..IN / 2)
            .map(|k| format!("{:#x}u", l[2 * k] | (l[2 * k + 1] << 16)))
            .chain([format!("{:#x}u", l[IN - 1])])
            .collect::<Vec<_>>()
            .join(", ")
    };
    let _ = writeln!(
        w,
        "// The inverse of a mod p (fe_inv(0) = 0), by safegcd (Bernstein and Yang), in the\n\
         // form of libsecp256k1's modinv32: {BATCHES} batches of {STEPS} divsteps ({} >= 590, enough\n\
         // for any input below 2^256), but it stops after {EARLY_BATCHES} if g is 0 by then, as it\n\
         // almost always is (see EARLY_BATCHES in crates/fieldgen/src/inv.rs).\n\
         // A batch works out its divsteps on the low limbs of f and g alone, as a 2x2 matrix\n\
         // (u, v; q, r) with |u| + |v| and |q| + |r| at most 2^{STEPS}, then applies it to f, g\n\
         // and to d, e (which keep d * a = f and e * a = g mod p), each\n\
         // divided by 2^{STEPS}: one limb shifted out. For d and e, a multiple of p is added first\n\
         // to make that division exact.\n\
         // While the divsteps run, each row of the matrix is one i32, u + v * 2^16 and q + r * 2^16:\n\
         // a divstep only negates, adds, masks and doubles rows, which does both entries at once.\n\
         //\n\
         // f, g, d and e are signed, in limbs of {IB} bits rather than the 13 of an Fe (fewer\n\
         // batches, and fewer limbs): limbs 0..{} in [0, 2^{IB}), two to a word, and a signed limb {}\n\
         // in word {} of its own, as an i32. All the arithmetic is in i32; crates/fieldgen/src/inv.rs\n\
         // checks every bound on the CPU.\n\
         //\n\
         // At the end g = 0, f = +-1 and d = +-1/a, in (-2p, p).",
        BATCHES * STEPS,
        IN - 2,
        IN - 1,
        IN / 2
    );
    let _ = writeln!(w, "fn fe_inv(a: Fe) -> Fe {{");
    let _ = writeln!(w, "    var f = Fe({});", words(&pl));
    let _ = writeln!(w, "    var g = inv_limbs(fe_to_u256(a));");
    let _ = writeln!(w, "    var d = Fe();");
    let _ = writeln!(w, "    var e = Fe(1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);");
    let _ = writeln!(w, "    var zeta = -1i;");
    // One divstep on (fl, gl) with the rows of the matrix packed as uv = u + v * 2^16 and
    // qr = q + r * 2^16 (see `divsteps`), in variables with these names.
    let divstep = |w: &mut String, indent: &str, [fl, gl, uv, qr]: [&str; 4], comments: bool| {
        for line in [
            "// -1 if zeta < 0, and -1 if g is odd.".to_string(),
            "let c1 = zeta >> 31u;".to_string(),
            format!("let c2 = -({gl} & 1i);"),
            "// If zeta < 0, (f, u, v) negated.".to_string(),
            format!("let x = ({fl} ^ c1) - c1;"),
            format!("let y = ({uv} ^ c1) - c1;"),
            "// If g is odd, add them to (g, q, r).".to_string(),
            format!("{gl} += x & c2;"),
            format!("{qr} += y & c2;"),
            "// If both, zeta becomes -zeta - 2 (else zeta - 1), and the new (g, q, r) goes into"
                .to_string(),
            "// (f, u, v), which swaps them with the old ones, negated.".to_string(),
            "let c3 = c1 & c2;".to_string(),
            "zeta = (zeta ^ c3) - 1i;".to_string(),
            format!("{fl} += {gl} & c3;"),
            format!("{uv} += {qr} & c3;"),
            format!("{gl} >>= 1u;"),
            format!("{uv} <<= 1u;"),
        ] {
            if comments || !line.starts_with("//") {
                let _ = writeln!(w, "{indent}{line}");
            }
        }
    };
    // The entries of the packed rows `uv` and `qr`, as (u, v, q, r) with these names: the low
    // half sign-extended, then the rest.
    let unpack = |w: &mut String, indent: &str, [uv, qr]: [&str; 2], [u, v, q, r]: [&str; 4]| {
        for (packed, low, high) in [(uv, u, v), (qr, q, r)] {
            let _ = writeln!(w, "{indent}{low} = ({packed} << 16u) >> 16u;");
            let _ = writeln!(w, "{indent}{high} = ({packed} - {low}) >> 16u;");
        }
    };
    let _ = writeln!(
        w,
        "    // The divsteps of the first batch, on the low limbs. Each batch below applies its"
    );
    let _ = writeln!(
        w,
        "    // matrix (u, v; q, r) and works out the next batch's (uv2, qr2) on the way:"
    );
    let _ = writeln!(
        w,
        "    // those divsteps only need the new low limbs of f and g, and form a long chain of"
    );
    let _ = writeln!(
        w,
        "    // dependent instructions, which the rest of the update can run alongside. (After"
    );
    let _ = writeln!(w, "    // the last batch, the next matrix goes unused.)");
    let _ = writeln!(w, "    var uv = 1i;");
    let _ = writeln!(w, "    var qr = 0x10000i;");
    let _ = writeln!(w, "    var fl = i32(f[0] & 0xffffu);");
    let _ = writeln!(w, "    var gl = i32(g[0] & 0xffffu);");
    let _ = writeln!(w, "    for (var step = 0u; step < {STEPS}u; step++) {{");
    divstep(&mut w, "        ", ["fl", "gl", "uv", "qr"], true);
    let _ = writeln!(w, "    }}");
    let _ = writeln!(w, "    var u: i32;");
    let _ = writeln!(w, "    var v: i32;");
    let _ = writeln!(w, "    var q: i32;");
    let _ = writeln!(w, "    var r: i32;");
    unpack(&mut w, "    ", ["uv", "qr"], ["u", "v", "q", "r"]);
    let _ = writeln!(
        w,
        "    for (var batch = 0u; batch < {BATCHES}u; batch++) {{"
    );
    let _ = writeln!(
        w,
        "        // After {EARLY_BATCHES} batches g is 0 but for about one input in 30000, and the\n\
         \x20       // last batches would only add multiples of p to d."
    );
    let g_words = (0..IN.div_ceil(2))
        .map(|k| format!("g[{k}]"))
        .collect::<Vec<_>>()
        .join(" | ");
    let _ = writeln!(
        w,
        "        if batch == {EARLY_BATCHES}u && ({g_words}) == 0u {{\n            break;\n        }}"
    );
    // Limb k of a packed signed value (the top limb is a word of its own).
    let limb = |name: &str, k: usize| -> String {
        let word = k / 2;
        if k == n - 1 {
            format!("bitcast<i32>({name}[{word}])")
        } else if k.is_multiple_of(2) {
            format!("i32({name}[{word}] & 0xffffu)")
        } else {
            format!("i32({name}[{word}] >> 16u)")
        }
    };
    // Each limb is unpacked where it is used, and each new word packed as soon as both its limbs
    // are there, so that only a few limbs are alive at a time (on the UHD 770, unpacking all
    // 80 first was a third slower).
    let update = |w: &mut String,
                  (x, y): (&str, &str),
                  carries: [&str; 2],
                  rows: [[&str; 2]; 2],
                  limbs: std::ops::Range<usize>| {
        for (i, &p_i) in pl.iter().enumerate().take(limbs.end).skip(limbs.start) {
            let _ = writeln!(w, "        let {x}{i} = {};", limb(x, i));
            let _ = writeln!(w, "        let {y}{i} = {};", limb(y, i));
            for (c, [a, b]) in carries.iter().zip(rows) {
                let extra = match *c {
                    "cd" => format!(" + {p_i}i * md"),
                    "ce" => format!(" + {p_i}i * me"),
                    _ => String::new(),
                };
                let _ = writeln!(w, "        {c} += {a} * {x}{i} + {b} * {y}{i}{extra};");
            }
            for (c, name) in carries.iter().zip([x, y]) {
                let _ = writeln!(w, "        let n{name}{} = {c} & {IMASK}i;", i - 1);
                let _ = writeln!(w, "        {c} >>= {IB}u;");
            }
            if i.is_multiple_of(2) {
                for name in [x, y] {
                    let k = i / 2 - 1;
                    let _ = writeln!(
                        w,
                        "        let w{name}{k} = u32(n{name}{}) | (u32(n{name}{}) << 16u);",
                        2 * k,
                        2 * k + 1
                    );
                }
            }
        }
        if limbs.end < n {
            return;
        }
        for (c, name) in carries.iter().zip([x, y]) {
            let words: Vec<String> = (0..n / 2).map(|k| format!("w{name}{k}")).collect();
            let _ = writeln!(
                w,
                "        {name} = Fe({}, bitcast<u32>({c}));",
                words.join(", ")
            );
        }
    };
    let _ = writeln!(
        w,
        "        // f, g = (u f + v g, q f + r g) / 2^{STEPS}, exact by the divsteps. First the low"
    );
    let _ = writeln!(
        w,
        "        // limbs, which the next batch's divsteps start from."
    );
    let _ = writeln!(w, "        let f0 = {};", limb("f", 0));
    let _ = writeln!(w, "        let g0 = {};", limb("g", 0));
    let _ = writeln!(w, "        var cf = (u * f0 + v * g0) >> {IB}u;");
    let _ = writeln!(w, "        var cg = (q * f0 + r * g0) >> {IB}u;");
    update(
        &mut w,
        ("f", "g"),
        ["cf", "cg"],
        [["u", "v"], ["q", "r"]],
        1..2,
    );
    let _ = writeln!(w, "        // The next batch's divsteps.");
    let _ = writeln!(w, "        var uv2 = 1i;");
    let _ = writeln!(w, "        var qr2 = 0x10000i;");
    let _ = writeln!(w, "        fl = nf0;");
    let _ = writeln!(w, "        gl = ng0;");
    for _ in 0..STEPS {
        let _ = writeln!(w, "        {{");
        divstep(&mut w, "            ", ["fl", "gl", "uv2", "qr2"], false);
        let _ = writeln!(w, "        }}");
    }
    let _ = writeln!(
        w,
        "        // d, e = (u d + v e + md p, q d + r e + me p) / 2^{STEPS}: md and me start with"
    );
    let _ = writeln!(
        w,
        "        // the matrix entries for the operands that are negative, which keeps d and e above"
    );
    let _ = writeln!(
        w,
        "        // -2p, and are then set mod 2^{STEPS} to clear the low limb ({p_inv} = p^-1 mod 2^{STEPS})."
    );
    let _ = writeln!(w, "        let sd = bitcast<i32>(d[{}]) >> 31u;", n / 2);
    let _ = writeln!(w, "        let se = bitcast<i32>(e[{}]) >> 31u;", n / 2);
    let _ = writeln!(w, "        var md = (u & sd) + (v & se);");
    let _ = writeln!(w, "        var me = (q & sd) + (r & se);");
    let _ = writeln!(w, "        let d0 = {};", limb("d", 0));
    let _ = writeln!(w, "        let e0 = {};", limb("e", 0));
    let _ = writeln!(w, "        var cd = u * d0 + v * e0;");
    let _ = writeln!(w, "        var ce = q * d0 + r * e0;");
    let _ = writeln!(w, "        md -= ({p_inv}i * cd + md) & {IMASK}i;");
    let _ = writeln!(w, "        me -= ({p_inv}i * ce + me) & {IMASK}i;");
    let _ = writeln!(w, "        cd = (cd + {}i * md) >> {IB}u;", pl[0]);
    let _ = writeln!(w, "        ce = (ce + {}i * me) >> {IB}u;", pl[0]);
    update(
        &mut w,
        ("d", "e"),
        ["cd", "ce"],
        [["u", "v"], ["q", "r"]],
        1..n,
    );
    let _ = writeln!(w, "        // The rest of f and g.");
    update(
        &mut w,
        ("f", "g"),
        ["cf", "cg"],
        [["u", "v"], ["q", "r"]],
        2..n,
    );
    unpack(&mut w, "        ", ["uv2", "qr2"], ["u", "v", "q", "r"]);
    let _ = writeln!(w, "    }}");
    let _ = writeln!(
        w,
        "    // 1/a = d * f (f = +-1): d, negated if f < 0, plus 2p to make it positive, carried."
    );
    let _ = writeln!(w, "    let sf = bitcast<i32>(f[{}]) >> 31u;", n / 2);
    let _ = writeln!(
        w,
        "    // The result goes into the {BITS}-bit limbs of an Fe, each cut out of the {IB}-bit ones as soon"
    );
    let _ = writeln!(
        w,
        "    // as they are there, and packed two to a word (the top limb takes the rest)."
    );
    // Fe limb j, and the last of the IB-bit limbs it needs.
    let fe: Vec<(String, usize)> = (0..N)
        .map(|j| {
            let (i, s) = fe_limb_source(j);
            let high = (s + BITS > IB).then(|| format!("o{} << {}u", i + 1, IB - s));
            let last = i + usize::from(high.is_some());
            let t = bits_from(&format!("o{i}"), s, high);
            let t = if j + 1 < N {
                format!("({})", masked(&t, MASK))
            } else {
                format!("({t})")
            };
            (t, last)
        })
        .collect();
    let _ = writeln!(w, "    var c = 0i;");
    let mut packed = 0;
    for (k, &p_k) in pl.iter().enumerate() {
        let limb = limb("d", k);
        let _ = writeln!(w, "    c += ((({limb}) ^ sf) - sf) + {}i;", 2 * p_k);
        if k + 1 < n {
            let _ = writeln!(w, "    let o{k} = u32(c & {IMASK}i);");
            let _ = writeln!(w, "    c >>= {IB}u;");
        } else {
            let _ = writeln!(w, "    let o{k} = u32(c);");
        }
        while packed < N / 2 && fe[2 * packed].1.max(fe[2 * packed + 1].1) <= k {
            let _ = writeln!(
                w,
                "    let r{packed} = {} | ({} << 16u);",
                fe[2 * packed].0,
                fe[2 * packed + 1].0
            );
            packed += 1;
        }
    }
    let words: Vec<String> = (0..N / 2).map(|m| format!("r{m}")).collect();
    let _ = writeln!(w, "    return Fe({});", words.join(", "));
    let _ = writeln!(w, "}}");
    w
}

/// WGSL for the bits of `low` from bit `shift` up, with `high` (already shifted into place)
/// or-ed in.
fn bits_from(low: &str, shift: u32, high: Option<String>) -> String {
    let low = if shift == 0 {
        low.to_string()
    } else {
        format!("{low} >> {shift}u")
    };
    match high {
        Some(high) if shift == 0 => format!("{low} | ({high})"),
        Some(high) => format!("({low}) | ({high})"),
        None => low,
    }
}

/// `t & mask` in WGSL, with parentheses around t if it needs them.
fn masked(t: &str, mask: u64) -> String {
    if t.contains(' ') {
        format!("({t}) & {mask}u")
    } else {
        format!("{t} & {mask}u")
    }
}

/// The WGSL of inv_limbs: the limbs of a U256 in the form fe_inv keeps f, g, d and e in.
fn inv_limbs() -> String {
    let mut w = String::new();
    let _ = writeln!(
        w,
        "// a in the limbs of fe_inv: {IN} limbs of {IB} bits, limbs 0..{} two to a word and limb {}\n\
         // in word {} of its own.",
        IN - 2,
        IN - 1,
        IN / 2
    );
    let _ = writeln!(w, "fn inv_limbs(a: U256) -> Fe {{");
    for i in 0..IN {
        let b = IB as usize * i;
        let (word, s) = (b / 32, b % 32);
        let high = (s + IB as usize > 32 && word + 1 < 8)
            .then(|| format!("a[{}] << {}u", word + 1, 32 - s));
        let t = bits_from(&format!("a[{word}]"), s as u32, high);
        if b + IB as usize > 256 {
            // The top limb: the bits that are left.
            let _ = writeln!(w, "    let l{i} = {t};");
        } else {
            let _ = writeln!(w, "    let l{i} = {};", masked(&t, IMASK));
        }
    }
    let words: Vec<String> = (0..IN / 2)
        .map(|k| format!("l{} | (l{} << 16u)", 2 * k, 2 * k + 1))
        .chain([format!("l{}", IN - 1)])
        .collect();
    let _ = writeln!(w, "    return Fe({});", words.join(", "));
    let _ = writeln!(w, "}}");
    w
}
