//! fe_inv by safegcd (Bernstein and Yang, "Fast constant-time gcd computation and modular
//! inversion"), as libsecp256k1's constant-time modinv32 does it, on 13-bit limbs instead of
//! 30-bit ones so that WGSL needs nothing wider than i32.
//!
//! [`reference`] runs the same steps on the CPU with every bound the WGSL relies on checked.

use std::fmt::Write as _;

use num_bigint::{BigInt, BigUint};

use super::{BITS, MASK, N, p};

/// Divsteps per batch: the matrix of a batch has |u| + |v| <= 2^STEPS and |q| + |r| <= 2^STEPS,
/// and dividing by 2^STEPS shifts out exactly one limb.
pub const STEPS: u32 = BITS;

/// Batches: 46 · 13 = 598 divsteps, and 590 are enough for any input below 2^256 with this
/// variant of divstep (zeta starting at -1, that is delta at 1/2; libsecp256k1 proves the
/// bound in doc/safegcd_implementation.md).
pub const BATCHES: u32 = 590u32.div_ceil(STEPS);

/// p^-1 mod 2^13.
fn p_inv() -> i64 {
    let p = p();
    let m = 1u64 << STEPS;
    let p_low = u64::try_from(&p % m).unwrap();
    (1..m).find(|x| (x * p_low) % m == 1).unwrap() as i64
}

/// p's exact limbs.
fn p_limbs() -> [i64; N] {
    let p = p();
    std::array::from_fn(|k| {
        i64::try_from((&p >> (BITS as usize * k)) & BigUint::from(MASK)).unwrap()
    })
}

/// The 13 divsteps of a batch on the low limbs f0 and g0: the new zeta and the matrix
/// (u, v, q, r), with u f0 + v g0 = f 2^13 and q f0 + r g0 = g 2^13 for the f and g after them.
///
/// The WGSL keeps each row of the matrix in one i32, u + v 2^16 and q + r 2^16: every step only
/// negates, adds, masks and doubles a row, which works on both entries at once (they stay within
/// 2^13 in size, so neither half spills into the other for good). This checks that the packed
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
fn value(l: &[i64; N]) -> BigInt {
    l.iter()
        .enumerate()
        .map(|(k, &x)| BigInt::from(x) << (BITS as usize * k))
        .sum()
}

/// What the generated fe_inv computes for the canonical x (exact limbs), with the ranges the
/// WGSL depends on asserted: every intermediate within i32, limbs 0..18 in [0, 2^13) and the
/// top limb within 16 bits signed (they are stored two to a word), and d, e in (-2p, p).
pub fn reference(x: &BigUint) -> BigUint {
    let p = p();
    let pl = p_limbs();
    let p_inv = p_inv();
    let limbs = |v: &BigUint| -> [i64; N] {
        std::array::from_fn(|k| {
            i64::try_from((v >> (BITS as usize * k)) & BigUint::from(MASK)).unwrap()
        })
    };
    let i32_range = |v: i64| {
        assert!(
            i64::from(i32::MIN) <= v && v <= i64::from(i32::MAX),
            "{v} leaves i32"
        )
    };
    let stored = |l: &[i64; N]| {
        assert!(l[..N - 1].iter().all(|&x| (0..1 << BITS).contains(&x)));
        assert!((-(1 << 15)..1 << 15).contains(&l[N - 1]));
    };
    let mut f = pl;
    let mut g = limbs(x);
    let mut d = [0i64; N];
    let mut e = [0i64; N];
    e[0] = 1;
    let mut zeta = -1;
    let (low, high) = (-2 * BigInt::from(p.clone()), BigInt::from(p.clone()));
    for _ in 0..BATCHES {
        let t;
        (zeta, t) = divsteps(zeta, f[0], g[0]);
        let [u, v, q, r] = t;
        // d, e.
        let sd = if d[N - 1] < 0 { -1 } else { 0 };
        let se = if e[N - 1] < 0 { -1 } else { 0 };
        let mut md = (u & sd) + (v & se);
        let mut me = (q & sd) + (r & se);
        let mut cd = u * d[0] + v * e[0];
        let mut ce = q * d[0] + r * e[0];
        // The WGSL multiplies by p_inv in wrapping i32; only the low 13 bits matter.
        md -= ((p_inv * cd + md) as i32 as i64) & MASK as i64;
        me -= ((p_inv * ce + me) as i32 as i64) & MASK as i64;
        cd += pl[0] * md;
        ce += pl[0] * me;
        i32_range(cd);
        i32_range(ce);
        assert_eq!(cd & MASK as i64, 0);
        assert_eq!(ce & MASK as i64, 0);
        cd >>= BITS;
        ce >>= BITS;
        let (mut nd, mut ne) = ([0i64; N], [0i64; N]);
        for i in 1..N {
            cd += u * d[i] + v * e[i] + pl[i] * md;
            ce += q * d[i] + r * e[i] + pl[i] * me;
            i32_range(cd);
            i32_range(ce);
            nd[i - 1] = cd & MASK as i64;
            ne[i - 1] = ce & MASK as i64;
            cd >>= BITS;
            ce >>= BITS;
        }
        nd[N - 1] = cd;
        ne[N - 1] = ce;
        // f, g.
        let mut cf = u * f[0] + v * g[0];
        let mut cg = q * f[0] + r * g[0];
        assert_eq!(cf & MASK as i64, 0);
        assert_eq!(cg & MASK as i64, 0);
        cf >>= BITS;
        cg >>= BITS;
        let (mut nf, mut ng) = ([0i64; N], [0i64; N]);
        for i in 1..N {
            cf += u * f[i] + v * g[i];
            cg += q * f[i] + r * g[i];
            i32_range(cf);
            i32_range(cg);
            nf[i - 1] = cf & MASK as i64;
            ng[i - 1] = cg & MASK as i64;
            cf >>= BITS;
            cg >>= BITS;
        }
        nf[N - 1] = cf;
        ng[N - 1] = cg;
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
    let sf = if f[N - 1] < 0 { -1 } else { 0 };
    let mut out = [0i64; N];
    let mut c = 0;
    for i in 0..N {
        let t = ((d[i] ^ sf) - sf) + 2 * pl[i] + c;
        i32_range(t);
        if i + 1 < N {
            out[i] = t & MASK as i64;
            c = t >> BITS;
        } else {
            out[i] = t;
        }
    }
    assert!(
        (0..1 << 15).contains(&out[N - 1]),
        "the result is positive and fits a limb"
    );
    let result = value(&out);
    BigUint::try_from(result).unwrap() % &p
}

/// The WGSL of fe_inv.
pub fn fe_inv() -> String {
    let pl = p_limbs();
    let p_inv = p_inv();
    let n = N;
    let mut w = String::new();
    let words = |l: &[i64; N]| -> String {
        (0..N / 2)
            .map(|k| format!("{:#x}u", l[2 * k] | (l[2 * k + 1] << 16)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let _ = writeln!(
        w,
        "// The inverse of a mod p (fe_inv(0) = 0), by safegcd (Bernstein and Yang), in the\n\
         // constant-time form of libsecp256k1's modinv32: {BATCHES} batches of {STEPS} divsteps \
         ({} >= 590,\n\
         // enough for any input below 2^256). A batch works out its divsteps on the low limbs of\n\
         // f and g alone, as a 2x2 matrix (u, v; q, r) with |u| + |v| and |q| + |r| at most 2^{STEPS},\n\
         // then applies it to f, g and to d, e (which keep d * a = f and e * a = g mod p), each\n\
         // divided by 2^{STEPS}: one limb shifted out. For d and e, a multiple of p is added first\n\
         // to make that division exact.\n\
         // While the divsteps run, each row of the matrix is one i32, u + v * 2^16 and q + r * 2^16:\n\
         // a divstep only negates, adds, masks and doubles rows, which does both entries at once.\n\
         //\n\
         // f, g, d and e are signed: limbs 0..18 in [0, 2^13) and a signed limb 19, two limbs to\n\
         // a word like an Fe (limb 19 in the high 16 bits of word 9, as two's complement). All\n\
         // the arithmetic is in i32; tests/fieldgen/inv.rs checks every bound on the CPU.\n\
         //\n\
         // At the end g = 0, f = +-1 and d = +-1/a, in (-2p, p).",
        BATCHES * STEPS
    );
    let _ = writeln!(w, "fn fe_inv(a: Fe) -> Fe {{");
    let _ = writeln!(w, "    var f = Fe({});", words(&pl));
    let _ = writeln!(w, "    var g = fe_from_u256(fe_to_u256(a));");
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
    // Limb k of a packed signed value.
    let limb = |name: &str, k: usize| -> String {
        let word = k / 2;
        if k == n - 1 {
            format!("bitcast<i32>({name}[{word}]) >> 16u")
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
                let _ = writeln!(w, "        let n{name}{} = {c} & {MASK}i;", i - 1);
                let _ = writeln!(w, "        {c} >>= {BITS}u;");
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
            let words: Vec<String> = (0..n / 2 - 1).map(|k| format!("w{name}{k}")).collect();
            let _ = writeln!(
                w,
                "        {name} = Fe({}, u32(n{name}{}) | (bitcast<u32>({c}) << 16u));",
                words.join(", "),
                n - 2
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
    let _ = writeln!(w, "        var cf = (u * f0 + v * g0) >> {BITS}u;");
    let _ = writeln!(w, "        var cg = (q * f0 + r * g0) >> {BITS}u;");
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
    let _ = writeln!(w, "        let sd = bitcast<i32>(d[{}]) >> 31u;", n / 2 - 1);
    let _ = writeln!(w, "        let se = bitcast<i32>(e[{}]) >> 31u;", n / 2 - 1);
    let _ = writeln!(w, "        var md = (u & sd) + (v & se);");
    let _ = writeln!(w, "        var me = (q & sd) + (r & se);");
    let _ = writeln!(w, "        let d0 = {};", limb("d", 0));
    let _ = writeln!(w, "        let e0 = {};", limb("e", 0));
    let _ = writeln!(w, "        var cd = u * d0 + v * e0;");
    let _ = writeln!(w, "        var ce = q * d0 + r * e0;");
    let _ = writeln!(w, "        md -= ({p_inv}i * cd + md) & {MASK}i;");
    let _ = writeln!(w, "        me -= ({p_inv}i * ce + me) & {MASK}i;");
    let _ = writeln!(w, "        cd = (cd + {}i * md) >> {BITS}u;", pl[0]);
    let _ = writeln!(w, "        ce = (ce + {}i * me) >> {BITS}u;", pl[0]);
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
    let _ = writeln!(w, "    let sf = bitcast<i32>(f[{}]) >> 31u;", n / 2 - 1);
    let _ = writeln!(w, "    var c = 0i;");
    let mut out = Vec::new();
    for (k, &p_k) in pl.iter().enumerate() {
        let limb = limb("d", k);
        let _ = writeln!(w, "    c += ((({limb}) ^ sf) - sf) + {}i;", 2 * p_k);
        if k + 1 < n {
            let _ = writeln!(w, "    let o{k} = u32(c & {MASK}i);");
            let _ = writeln!(w, "    c >>= {BITS}u;");
        } else {
            let _ = writeln!(w, "    let o{k} = u32(c);");
        }
        out.push(format!("o{k}"));
    }
    let packed: Vec<String> = out
        .chunks(2)
        .map(|pair| format!("{} | ({} << 16u)", pair[0], pair[1]))
        .collect();
    let _ = writeln!(w, "    return Fe({});", packed.join(", "));
    let _ = writeln!(w, "}}");
    w
}
