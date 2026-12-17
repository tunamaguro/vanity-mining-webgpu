//! fe_inv by safegcd (Bernstein and Yang, "Fast constant-time gcd computation and modular
//! inversion"), as libsecp256k1's constant-time modinv32 does it, on 14-bit limbs instead of
//! 30-bit ones so that WGSL needs nothing wider than i32. Unlike modinv32, it stops early once
//! g is 0 (see [`EARLY_BATCHES`]), so its time depends a little on the input.

use std::fmt::Write as _;

use num_bigint::BigUint;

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

/// p as coefficients of the 14-bit limbs, with only three that are not 0: p = 2^256 - 2^32 -
/// 977, and 2^32 and 2^256 are 4 bits into limbs 2 and 18. d and e add md * p with these
/// (-977 md to limb 0, -md << 4 to limb 2, md << 4 to limb 18) rather than with p's limbs,
/// which would take a multiplication by md for every limb. It is the same integer, so the
/// carried limbs come out the same.
fn p_sparse() -> [i64; IN] {
    let mut s = [0i64; IN];
    s[0] = -977;
    s[32 / IB as usize] -= 1 << (32 % IB);
    s[256 / IB as usize] += 1 << (256 % IB);
    debug_assert_eq!(
        s.iter()
            .enumerate()
            .map(|(k, &c)| num_bigint::BigInt::from(c) << (IB as usize * k))
            .sum::<num_bigint::BigInt>(),
        num_bigint::BigInt::from(p())
    );
    s
}

/// Limb j of an Fe (bits 13 j and up) starts in limb i of the 14-bit limbs, s bits in.
fn fe_limb_source(j: usize) -> (usize, u32) {
    let b = BITS as usize * j;
    (b / IB as usize, (b % IB as usize) as u32)
}

/// The WGSL of fe_inv.
pub fn fe_inv() -> String {
    let pl = p_limbs();
    let ps = p_sparse();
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
         // to make that division exact, as md * (2^256 - 2^32 - 977): terms on limbs 0, 2 and\n\
         // 18 only, not a multiplication by md on every limb.\n\
         // While the divsteps run, each row of the matrix is one i32, u + v * 2^16 and q + r * 2^16:\n\
         // a divstep only negates, adds, masks and doubles rows, which does both entries at once.\n\
         //\n\
         // f, g, d and e are signed, in limbs of {IB} bits rather than the 13 of an Fe (fewer\n\
         // batches, and fewer limbs): limbs 0..{} in [0, 2^{IB}), two to a word, and a signed limb {}\n\
         // in word {} of its own, as an i32.\n\
         //\n\
         // All the arithmetic is in i32, which holds every value. A step of a carry chain adds\n\
         // u * x + v * y for limbs x and y below 2^{IB} (less than 2^{two_ib} in size, as\n\
         // |u| + |v| <= 2^{STEPS}), for d and e 977 or 2^4 times md or me (less than\n\
         // 2^10 * 2^{ib_1}), and the carry (less than 2^16 in size): below 2^30 in size. The top\n\
         // limbs, the only signed ones, stay small: f and g are at most p in size, and d and e in\n\
         // (-2p, p), as\n\
         // libsecp256k1's doc/safegcd_implementation.md shows. Only the products with {p_inv}\n\
         // (p^-1 mod 2^{STEPS}) wrap, and only their low {IB} bits are used.\n\
         //\n\
         // At the end g = 0, f = +-1 and d = +-1/a, in (-2p, p).",
        BATCHES * STEPS,
        IN - 2,
        IN - 1,
        IN / 2,
        two_ib = 2 * IB,
        ib_1 = IB + 1,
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
        for (i, &p_i) in ps.iter().enumerate().take(limbs.end).skip(limbs.start) {
            let _ = writeln!(w, "        let {x}{i} = {};", limb(x, i));
            let _ = writeln!(w, "        let {y}{i} = {};", limb(y, i));
            for (c, [a, b]) in carries.iter().zip(rows) {
                let m = match *c {
                    "cd" => "md",
                    "ce" => "me",
                    _ => "",
                };
                // p_i is 0 or +-2^4 past limb 0 (see p_sparse).
                let extra = if m.is_empty() || p_i == 0 {
                    String::new()
                } else {
                    assert!(p_i.unsigned_abs().is_power_of_two());
                    let sign = if p_i < 0 { '-' } else { '+' };
                    format!(" {sign} ({m} << {}u)", p_i.trailing_zeros())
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
    let _ = writeln!(w, "        cd = (cd - {}i * md) >> {IB}u;", -ps[0]);
    let _ = writeln!(w, "        ce = (ce - {}i * me) >> {IB}u;", -ps[0]);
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
