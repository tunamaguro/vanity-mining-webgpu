// Arithmetic in secp256k1's base field: integers mod p, p = 2^256 - 2^32 - 977.
//
// Needs u256.wgsl in front of it. A field element is a U256 in [0, p): every function
// takes fully reduced values and returns a fully reduced value.
//
// Useful identity: 2^256 = p + 2^32 + 977, so 2^256 ≡ 2^32 + 977 (mod p).
//
// Check it with `cat u256.wgsl field.wgsl | naga --stdin-file-path field.wgsl`
// (in src/shaders), and the behaviour with `cargo test --test field`.

const P = U256(
    0xfffffc2fu, 0xfffffffeu, 0xffffffffu, 0xffffffffu,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
);

// (a + b) mod p
fn fe_add(a: U256, b: U256) -> U256 {
    let x = u256_add(a, b);
    let y = u256_sub(x.value, P);

    if x.carry == 1 {
        return y.value;
    } else if y.carry == 0 {
        return y.value;
    } else {
        return x.value;
    }
}

// (a - b) mod p
fn fe_sub(a: U256, b: U256) -> U256 {
    let x = u256_sub(a, b);
    let y = u256_add(x.value, P);
    if x.carry == 0 {
        return x.value;
    } else {
        return y.value;
    }
}

// c = 2^256 - p = 2^32 + 977: what is left over when one p is taken out of 2^256.
// As limbs (little-endian, so the low limb comes first): [977, 1, 0, 0, 0, 0, 0, 0].
const C = U256(0x3d1u, 1u, 0u, 0u, 0u, 0u, 0u, 0u);

// lo + hi * c, as 10 limbs.
//
// hi * c = hi * 977 + hi * 2^32, and multiplying by 2^32 only moves every limb up one place.
// The result is below 2^256 + 2^256 * 2^33 < 2^290, so 10 limbs are enough.
fn fold(lo: U256, hi: U256) -> array<u32, 10> {
    var t: array<u32, 10>;

    // t = lo + hi * 977 (like one row of u256_mul).
    var carry = 0u;
    for (var j = 0u; j < 8u; j++) {
        let r = mul_accumulate(hi[j], C[0], lo[j], carry);
        t[j] = r.x;
        carry = r.y;
    }
    t[8] = carry;

    // t += hi * 2^32: hi[j] is added one limb higher, at t[j + 1].
    carry = 0u;
    for (var j = 0u; j < 8u; j++) {
        let r = add_with_carry(t[j + 1u], hi[j], carry);
        t[j + 1u] = r.x;
        carry = r.y;
    }
    t[9] = carry;

    return t;
}

// x mod p, for any 512-bit x (not only products of reduced values).
//
// Write x = H * 2^256 + L. Since 2^256 = p + c, H * 2^256 = H * p + H * c, and H * p is a
// multiple of p, so x ≡ L + H * c (mod p). Repeating this shrinks x below 2^256.
fn fe_reduce(x: U512) -> U256 {
    // L is limbs 0..7 and H is limbs 8..15: just the two halves of x.
    let lo = U256(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
    let hi = U256(x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15]);

    // Fold 1: x ≡ L + H * c. H is 256 bits, so this is below 2^289:
    // the part above 256 bits, t[8] and t[9], is at most 33 bits.
    let t = fold(lo, hi);

    // Fold 2: the same with H = t[8], t[9]. Now H * c is below 2^66,
    // so the result is below 2^256 + 2^66: u[8] is 0 or 1 and u[9] is 0.
    let lo2 = U256(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
    let hi2 = U256(t[8], t[9], 0u, 0u, 0u, 0u, 0u, 0u);
    let u = fold(lo2, hi2);

    // Fold 3: if u[8] is 1, that 2^256 becomes one more c. The low part is below 2^66 in
    // that case, so adding c cannot carry again.
    var v = U256(u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]);
    if u[8] == 1u {
        v = u256_add(v, C).value;
    }

    // Now v < 2^256 = p + c, and c < p, so taking out p at most once lands in [0, p).
    let w = u256_sub(v, P);
    if w.carry == 0u {
        return w.value;
    }
    return v;
}

// (a * b) mod p
fn fe_mul(a: U256, b: U256) -> U256 {
    let x = u256_mul(a, b);
    return fe_reduce(x);
}

// (a * a) mod p
fn fe_sqr(a: U256) -> U256 {
    return fe_mul(a, a);
}

// The inverse of a, as a^(p - 2) mod p (Fermat's little theorem). fe_inv(0) = 0.
//
// p - 2 in binary is five runs of ones, of lengths 223, 22, 1, 2 and 1 (from the top), with
// zeros in between. The addition chain of libsecp256k1 builds x_k = a^(2^k - 1) for the
// lengths it needs, [1], [2], 3, 6, 9, 11, [22], 44, 88, 176, 220, [223], since
// x_(j+k) = x_j^(2^k) * x_k, and then shifts the runs into place: 255 squarings and 15
// multiplications instead of 256 and 249 bit by bit.
//
// Every step is t = t^(2^n) * m. They run as one loop with one fe_sqr and one fe_mul in it,
// because written out the 30 calls make the shader several times bigger once the compiler
// inlines them: much slower to compile, and slower to run on GPUs with small instruction
// caches.
fn fe_inv(a: U256) -> U256 {
    var t = a;
    var x2 = a;
    var x3 = a;
    var x22 = a;
    var x44 = a;
    for (var k = 0u; k < 15u; k++) {
        // Steps 5 to 8 double the run: x_2j = x_j^(2^j) * x_j.
        let before = t;
        var n = 0u;
        switch k {
            case 0u, 1u: { n = 1u; }        // x2 = a^2 * a, x3 = x2^2 * a
            case 2u, 3u, 10u, 13u: { n = 3u; } // x6, x9, x223 = x220^(2^3) * x3, tail
            case 4u, 14u: { n = 2u; }       // x11 = x9^(2^2) * x2, tail
            case 5u: { n = 11u; }           // x22
            case 6u: { n = 22u; }           // x44
            case 7u, 9u: { n = 44u; }       // x88, x220 = x176^(2^44) * x44
            case 8u: { n = 88u; }           // x176
            case 11u: { n = 23u; }          // x223 << 23, * x22
            default: { n = 5u; }            // 12: << 5, * a
        }
        for (var i = 0u; i < n; i++) {
            t = fe_sqr(t);
        }
        var m = a;
        switch k {
            case 2u, 3u, 10u: { m = x3; }
            case 4u, 13u: { m = x2; }
            case 5u, 6u, 7u, 8u: { m = before; }
            case 9u: { m = x44; }
            case 11u: { m = x22; }
            default: {}
        }
        t = fe_mul(t, m);
        switch k {
            case 0u: { x2 = t; }
            case 1u: { x3 = t; }
            case 5u: { x22 = t; }
            case 6u: { x44 = t; }
            default: {}
        }
    }
    return t;
}
