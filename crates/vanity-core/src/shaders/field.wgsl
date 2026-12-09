// Arithmetic in secp256k1's base field: integers mod p, p = 2^256 - 2^32 - 977.
//
// Needs u256.wgsl in front of it. A field element is a U256 in [0, p): every function
// takes fully reduced values and returns a fully reduced value.
//
// Useful identity: 2^256 = p + 2^32 + 977, so 2^256 ≡ 2^32 + 977 (mod p).
//
// Check it with `cat u256.wgsl field.wgsl field_mul.wgsl | naga --stdin-file-path field.wgsl`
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

// fe_mul(a, b) = (a * b) mod p and fe_sqr(a) = (a * a) mod p are generated, in
// field_mul.wgsl (shader.rs appends it to this file).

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
