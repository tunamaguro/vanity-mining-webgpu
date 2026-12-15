// Arithmetic in secp256k1's base field: integers mod p, p = 2^256 - 2^32 - 977.
//
// Needs u256.wgsl in front of it, and field_limbs.wgsl after it (shader.rs appends it). A
// field element is an Fe: 20 limbs of 13 bits, kept loose between operations (see
// field_limbs.wgsl, which has fe_sub, fe_mul, fe_sqr, fe_inv and the conversions to
// and from U256). fe_to_u256 gives the canonical value in [0, p).
//
// Useful identity: 2^256 = p + 2^32 + 977, so 2^256 ≡ 2^32 + 977 (mod p).
//
// Check it with `cat u256.wgsl field.wgsl field_limbs.wgsl | naga --stdin-file-path field.wgsl`
// (in src/shaders), and the behaviour with `cargo test --test field`.

const P = U256(
    0xfffffc2fu, 0xfffffffeu, 0xffffffffu, 0xffffffffu,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
);

// c = 2^256 - p = 2^32 + 977: what is left over when one p is taken out of 2^256.
// As limbs (little-endian, so the low limb comes first): [977, 1, 0, 0, 0, 0, 0, 0].
const C = U256(0x3d1u, 1u, 0u, 0u, 0u, 0u, 0u, 0u);

// (-a - b) mod p for canonical a and b (below p), on the canonical values.
// (For a = b = 0 it gives p, not 0; no point has x = 0.)
//
// p = 2^256 - c, and 2^256 - 1 - a is ~a, with no borrows. So r = ~a - b is
// 2^256 - 1 - a - b, plus 2^256 if a + b passes 2^256 (then r borrowed), and
// p - a - b = r - (c - 1). When that is below 0 (r borrowed, or r < c - 1, that is
// a + b > p), adding p gives 2p - a - b = r - (2c - 1) (mod 2^256). Only the low two words
// of r see the small constant c - 1 or 2c - 1: past them, a borrow is rare (r's low 64
// bits below 2c). One full subtraction instead of the three of p - a - b and a fold.
fn u256_neg_sum(a: U256, b: U256) -> U256 {
    let r = u256_sub(U256(~a[0], ~a[1], ~a[2], ~a[3], ~a[4], ~a[5], ~a[6], ~a[7]), b);
    var x = r.value;
    let k = r.carry;
    // c - 1 = 0x1_000003d0, 2c - 1 = 0x2_000007a1.
    let s0 = sub_with_borrow(x[0], select(0x3d0u, 0x7a1u, k == 1u), 0u);
    let s1 = sub_with_borrow(x[1], 1u + k, s0.y);
    x[0] = s0.x;
    x[1] = s1.x;
    // Rare: the borrow goes on into word 2.
    if s1.y != 0u {
        let rest = u256_sub(x, U256(0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u));
        x = rest.value;
        // It went all the way: r was below c - 1 (and did not borrow), so a + b > p, and c
        // more comes off.
        if rest.carry != 0u {
            x = u256_sub(x, C).value;
        }
    }
    return x;
}
