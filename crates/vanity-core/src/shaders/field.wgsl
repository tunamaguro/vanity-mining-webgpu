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

// (-a - b) mod p for canonical a and b. For (0, 0) it gives p. No point has x = 0.
fn u256_neg_sum(a: U256, b: U256) -> U256 {
    // With U = 2^256 and c = U - p, r = k*U - 1 - a - b.
    // Subtract k*c - 1 to get k*p - a - b, normally in [0,p).
    let na = U256(~a[0], ~a[1], ~a[2], ~a[3], ~a[4], ~a[5], ~a[6], ~a[7]);
    let r = u256_sub(na, b);
    let k = 1u + r.carry;
    let correction = 977u * k - 1u;
    let lo = r.value[0] - correction;
    let take = k + u32(r.value[0] < correction);
    // A borrow past word 1 is rare. If the full subtraction also borrows
    // (p < a + b < 2^256), its result includes an extra 2^256. Subtract
    // C to replace it with p.
    if r.value[1] < take {
        let t = u256_sub(r.value, U256(correction, k, 0u, 0u, 0u, 0u, 0u, 0u));
        if t.carry != 0u {
            return u256_sub(t.value, C).value;
        }
        return t.value;
    }
    return U256(lo, r.value[1] - take, r.value[2], r.value[3],
        r.value[4], r.value[5], r.value[6], r.value[7]);
}
