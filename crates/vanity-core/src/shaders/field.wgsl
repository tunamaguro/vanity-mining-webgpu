// Arithmetic in secp256k1's base field: integers mod p, p = 2^256 - 2^32 - 977.
//
// Needs u256.wgsl in front of it, and field_limbs.wgsl and one of field_mul.wgsl and
// field_mul_int64.wgsl after it (shader.rs appends them). A field element is an Fe: 20 limbs of
// 13 bits, kept loose between operations (see field_limbs.wgsl, which has fe_add, fe_sub,
// fe_inv and the conversions to and from U256; fe_mul and fe_sqr are in field_mul.wgsl and
// field_mul_int64.wgsl). fe_to_u256 gives the canonical value in [0, p).
//
// Useful identity: 2^256 = p + 2^32 + 977, so 2^256 ≡ 2^32 + 977 (mod p).
//
// Check it with
// `cat u256.wgsl field.wgsl field_limbs.wgsl field_mul.wgsl | naga --stdin-file-path field.wgsl`
// (in src/shaders), and the behaviour with `cargo test --test field`.

const P = U256(
    0xfffffc2fu, 0xfffffffeu, 0xffffffffu, 0xffffffffu,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
);

// c = 2^256 - p = 2^32 + 977: what is left over when one p is taken out of 2^256.
// As limbs (little-endian, so the low limb comes first): [977, 1, 0, 0, 0, 0, 0, 0].
const C = U256(0x3d1u, 1u, 0u, 0u, 0u, 0u, 0u, 0u);

// (-a - b) mod p for canonical a and b (below p), on the canonical values: two subtractions
// with borrow, where fe_add, fe_sub and fe_to_u256 on the limbs take three passes over them.
// (For a = b = 0 it gives p, not 0; no point has x = 0.)
fn u256_neg_sum(a: U256, b: U256) -> U256 {
    // p - a is in (0, p], and p - a - b in (-p, p).
    let r = u256_sub(u256_sub(P, a).value, b);
    // Below 0 it came out 2^256 too large: adding p and taking 2^256 away is taking c away.
    let k = r.carry;
    return u256_sub(r.value, U256(977u * k, k, 0u, 0u, 0u, 0u, 0u, 0u)).value;
}
