// 256-bit unsigned integers.
//
// A number is 8 little-endian u32 limbs: limb 0 holds bits 0..31, limb 7 holds bits 224..255.
// WGSL has no 64-bit integers, so carries and wide products have to be built from u32.
//
// Check this file alone with `naga crates/vanity-core/src/shaders/u256.wgsl`,
// and the behaviour with `cargo test --test u256`.

alias U256 = array<u32, 8>;
alias U512 = array<u32, 16>;

struct U256Carry {
    value: U256,
    // 0 or 1.
    carry: u32,
}

fn add_with_carry(a: u32, b: u32, carry: u32) -> vec2<u32> {
    let s = a + b;
    let r = s + carry;
    return vec2(r, u32(s < a) + u32(r < s));
}

// value = (a + b) mod 2^256, carry = 1 when the sum does not fit in 256 bits.
fn u256_add(a: U256, b: U256) -> U256Carry {
    var result = U256Carry();
    var carry: u32 = 0;
    for (var i = 0u; i < 8; i++) {
        let ret = add_with_carry(a[i], b[i], carry);
        result.value[i] = ret[0];
        carry = ret[1];
    }
    result.carry = carry;
    return result;
}

fn sub_with_borrow(a: u32, b: u32, borrow: u32) -> vec2<u32> {
    let s = a - b;
    let r = s - borrow;
    return vec2(r, u32(a < b) | u32(s < borrow));
}

// value = (a - b) mod 2^256, carry = 1 when it borrows (a < b).
//
// Written out: wgpu bounds every loop with a counter of its own (force_loop_bounding), which
// DXC keeps, and as a loop this made suffixes and contains, which take three per key in
// u256_neg_sum, 15 to 20% slower under DX12 on both GPUs. (u256_add is left a loop: written
// out too, it made prefixes 4% slower on the UHD 770 under DX12, through fe_inv.)
fn u256_sub(a: U256, b: U256) -> U256Carry {
    let r0 = sub_with_borrow(a[0], b[0], 0u);
    let r1 = sub_with_borrow(a[1], b[1], r0.y);
    let r2 = sub_with_borrow(a[2], b[2], r1.y);
    let r3 = sub_with_borrow(a[3], b[3], r2.y);
    let r4 = sub_with_borrow(a[4], b[4], r3.y);
    let r5 = sub_with_borrow(a[5], b[5], r4.y);
    let r6 = sub_with_borrow(a[6], b[6], r5.y);
    let r7 = sub_with_borrow(a[7], b[7], r6.y);
    return U256Carry(U256(r0.x, r1.x, r2.x, r3.x, r4.x, r5.x, r6.x, r7.x), r7.y);
}

// The 64-bit product a * b: x = low 32 bits, y = high 32 bits.
fn mul_wide(a: u32, b: u32) -> vec2<u32> {
    const MASK: u32 = 0xffff;

    let a0 = a & MASK;
    let a1 = a >> 16;
    let b0 = b & MASK;
    let b1 = b >> 16;

    let p00 = a0 * b0;
    let p10 = a1 * b0;
    let p01 = a0 * b1;
    let p11 = a1 * b1;

    // carry
    let t = p10 + (p00 >> 16); // hi 16bit are carry
    let u = p01 + (t & MASK); // hi 16bit are carry

    let lo = (u << 16) | (p00 & MASK);
    let hi = p11 + (t >> 16) + (u >> 16);
    return vec2<u32>(lo, hi);
}

fn mul_accumulate(a: u32, b: u32, acc: u32, carry: u32) -> vec2<u32> {
    let wide = mul_wide(a, b);

    let s = wide[0] + acc;
    let r = s + carry;

    return vec2(r, wide[1] + u32(s < wide[0]) + u32(r < s));
}

// The full 512-bit product a * b.
fn u256_mul(a: U256, b: U256) -> U512 {
    var result = U512();
    for (var i = 0u; i < 8; i++) {
        var carry: u32 = 0;
        for (var j = 0u; j < 8; j++) {
            let ret = mul_accumulate(a[i], b[j], result[i + j], carry);
            result[i + j] = ret[0];
            carry = ret[1];
        }
        result[i + 8] = carry;
    }
    return result;
}
