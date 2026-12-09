// Points on secp256k1, the curve y^2 = x^3 + 7 over the field mod p (field.wgsl).
//
// Needs u256.wgsl and field.wgsl in front of it. A Point is affine (x, y) with canonical
// coordinates (in [0, p), as U256), the form buffers hold; an FePoint has the coordinates as
// field.wgsl's Fe limbs, for arithmetic. The point at infinity (the "zero" of point addition)
// has no representation here, so each function says which inputs it accepts.
//
// Check it with `cat u256.wgsl field.wgsl point.wgsl | naga --stdin-file-path point.wgsl`
// (in src/shaders), and the behaviour with `cargo test --test point`.

struct Point {
    x: U256,
    y: U256,
}

struct FePoint {
    x: Fe,
    y: Fe,
}

// The generator G that public keys are multiples of.
const G = Point(
    U256(
        0x16f81798u, 0x59f2815bu, 0x2dce28d9u, 0x029bfcdbu,
        0xce870b07u, 0x55a06295u, 0xf9dcbbacu, 0x79be667eu,
    ),
    U256(
        0xfb10d4b8u, 0x9c47d08fu, 0xa6855419u, 0xfd17b448u,
        0x0e1108a8u, 0x5da4fbfcu, 0x26a3c465u, 0x483ada77u,
    ),
);

// A cube root of 1 mod p. Multiplying x by it is secp256k1's endomorphism: (BETA * x, y) is
// LAMBDA * (x, y), with the matching cube root of 1 mod n that search.rs knows as LAMBDA.
// BETA^2 = -1 - BETA, since 1 + BETA + BETA^2 = 0.
const BETA = U256(
    0x719501eeu, 0xc1396c28u, 0x12f58995u, 0x9cf04975u,
    0xac3434e9u, 0x6e64479eu, 0x657c0710u, 0x7ae96a2bu,
);

fn fe_point(p: Point) -> FePoint {
    return FePoint(fe_from_u256(p.x), fe_from_u256(p.y));
}

fn canonical_point(p: FePoint) -> Point {
    return Point(fe_to_u256(p.x), fe_to_u256(p.y));
}

// p + q, for p != q and p != -q (that is, p.x != q.x).
fn point_add(p: FePoint, q: FePoint) -> FePoint {
    let y_sub = fe_sub(q.y, p.y);
    let x_sub = fe_sub(q.x, p.x);
    let L = fe_mul(y_sub, fe_inv(x_sub));

    var x3 = fe_sqr(L);
    x3 = fe_sub(x3, p.x);
    x3 = fe_sub(x3, q.x);

    var y3 = fe_mul(L, fe_sub(p.x, x3));
    y3 = fe_sub(y3, p.y);
    return FePoint(x3, y3);
}

// 2 * p. secp256k1 has no point with y = 0, so this works for every point.
fn point_double(p: FePoint) -> FePoint {
    let xx = fe_sqr(p.x);
    let three_xx = fe_add(fe_add(xx, xx), xx);   // 3x²
    let two_y = fe_add(p.y, p.y);                // 2y
    let L = fe_mul(three_xx, fe_inv(two_y));

    var x3 = fe_sqr(L);
    x3 = fe_sub(x3, fe_add(p.x, p.x));

    var y3 = fe_mul(L, fe_sub(p.x, x3));
    y3 = fe_sub(y3, p.y);
    return FePoint(x3, y3);
}
