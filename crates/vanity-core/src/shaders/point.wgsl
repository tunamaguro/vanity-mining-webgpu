// Points on secp256k1, the curve y^2 = x^3 + 7 over the field mod p (field.wgsl).
//
// Needs u256.wgsl and field.wgsl in front of it. A Point is affine (x, y) with canonical
// coordinates (in [0, p), as U256), the form buffers hold; an FePoint has the coordinates as
// field.wgsl's Fe limbs, for arithmetic.
//
// Check it with
// `cat u256.wgsl field.wgsl field_limbs.wgsl point.wgsl | naga --stdin-file-path point.wgsl`
// (in src/shaders), and the behaviour with `cargo test --test search`.

struct Point {
    x: U256,
    y: U256,
}

struct FePoint {
    x: Fe,
    y: Fe,
}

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
