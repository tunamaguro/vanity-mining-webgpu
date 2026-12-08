//! Key material: secp256k1 scalars, x-only public keys and NIP-19 encodings.

use crate::bech32;
use k256::elliptic_curve::point::AffineCoordinates;
use k256::elliptic_curve::{Field, PrimeField};
use k256::{AffinePoint, FieldBytes, ProjectivePoint, Scalar};

/// lambda: (beta*x, y) == lambda * (x, y) on secp256k1.
const LAMBDA_HEX: &str = "5363ad4cc05c30e0a5261c028812645a122e22ea20816678df02967c1b23bd72";

/// A key pair found by the search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoundKey {
    /// 32-byte secret key (big-endian).
    pub secret: [u8; 32],
    /// x-only public key (big-endian), as used by Nostr.
    pub public: [u8; 32],
}

impl FoundKey {
    /// Derive the public key from a secret scalar.
    pub fn from_scalar(secret: &Scalar) -> Self {
        let point = (ProjectivePoint::GENERATOR * secret).to_affine();
        FoundKey {
            secret: secret.to_bytes().into(),
            public: x_bytes(&point),
        }
    }

    pub fn npub(&self) -> String {
        bech32::encode("npub", &self.public)
    }

    pub fn nsec(&self) -> String {
        bech32::encode("nsec", &self.secret)
    }

    pub fn public_hex(&self) -> String {
        to_hex(&self.public)
    }

    pub fn secret_hex(&self) -> String {
        to_hex(&self.secret)
    }
}

fn to_hex(b: &[u8; 32]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn x_bytes(p: &AffinePoint) -> [u8; 32] {
    p.x().into()
}

pub(crate) fn y_bytes(p: &AffinePoint) -> [u8; 32] {
    p.y().into()
}

/// Big-endian 32 bytes -> 8 little-endian u32 limbs (the shader's layout).
pub(crate) fn to_limbs(be: &[u8; 32]) -> [u32; 8] {
    let mut out = [0u32; 8];
    for (i, limb) in out.iter_mut().enumerate() {
        let off = 32 - 4 * (i + 1);
        *limb = u32::from_be_bytes([be[off], be[off + 1], be[off + 2], be[off + 3]]);
    }
    out
}

pub(crate) fn scalar_from_be(bytes: [u8; 32]) -> Option<Scalar> {
    Option::from(Scalar::from_repr(FieldBytes::from(bytes)))
}

pub(crate) fn lambda() -> Scalar {
    let mut b = [0u8; 32];
    for (i, o) in b.iter_mut().enumerate() {
        *o = u8::from_str_radix(&LAMBDA_HEX[2 * i..2 * i + 2], 16).unwrap();
    }
    scalar_from_be(b).unwrap()
}

/// A uniformly random non-zero scalar from the OS / browser CSPRNG.
pub fn random_scalar() -> Result<Scalar, getrandom::Error> {
    loop {
        let mut b = [0u8; 32];
        getrandom::fill(&mut b)?;
        if let Some(s) = scalar_from_be(b)
            && !bool::from(s.is_zero())
        {
            return Ok(s);
        }
    }
}

/// 2^n as a scalar.
pub(crate) fn pow2(n: u32) -> Scalar {
    let mut s = Scalar::ONE;
    for _ in 0..n {
        s = s.double();
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lambda_is_the_endomorphism() {
        // lambda is a cube root of unity and lambda*P keeps y (only x is
        // multiplied by beta). The beta constant in the shader is checked
        // end-to-end by the GPU tests.
        let k = Scalar::from(123_456_789u64);
        let p = (ProjectivePoint::GENERATOR * k).to_affine();
        let q = (ProjectivePoint::GENERATOR * (k * lambda())).to_affine();
        assert_eq!(lambda() * lambda() * lambda(), Scalar::ONE);
        assert_eq!(y_bytes(&p), y_bytes(&q));
        assert_ne!(x_bytes(&p), x_bytes(&q));
    }

    #[test]
    fn nip19_secret_roundtrip() {
        let mut b = [0u8; 32];
        let hex = "67dea2ed018072d675f5415ecfaed7d2597555e202d85b3d65ea4e58d2d92ffa";
        for (i, o) in b.iter_mut().enumerate() {
            *o = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
        }
        let key = FoundKey::from_scalar(&scalar_from_be(b).unwrap());
        assert_eq!(
            key.nsec(),
            "nsec1vl029mgpspedva04g90vltkh6fvh240zqtv9k0t9af8935ke9laqsnlfe5"
        );
        assert_eq!(key.secret_hex(), hex);
    }
}
