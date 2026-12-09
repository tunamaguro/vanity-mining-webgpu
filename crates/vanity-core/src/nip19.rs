//! NIP-19 bech32 encodings of keys.

use bech32::{Bech32, Hrp};

/// The bech32 alphabet: character i stands for the 5-bit value i. Note that `1`, `b`, `i` and
/// `o` are not in it.
pub const ALPHABET: &[u8; 32] = b"qpzry9x8gf2tvdw0s3jn54khce6mua7l";

/// The start of every npub. Patterns are matched against what follows it.
pub const NPUB_PREFIX: &str = "npub1";

const NPUB: Hrp = Hrp::parse_unchecked("npub");
const NSEC: Hrp = Hrp::parse_unchecked("nsec");

/// The npub of a public key, given its x coordinate as 32 big-endian bytes (the x-only public
/// key of NIP-01).
pub fn npub(x: &[u8; 32]) -> String {
    bech32::encode::<Bech32>(NPUB, x).expect("32 bytes always fit in a bech32 string")
}

/// The nsec of a secret key, given as 32 big-endian bytes.
pub fn nsec(secret_key: &[u8; 32]) -> String {
    bech32::encode::<Bech32>(NSEC, secret_key).expect("32 bytes always fit in a bech32 string")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(hex: &str) -> [u8; 32] {
        let mut out = [0; 32];
        for (byte, pair) in out.iter_mut().zip(hex.as_bytes().chunks(2)) {
            *byte = u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap();
        }
        out
    }

    #[test]
    fn nsec_matches_nip19_example() {
        let secret = bytes("67dea2ed018072d675f5415ecfaed7d2597555e202d85b3d65ea4e58d2d92ffa");
        assert_eq!(
            nsec(&secret),
            "nsec1vl029mgpspedva04g90vltkh6fvh240zqtv9k0t9af8935ke9laqsnlfe5"
        );
    }

    #[test]
    fn npub_matches_nip19_example() {
        let x = bytes("3bf0c63fcb93463407af97a5e5ee64fa883d107ef9e558472c4eb9aaaefa459d");
        assert_eq!(
            npub(&x),
            "npub180cvv07tjdrrgpa0j7j7tmnyl2yr6yr7l8j4s3evf6u64th6gkwsyjh6w6"
        );
    }
}
