//! NIP-19 bech32 encodings of keys.

use bech32::{Bech32, Hrp};

/// The bech32 alphabet: character i stands for the 5-bit value i. Note that `1`, `b`, `i` and
/// `o` are not in it.
pub const ALPHABET: &[u8; 32] = b"qpzry9x8gf2tvdw0s3jn54khce6mua7l";

/// The start of every npub. Patterns are matched against what follows it.
pub const NPUB_PREFIX: &str = "npub1";

const NPUB: Hrp = Hrp::parse_unchecked("npub");

/// The npub of a public key, given its x coordinate as 32 big-endian bytes (the x-only public
/// key of NIP-01).
pub fn npub(x: &[u8; 32]) -> String {
    bech32::encode::<Bech32>(NPUB, x).expect("32 bytes always fit in a bech32 string")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npub_matches_nip19_example() {
        let mut x = [0; 32];
        let hex = "3bf0c63fcb93463407af97a5e5ee64fa883d107ef9e558472c4eb9aaaefa459d";
        for (byte, pair) in x.iter_mut().zip(hex.as_bytes().chunks(2)) {
            *byte = u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap();
        }
        assert_eq!(
            npub(&x),
            "npub180cvv07tjdrrgpa0j7j7tmnyl2yr6yr7l8j4s3evf6u64th6gkwsyjh6w6"
        );
    }
}
