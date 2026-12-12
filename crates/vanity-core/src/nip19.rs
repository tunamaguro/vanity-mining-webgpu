//! NIP-19 bech32 (BIP-173) encodings of keys.

/// The bech32 alphabet: character i stands for the 5-bit value i. Note that `1`, `b`, `i` and
/// `o` are not in it.
pub const ALPHABET: &[u8; 32] = b"qpzry9x8gf2tvdw0s3jn54khce6mua7l";

/// The start of every npub. Patterns are matched against what follows it.
pub const NPUB_PREFIX: &str = "npub1";

const KEY_CHARS: usize = 52;
pub(crate) const CHECKSUM_CHARS: usize = 6;

const GEN: [u32; 5] = [
    0x3b6a_57b2,
    0x2650_8e6d,
    0x1ea1_19fa,
    0x3d42_33dd,
    0x2a14_62b3,
];

/// The npub of a public key, given its x coordinate as 32 big-endian bytes (the x-only public
/// key of NIP-01).
pub fn npub(x: &[u8; 32]) -> String {
    encode("npub", &to_5bit(x))
}

/// The nsec of a secret key, given as 32 big-endian bytes.
pub fn nsec(secret_key: &[u8; 32]) -> String {
    encode("nsec", &to_5bit(secret_key))
}

fn to_5bit(bytes: &[u8; 32]) -> [u8; KEY_CHARS] {
    let bit_or_padding = |bit: usize| {
        bytes
            .get(bit / 8)
            .map_or(0, |byte| (byte >> (7 - bit % 8)) & 1)
    };
    core::array::from_fn(|i| {
        (5 * i..5 * i + 5).fold(0, |value, bit| (value << 1) | bit_or_padding(bit))
    })
}

fn encode(hrp: &str, data: &[u8]) -> String {
    let hrp_values = hrp
        .bytes()
        .map(|c| c >> 5)
        .chain([0])
        .chain(hrp.bytes().map(|c| c & 31));
    let chk = hrp_values
        .chain(data.iter().copied())
        .chain([0; CHECKSUM_CHARS])
        .fold(1, polymod_step)
        ^ 1;
    let checksum = (0..CHECKSUM_CHARS)
        .rev()
        .map(|i| ((chk >> (5 * i)) & 31) as u8);
    let mut out = String::with_capacity(hrp.len() + 1 + data.len() + CHECKSUM_CHARS);
    out.push_str(hrp);
    out.push('1');
    out.extend(
        data.iter()
            .copied()
            .chain(checksum)
            .map(|value| char::from(character(value))),
    );
    out
}

fn polymod_step(chk: u32, value: u8) -> u32 {
    let top = chk >> 25;
    GEN.iter().enumerate().fold(
        ((chk & 0x01ff_ffff) << 5) ^ u32::from(value),
        |next, (i, g)| {
            // Not `if (top >> i) & 1 == 1`: for an nsec, top depends on the secret key, and a
            // branch on it can leak the key through timing.
            next ^ (g & ((top >> i) & 1).wrapping_neg())
        },
    )
}

fn character(value: u8) -> u8 {
    // Not `ALPHABET[value]`: for an nsec, value depends on the secret key, and so would the
    // address read, which the cache can leak.
    ALPHABET.iter().zip(0u8..).fold(0, |found, (&c, i)| {
        let all_ones_if_equal = (u16::from(i ^ value).wrapping_sub(1) >> 8) as u8;
        found | (c & all_ones_if_equal)
    })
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
    fn npub_matches_nip19_examples() {
        for (hex, expected) in [
            (
                "7e7e9c42a91bfef19fa929e5fda1b72e0ebc1a4c1141673e2794234d86addf4e",
                "npub10elfcs4fr0l0r8af98jlmgdh9c8tcxjvz9qkw038js35mp4dma8qzvjptg",
            ),
            (
                "3bf0c63fcb93463407af97a5e5ee64fa883d107ef9e558472c4eb9aaaefa459d",
                "npub180cvv07tjdrrgpa0j7j7tmnyl2yr6yr7l8j4s3evf6u64th6gkwsyjh6w6",
            ),
        ] {
            assert_eq!(npub(&bytes(hex)), expected);
        }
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
    fn encode_matches_bip173_vectors() {
        for vector in [
            "A12UEL5L",
            "a12uel5l",
            "an83characterlonghumanreadablepartthatcontainsthenumber1andtheexcludedcharactersbio1tt5tgs",
            "abcdef1qpzry9x8gf2tvdw0s3jn54khce6mua7lmqqqxw",
            "11qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqc8247j",
            "split1checkupstagehandshakeupstreamerranterredcaperred2y9e3w",
            "?1ezyfcl",
        ] {
            let lower = vector.to_ascii_lowercase();
            let (hrp, rest) = lower.rsplit_once('1').unwrap();
            let data: Vec<u8> = rest.as_bytes()[..rest.len() - CHECKSUM_CHARS]
                .iter()
                .map(|&c| ALPHABET.iter().position(|&a| a == c).unwrap() as u8)
                .collect();
            assert_eq!(encode(hrp, &data), lower, "{vector}");
        }
    }

    /// NIP-19's examples leave out the extremes, so these were recorded from the bech32 crate
    /// (0.12) before it was replaced.
    #[test]
    fn edge_keys_match_the_bech32_crate() {
        for (hex, expected_npub, expected_nsec) in [
            (
                "0000000000000000000000000000000000000000000000000000000000000000",
                "npub1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqzqujme",
                "nsec1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqwkhnav",
            ),
            (
                "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
                "npub1lllllllllllllllllllllllllllllllllllllllllllllllllllsq7lrjw",
                "nsec1lllllllllllllllllllllllllllllllllllllllllllllllllllsvg5z5m",
            ),
            (
                "0000000000000000000000000000000000000000000000000000000000000001",
                "npub1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqshp52w2",
                "nsec1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqsmhltgl",
            ),
            (
                "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364140",
                "npub1lllllllllllllllllllllllll6a2ah8x4ay2qwal6f0ge5pkg9qqjtjm0a",
                "nsec1lllllllllllllllllllllllll6a2ah8x4ay2qwal6f0ge5pkg9qq7ae6fg",
            ),
        ] {
            assert_eq!(npub(&bytes(hex)), expected_npub, "{hex}");
            assert_eq!(nsec(&bytes(hex)), expected_nsec, "{hex}");
        }
    }

    #[test]
    fn character_is_the_alphabet_entry() {
        for (value, &c) in (0u8..).zip(ALPHABET) {
            assert_eq!(character(value), c);
        }
    }
}
