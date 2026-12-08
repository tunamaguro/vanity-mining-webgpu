//! Minimal bech32 (BIP-173) encoder used for NIP-19 `npub` / `nsec` strings.
//!
//! Only what this project needs is implemented: encoding a 32-byte payload,
//! plus the helpers the GPU matcher shares (charset, checksum state).

/// The bech32 alphabet. A 5-bit value `v` is written as `CHARSET[v]`.
pub const CHARSET: &[u8; 32] = b"qpzry9x8gf2tvdw0s3jn54khce6mua7l";

const GEN: [u32; 5] = [
    0x3b6a_57b2,
    0x2650_8e6d,
    0x1ea1_19fa,
    0x3d42_33dd,
    0x2a14_62b3,
];

/// Number of 5-bit data characters for a 32-byte payload (256 bits -> 52 chars).
pub const DATA_CHARS_32: usize = 52;
/// Number of checksum characters.
pub const CHECKSUM_CHARS: usize = 6;

/// One step of the bech32 checksum polynomial.
pub fn polymod_step(chk: u32, value: u32) -> u32 {
    let top = chk >> 25;
    let mut chk = ((chk & 0x01ff_ffff) << 5) ^ value;
    for (i, g) in GEN.iter().enumerate() {
        if (top >> i) & 1 == 1 {
            chk ^= g;
        }
    }
    chk
}

/// Checksum state after feeding the expanded human-readable part.
/// The GPU continues from this value, so it never has to see the HRP.
pub fn hrp_state(hrp: &str) -> u32 {
    let mut chk = 1;
    for b in hrp.bytes() {
        chk = polymod_step(chk, u32::from(b >> 5));
    }
    chk = polymod_step(chk, 0);
    for b in hrp.bytes() {
        chk = polymod_step(chk, u32::from(b & 31));
    }
    chk
}

/// Split 32 bytes into 52 5-bit values (big-endian, zero padded).
pub fn to_5bit(bytes: &[u8; 32]) -> [u8; DATA_CHARS_32] {
    let mut out = [0u8; DATA_CHARS_32];
    let mut acc: u32 = 0;
    let mut bits = 0;
    let mut i = 0;
    for &b in bytes {
        acc = (acc << 8) | u32::from(b);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out[i] = ((acc >> bits) & 31) as u8;
            i += 1;
        }
    }
    if bits > 0 {
        out[i] = ((acc << (5 - bits)) & 31) as u8;
    }
    out
}

/// The 6 checksum values for `data` under `hrp`.
pub fn checksum(hrp: &str, data: &[u8]) -> [u8; CHECKSUM_CHARS] {
    let mut chk = hrp_state(hrp);
    for &v in data {
        chk = polymod_step(chk, u32::from(v));
    }
    for _ in 0..CHECKSUM_CHARS {
        chk = polymod_step(chk, 0);
    }
    chk ^= 1;
    let mut out = [0u8; CHECKSUM_CHARS];
    for (i, o) in out.iter_mut().enumerate() {
        *o = ((chk >> (5 * (5 - i))) & 31) as u8;
    }
    out
}

/// Data + checksum part of the bech32 string (everything after `hrp1`).
pub fn encode_body(hrp: &str, bytes: &[u8; 32]) -> String {
    let data = to_5bit(bytes);
    let sum = checksum(hrp, &data);
    data.iter()
        .chain(sum.iter())
        .map(|&v| CHARSET[v as usize] as char)
        .collect()
}

/// Full bech32 string, e.g. `npub1...`.
pub fn encode(hrp: &str, bytes: &[u8; 32]) -> String {
    format!("{hrp}1{}", encode_body(hrp, bytes))
}

/// Value of a bech32 character, or `None` if it is not in the alphabet.
pub fn char_value(c: char) -> Option<u8> {
    let c = c.to_ascii_lowercase();
    CHARSET
        .iter()
        .position(|&x| x as char == c)
        .map(|v| v as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex32(s: &str) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, o) in out.iter_mut().enumerate() {
            *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
        }
        out
    }

    // Test vectors from NIP-19.
    #[test]
    fn nip19_vectors() {
        let pk = hex32("7e7e9c42a91bfef19fa929e5fda1b72e0ebc1a4c1141673e2794234d86addf4e");
        assert_eq!(
            encode("npub", &pk),
            "npub10elfcs4fr0l0r8af98jlmgdh9c8tcxjvz9qkw038js35mp4dma8qzvjptg"
        );
        let sk = hex32("67dea2ed018072d675f5415ecfaed7d2597555e202d85b3d65ea4e58d2d92ffa");
        assert_eq!(
            encode("nsec", &sk),
            "nsec1vl029mgpspedva04g90vltkh6fvh240zqtv9k0t9af8935ke9laqsnlfe5"
        );
    }
}
