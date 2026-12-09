//! Checks shaders/npub.wgsl against the bech32 crate (through `vanity_core::nip19::npub`).
//!
//! The inputs are plain 256-bit numbers: encoding does not care whether x belongs to a point.

mod common;

use common::{SplitMix64, U256, be_bytes, check_with, hex};
use vanity_core::nip19::{self, ALPHABET};
use vanity_core::shader;

const KERNELS: &str = include_str!("shaders/npub_test.wgsl");
const CHARS: usize = 58;
const DATA_CHARS: usize = 52;

#[test]
fn npub_chars() {
    let mut top_bit = [0; 8];
    top_bit[7] = 0x8000_0000;
    let mut xs: Vec<U256> = vec![
        [0; 8],
        [1, 0, 0, 0, 0, 0, 0, 0],
        top_bit,
        [u32::MAX; 8],
        // Every limb different, so mixed-up limbs or bits show.
        [
            0x0123_4567,
            0x89ab_cdef,
            0xfedc_ba98,
            0x7654_3210,
            0x0f1e_2d3c,
            0x4b5a_6978,
            0x8796_a5b4,
            0xc3d2_e1f0,
        ],
    ];
    let mut rng = SplitMix64(0xb3c4);
    for _ in 0..2000 {
        xs.push(rng.u256());
    }

    let Some(gpu) = common::gpu() else {
        return;
    };
    let source = [shader::U256, shader::NPUB, KERNELS].join("\n");
    let got = common::run(
        gpu,
        &source,
        "test_npub_chars",
        &[xs.as_flattened()],
        xs.len() * CHARS,
        xs.len() as u32,
    );
    let expected: Vec<u32> = xs.iter().flat_map(chars).collect();
    check_with("npub_chars", &got, &expected, CHARS, |i, expected, got| {
        let first = (0..CHARS).find(|&j| expected[j] != got[j]).unwrap();
        let part = if first < DATA_CHARS {
            "data"
        } else {
            "checksum"
        };
        format!(
            "  x        = {}\n  \
             expected = npub1{}\n  \
             got      = npub1{}\n  \
             {:>w$}^ character {first} after npub1 differs ({part})",
            hex(&xs[i]),
            letters(expected),
            letters(got),
            "",
            w = "expected = npub1".len() + first,
        )
    });
}

/// The 58 characters after `npub1` as 5-bit values, from the bech32 crate.
fn chars(x: &U256) -> Vec<u32> {
    let npub = nip19::npub(&be_bytes(x));
    npub[nip19::NPUB_PREFIX.len()..]
        .bytes()
        .map(|c| ALPHABET.iter().position(|&a| a == c).unwrap() as u32)
        .collect()
}

/// Values as bech32 letters; anything that is not a 5-bit value shows as `?`.
fn letters(values: &[u32]) -> String {
    values
        .iter()
        .map(|&v| ALPHABET.get(v as usize).map_or('?', |&c| c as char))
        .collect()
}
