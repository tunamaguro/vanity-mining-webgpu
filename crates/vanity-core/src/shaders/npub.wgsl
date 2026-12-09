// The characters of a public key's npub (NIP-19 bech32). Needs u256.wgsl in front of it.
//
// An npub is "npub1" followed by 58 characters: 52 that spell out the 256 bits of x, 5 bits
// per character, and a 6-character checksum. Each character stands for a 5-bit value, its
// position in the bech32 alphabet:
//
//     qpzry9x8gf2tvdw0s3jn54khce6mua7l      (q = 0, p = 1, z = 2, ..., l = 31)
//
// The shader only works with those values; turning them into letters is the CPU's job.
//
// Check it with `cat u256.wgsl npub.wgsl | naga --stdin-file-path npub.wgsl` (in src/shaders),
// and the behaviour with `cargo test --test npub`.

// The 58 characters after "npub1", as 5-bit values.
alias NpubChars = array<u32, 58>;

// Bit `pos` of x, where 0 is the least significant bit. Negative positions read as 0, which
// is the padding at the end of the last group.
fn npub_bit(x: U256, pos: i32) -> u32 {
    if pos < 0 {
        return 0u;
    }
    let p = u32(pos);
    return (x[p / 32u] >> (p % 32u)) & 1u;
}

// x's 256 bits in groups of 5, starting from the most significant bit. 52 * 5 = 260, so the
// last group is x's lowest bit followed by 4 zero bits.
fn npub_data(x: U256) -> array<u32, 52> {
    var data: array<u32, 52>;
    for (var g = 0u; g < 52u; g++) {
        // Group g is bits 255 - 5g down to 251 - 5g, read from the top.
        let top = 255i - 5i * i32(g);
        var value = 0u;
        for (var k = 0i; k < 5i; k++) {
            value = (value << 1u) | npub_bit(x, top - k);
        }
        data[g] = value;
    }
    return data;
}

// The generator of bech32's checksum code (BIP-173).
const BECH32_GEN = array<u32, 5>(0x3b6a57b2u, 0x26508e6du, 0x1ea119fau, 0x3d4233ddu, 0x2a1462b3u);

// "npub" as the checksum sees it: each letter's top 3 bits (all 3), a 0, then each letter's
// low 5 bits (n = 14, p = 16, u = 21, b = 2).
const NPUB_HRP = array<u32, 9>(3u, 3u, 3u, 3u, 0u, 14u, 16u, 21u, 2u);

// Feeds one 5-bit value into the running checksum (bech32_polymod in BIP-173, one value at a
// time). The checksum is 30 bits: the 5 that are pushed out at the top decide which
// generator values get mixed back in.
fn polymod_step(chk: u32, v: u32) -> u32 {
    let top = chk >> 25u;
    var next = ((chk & 0x1ffffffu) << 5u) ^ v;
    for (var i = 0u; i < 5u; i++) {
        if ((top >> i) & 1u) == 1u {
            next ^= BECH32_GEN[i];
        }
    }
    return next;
}

// The bech32 checksum of the human-readable part "npub" and these data values.
fn npub_checksum(data: array<u32, 52>) -> array<u32, 6> {
    var chk = 1u;
    for (var i = 0u; i < 9u; i++) {
        chk = polymod_step(chk, NPUB_HRP[i]);
    }
    for (var i = 0u; i < 52u; i++) {
        chk = polymod_step(chk, data[i]);
    }
    // Six zeros where the checksum will go.
    for (var i = 0u; i < 6u; i++) {
        chk = polymod_step(chk, 0u);
    }
    // bech32's final constant is 1 (bech32m, which npub does not use, has another one).
    chk ^= 1u;

    // The 30 bits as six 5-bit values, most significant first.
    var checksum: array<u32, 6>;
    for (var i = 0u; i < 6u; i++) {
        checksum[i] = (chk >> (5u * (5u - i))) & 31u;
    }
    return checksum;
}

// All 58 characters: the data, then the checksum.
fn npub_chars(x: U256) -> NpubChars {
    let data = npub_data(x);
    let checksum = npub_checksum(data);
    var s: NpubChars;
    for (var i = 0u; i < 52u; i++) {
        s[i] = data[i];
    }
    for (var i = 0u; i < 6u; i++) {
        s[52u + i] = checksum[i];
    }
    return s;
}
