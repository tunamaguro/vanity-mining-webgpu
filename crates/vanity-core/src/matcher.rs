//! The GPU side of [`Patterns`]: WGSL, generated for one set of patterns, that checks a public
//! key's x coordinate against them.
//!
//! The 58 characters after `npub1` are the 5-bit pieces of one 290-bit string, read from the
//! most significant bit:
//!
//! ```text
//! x (256 bits) ‖ 0000 ‖ checksum (30 bits)
//! ```
//!
//! So a text at a given place is a fixed set of bits of that string, and checking it is
//! comparing a few 32-bit words of the string under masks. Every condition is turned into such
//! comparisons here, with the masks and values written into the WGSL as constants: a prefix of
//! up to 6 characters is a single comparison of x's top word. `contains` becomes one set of
//! comparisons for every place the text fits.
//!
//! The checksum is only looked at for keys that need it: when some condition looks at it, and
//! the parts of that condition that only look at x have already matched. bech32's checksum is
//! linear over GF(2) in the data bits, so it is a constant XORed with one table entry per set
//! bit of x. A suffix checks the checksum bits it wants a few at a time, each the parity of x
//! under a mask, and stops at the first that differs. A contains needs the whole checksum:
//! taking x four bits at a time, that is 64 lookups in a table of 64 × 16 words, which the
//! kernel copies into workgroup memory once.
//!
//! `may_match`, the first comparisons of a contains and the filter of the check shaders join
//! their tests with `|` and `&`, not `||` and `&&`: every key goes through them, and
//! short-circuiting would make a branch of each operator, where `|` and `&` keep them
//! straight-line.

use core::fmt::Write as _;

use crate::nip19::ALPHABET;
use crate::pattern::{Condition, Kind, NPUB_CHARS, Patterns};

/// Words in [`checksum_table`]: 16 entries for each of x's 64 nibbles.
pub const CHECKSUM_TABLE_WORDS: usize = 64 * 16;

/// 32-bit words that hold the 290-bit string.
const WORDS: usize = 10;

/// Words that come from x alone. The rest also hold the checksum.
const X_WORDS: usize = 8;

/// The bits right after x: always zero, the padding of the 52nd character.
const PADDING_BITS: core::ops::Range<usize> = 256..260;

/// One comparison: `(s[word] & mask) == value`, where word 0 holds the 32 most significant
/// bits of the string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Compare {
    word: usize,
    mask: u32,
    value: u32,
}

/// The comparisons that say "these characters, from character `start` on", or `None` if they
/// can never be there (a character over the padding that is not `q` or `s`).
fn place(start: usize, text: &[u8]) -> Option<Vec<Compare>> {
    let mut masks = [0u32; WORDS];
    let mut values = [0u32; WORDS];
    for (k, &c) in text.iter().enumerate() {
        let v = char_value(c);
        for b in 0..5 {
            let bit = 5 * (start + k) + b;
            let one = (v >> (4 - b)) & 1;
            if PADDING_BITS.contains(&bit) {
                // The string always has 0 here, so there is nothing to compare, unless the
                // text wants a 1.
                if one == 1 {
                    return None;
                }
                continue;
            }
            let shift = 31 - bit % 32;
            masks[bit / 32] |= 1 << shift;
            values[bit / 32] |= one << shift;
        }
    }
    Some(
        (0..WORDS)
            .filter(|&w| masks[w] != 0)
            .map(|w| Compare {
                word: w,
                mask: masks[w],
                value: values[w],
            })
            .collect(),
    )
}

/// Every place where the condition's text may sit, each as its comparisons.
fn places(condition: &Condition) -> Vec<Vec<Compare>> {
    let text = condition.text().as_bytes();
    let starts = match condition.kind() {
        Kind::Prefix => 0..=0,
        Kind::Suffix => NPUB_CHARS - text.len()..=NPUB_CHARS - text.len(),
        Kind::Contains => 0..=NPUB_CHARS - text.len(),
    };
    starts.filter_map(|start| place(start, text)).collect()
}

/// One position is the whole checksum, and every other position is entirely
/// in the payload. A six-character contains without q or s has this shape.
fn single_checksum_tail(places: &[Vec<Compare>]) -> bool {
    let Some((last, rest)) = places.split_last() else {
        return false;
    };
    !rest.is_empty()
        && !last.is_empty()
        && last.iter().all(|c| c.word >= X_WORDS)
        && rest.iter().flatten().all(|c| c.word < X_WORDS)
}

/// Whether the kernel needs the checksum table: when a condition with more than one place (a
/// contains) looks at the checksum. A condition with one place (a suffix) checks the checksum
/// bits it needs one at a time instead (see [`write_checksum_bits`]).
fn needs_checksum_table(patterns: &Patterns) -> bool {
    patterns
        .groups()
        .iter()
        .flat_map(|group| group.conditions())
        .map(places)
        .filter(|places| places.len() > 1 && !single_checksum_tail(places))
        .flatten()
        .flatten()
        .any(|compare| compare.word >= X_WORDS)
}

/// The WGSL for `patterns`. Goes after [`shader::U256`](crate::shader::U256) and
/// [`shader::FIELD`](crate::shader::FIELD), and defines:
///
/// - `NO_MATCH`
/// - `fn matching_group(x: U256) -> u32`: the first group that holds for the npub of x (x
///   reduced mod p), or `NO_MATCH`
/// - `fn first_tests(x: U256) -> u32` and `fn matching_group_after(x: U256, passed: u32) ->
///   u32`: the same split in two, the first a quick test that rules out nearly every x (0 if no
///   group holds), the second the rest of the match (see [`write_first_tests`])
/// - `fn may_match(lo: u32, width: u32) -> bool`: false only if no group can hold for an x whose
///   top word (`x[7]`) is in `lo ..= lo + width` (mod 2^32). It only looks at the comparisons on
///   that word, so a short test rules out almost every key for a prefix of 7 or more
///   characters, without the work of making x canonical first. For patterns it cannot tell
///   anything from (any condition that can sit away from the start), it is always true
/// - `fn suffix_fracs(a: Fe) -> vec3<u32>`, `SUFFIX_FRAC_WIDTHS` and
///   `fn may_match_low(lo: u32, width: u32) -> bool`: false only if no group can hold for
///   BETA^m * x, m = 0, 1, 2, with lo = suffix_fracs(x)[m] and width = SUFFIX_FRAC_WIDTHS[m].
///   It looks at the low bits of x that a suffix of 8 or more characters fixes, before the
///   multiplication by BETA (see [`write_may_match_low`]); for other patterns it is always true
/// - `fn load_checksum_table(local_index: u32)`: kernels must call it first thing, from
///   uniform control flow, with `@builtin(local_invocation_index)` and a workgroup size of
///   64. If a contains looks at the checksum, it copies [`checksum_table`] from the storage
///   buffer at `@group(0) @binding(2)` into workgroup memory.
pub fn wgsl(patterns: &Patterns) -> String {
    let checksum = needs_checksum_table(patterns);
    let mut out = String::new();
    let w = &mut out;
    // The pattern text is checked by Condition::new: only bech32 characters, commas and colons.
    let _ = writeln!(w, "// Generated by matcher.rs for {patterns}.");
    let _ = writeln!(w, "const NO_MATCH = 0xffffffffu;");
    if checksum {
        write_checksum(w);
    } else {
        let _ = writeln!(w, "fn load_checksum_table(local_index: u32) {{}}");
    }

    // Each group's conditions, those with one place first: they are cheaper than contains.
    let groups: Vec<Vec<Vec<Vec<Compare>>>> = patterns
        .groups()
        .iter()
        .map(|group| {
            let mut conditions: Vec<Vec<Vec<Compare>>> =
                group.conditions().iter().map(places).collect();
            conditions.sort_by_key(Vec::len);
            conditions
        })
        .collect();
    let firsts: Vec<Option<String>> = groups
        .iter()
        .enumerate()
        .map(|(g, conditions)| {
            if g < FIRST_TEST_GROUPS {
                first_test(&conditions[0])
            } else {
                None
            }
        })
        .collect();
    write_first_tests(w, &firsts);
    for after in [false, true] {
        if after {
            let _ = writeln!(w, "fn matching_group_after(x: U256, passed: u32) -> u32 {{");
        } else {
            let _ = writeln!(w, "fn matching_group(x: U256) -> u32 {{");
        }
        for i in 0..X_WORDS {
            let _ = writeln!(w, "    let s{i} = x[{}];", X_WORDS - 1 - i);
        }
        if checksum {
            let _ = writeln!(w, "    var s8 = 0u;");
            let _ = writeln!(w, "    var s9 = 0u;");
            let _ = writeln!(w, "    var have_checksum = false;");
        }
        for (g, (group, conditions)) in patterns.groups().iter().zip(&groups).enumerate() {
            let _ = writeln!(w, "    // {group}");
            let _ = writeln!(w, "    {{");
            let _ = writeln!(w, "        var holds = true;");
            for (c, places) in conditions.iter().enumerate() {
                let skip = (after && c == 0 && firsts[g].is_some()).then_some(g);
                write_condition(w, places, skip);
            }
            let _ = writeln!(w, "        if holds {{");
            let _ = writeln!(w, "            return {g}u;");
            let _ = writeln!(w, "        }}");
            let _ = writeln!(w, "    }}");
        }
        let _ = writeln!(w, "    return NO_MATCH;");
        let _ = writeln!(w, "}}");
    }
    write_may_match(w, patterns);
    write_may_match_low(w, patterns);
    out
}

/// The most keys in one that may be reported as candidates without matching, for
/// [`reports_candidates`]: 2^-23, about 2400 a second at 20 billion keys a second.
const CANDIDATE_FALSE_RATE: f64 = 1.0 / (1u64 << 23) as f64;

/// Whether the kernel for `patterns` should leave the matching to the CPU: report every key
/// that `may_match` lets through as a candidate, instead of making its x canonical and running
/// `matching_group` on the GPU.
///
/// That keeps BETA · x, `fe_to_u256` and the matcher out of the kernel, which makes it smaller
/// and faster (about a fifth on Intel's UHD 770). It pays when `may_match` decides nearly as well
/// as the whole match: for prefixes, whose candidates are almost all matches or rarer than
/// [`CANDIDATE_FALSE_RATE`]. Patterns that `may_match` cannot narrow down (any condition that
/// can sit away from the start) or that it only narrows a little (a short prefix together with
/// a suffix, say) keep the full check on the GPU.
pub fn reports_candidates(patterns: &Patterns) -> bool {
    let mut false_rate = 0.0;
    for group in patterns.groups() {
        // How likely a random x passes may_match for this group, and how likely it matches.
        let Some(may) = top_word_chance(group) else {
            return false;
        };
        let holds: f64 = group
            .conditions()
            .iter()
            .map(|condition| {
                places(condition)
                    .iter()
                    .map(|place| chance(place.iter().map(|c| c.mask.count_ones()).sum()))
                    .sum::<f64>()
                    .min(1.0)
            })
            .product();
        false_rate += (may - holds).max(0.0);
    }
    false_rate <= CANDIDATE_FALSE_RATE
}

/// How likely a random x passes may_match's test for `group`, or None if the group has no test
/// (then may_match lets every x through).
fn top_word_chance(group: &crate::pattern::Group) -> Option<f64> {
    let mut may = 1.0;
    let mut decided = false;
    for condition in group.conditions() {
        let firsts: Option<Vec<Compare>> = places(condition)
            .iter()
            .map(|place| place.iter().find(|compare| compare.word == 0).copied())
            .collect();
        // As in write_may_match: a condition rules nothing out if some place does not touch
        // word 0 or its mask there is not all top bits.
        if let Some(firsts) = firsts
            && firsts
                .iter()
                .all(|c| c.mask.leading_ones() + c.mask.trailing_zeros() == 32)
        {
            decided = true;
            may *= firsts
                .iter()
                .map(|c| chance(c.mask.count_ones()))
                .sum::<f64>()
                .min(1.0);
        }
    }
    decided.then_some(may)
}

/// The most of the x that the filter may let through for [`queues_checks`] to hold.
const QUEUE_PASS_RATE: f64 = 0.5;

/// Whether the kernel for `patterns`, if [`reports_candidates`] does not hold, should queue the
/// x that its filter (`may_match` and `may_match_low`) lets through and match them together
/// (`shaders/check_queued.wgsl`), instead of matching each one where it gets through
/// (`shaders/check.wgsl`).
///
/// Threads that run together wait for each other at the full match, so with check.wgsl it takes
/// as long as if every x had got through as soon as one of a warp has. Queued, the matches run
/// on full warps. That pays when the filter lets few x through: for a suffix of 8 characters
/// (one x in 20), the kernel ran 24 to 40% faster on the RTX 4080 and the UHD 770. When it lets
/// nearly every x through (a suffix of 7 characters or less, any contains), the queue only costs
/// time, 8% on the UHD 770.
pub fn queues_checks(patterns: &Patterns) -> bool {
    // may_match and may_match_low each let an x through if some group may hold.
    let groups = patterns.groups();
    let top = groups
        .iter()
        .map(|group| top_word_chance(group).unwrap_or(1.0))
        .sum::<f64>()
        .min(1.0);
    let low = match suffix_frac_bits(patterns) {
        Some(r) => (groups.len() as f64 * chance(r)).min(1.0),
        None => 1.0,
    };
    // An x stands for three keys.
    (3.0 * top * low).min(1.0) <= QUEUE_PASS_RATE
}

/// 2^-bits: how likely `bits` random bits all have given values.
fn chance(bits: u32) -> f64 {
    0.5f64.powi(bits as i32)
}

/// The WGSL for `patterns` when [`reports_candidates`] is true: only what search.wgsl's
/// candidate check needs. Defines `NO_MATCH`, `may_match` (as in [`wgsl`]) and a
/// `load_checksum_table` that does nothing, since the CPU works out any checksum.
pub fn wgsl_candidates(patterns: &Patterns) -> String {
    let mut out = String::new();
    let w = &mut out;
    let _ = writeln!(
        w,
        "// Generated by matcher.rs for {patterns}: candidates only."
    );
    let _ = writeln!(w, "const NO_MATCH = 0xffffffffu;");
    let _ = writeln!(w, "fn load_checksum_table(local_index: u32) {{}}");
    write_may_match(w, patterns);
    out
}

/// The numbers of x's low bits that `shaders/field_limbs.wgsl` has a `fe_suffix_fracs_<r>` for
/// (crates/fieldgen's SUFFIX_BITS): what an 8, 9 and 10 character suffix fixes of x.
const SUFFIX_FRAC_BITS: [u32; 3] = [6, 11, 16];

/// The low bits of x that the single-place conditions of `group` fix: how many of them, from
/// bit 0 up without a gap, and their value. x's low 32 bits are word 7 of the string.
fn fixed_low_bits(group: &crate::pattern::Group) -> (u32, u32) {
    let (mut mask, mut value) = (0u32, 0u32);
    for condition in group.conditions() {
        if let [place] = places(condition).as_slice() {
            for c in place.iter().filter(|c| c.word == X_WORDS - 1) {
                mask |= c.mask;
                value |= c.value;
            }
        }
    }
    let bits = mask.trailing_ones();
    (bits, value & low_mask(bits))
}

fn low_mask(bits: u32) -> u32 {
    if bits >= 32 {
        u32::MAX
    } else {
        (1 << bits) - 1
    }
}

/// The low bits that the filter on x's low bits uses (see [`write_may_match_low`]): the most
/// of [`SUFFIX_FRAC_BITS`] that every group fixes, or None if some group fixes fewer than any.
fn suffix_frac_bits(patterns: &Patterns) -> Option<u32> {
    patterns
        .groups()
        .iter()
        .map(|group| {
            let (bits, _) = fixed_low_bits(group);
            SUFFIX_FRAC_BITS.into_iter().filter(|&r| r <= bits).max()
        })
        .min()
        .flatten()
}

/// `suffix_fracs`, `SUFFIX_FRAC_WIDTHS` and `may_match_low` (see [`wgsl`]).
///
/// fe_suffix_fracs_<r> gives, for each of x, BETA * x and BETA^2 * x made canonical (y), a
/// range of 32-bit values that holds floor(2^32 frac(2^-r y / p)), whose top r bits j are
/// -y / p mod 2^r. So the low r bits v of y that a group wants fix j = -v / p mod 2^r, and the
/// group can only hold if the range meets j 2^(32 - r) .. (j + 1) 2^(32 - r).
fn write_may_match_low(w: &mut String, patterns: &Patterns) {
    let Some(r) = suffix_frac_bits(patterns) else {
        let _ = writeln!(w, "const SUFFIX_FRAC_WIDTHS = vec3<u32>();");
        let _ = writeln!(w, "fn suffix_fracs(a: Fe) -> vec3<u32> {{");
        let _ = writeln!(w, "    return vec3<u32>();");
        let _ = writeln!(w, "}}");
        let _ = writeln!(w, "fn may_match_low(lo: u32, width: u32) -> bool {{");
        let _ = writeln!(w, "    return true;");
        let _ = writeln!(w, "}}");
        return;
    };
    let _ = writeln!(w, "const SUFFIX_FRAC_WIDTHS = SUFFIX_FRAC_WIDTHS_{r};");
    let _ = writeln!(w, "fn suffix_fracs(a: Fe) -> vec3<u32> {{");
    let _ = writeln!(w, "    return fe_suffix_fracs_{r}(a);");
    let _ = writeln!(w, "}}");
    let _ = writeln!(w, "fn may_match_low(lo: u32, width: u32) -> bool {{");
    let size = 1u32 << (32 - r);
    for group in patterns.groups() {
        let (_, value) = fixed_low_bits(group);
        let j = 0u32.wrapping_sub((value & low_mask(r)).wrapping_mul(P_INV)) & low_mask(r);
        let start = j << (32 - r);
        // lo ..= lo + width meets start .. start + size (mod 2^32).
        let _ = writeln!(
            w,
            "    if lo - {start:#010x}u + width < {size:#010x}u + width {{"
        );
        let _ = writeln!(w, "        return true;");
        let _ = writeln!(w, "    }}");
    }
    let _ = writeln!(w, "    return false;");
    let _ = writeln!(w, "}}");
}

/// 1 / p mod 2^32, for secp256k1's p, whose low word is 0xfffffc2f.
const P_INV: u32 = {
    let p0 = 0xffff_fc2fu32;
    let mut inv = p0;
    let mut i = 0;
    // Each step doubles the bits that are right (p0 is its own inverse mod 8).
    while i < 5 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(p0.wrapping_mul(inv)));
        i += 1;
    }
    inv
};

/// `may_match`: a group may hold if each of its conditions has a place whose comparison on
/// word 0 (if it has one) holds somewhere in the range. A comparison on the top bits (all a
/// prefix makes) holds on the range value ..= value + !mask, and two ranges on the circle meet
/// when one starts in the other. Any other comparison is taken to hold.
fn write_may_match(w: &mut String, patterns: &Patterns) {
    let _ = writeln!(w, "fn may_match(lo: u32, width: u32) -> bool {{");
    let mut groups = Vec::new();
    for group in patterns.groups() {
        let mut tests = Vec::new();
        for condition in group.conditions() {
            let places = places(condition);
            let firsts: Option<Vec<Compare>> = places
                .iter()
                .map(|place| place.iter().find(|compare| compare.word == 0).copied())
                .collect();
            match firsts {
                // Some place does not touch word 0: the condition can hold whatever it is.
                None => {}
                Some(firsts) if firsts.is_empty() => tests.push("false".to_string()),
                Some(firsts) => {
                    let any: Vec<String> = firsts
                        .iter()
                        .map(|c| {
                            if c.mask.leading_ones() + c.mask.trailing_zeros() != 32 {
                                return "true".to_string();
                            }
                            let starts_in_range = format!("{:#010x}u - lo <= width", c.value);
                            if c.mask == u32::MAX {
                                return starts_in_range;
                            }
                            format!(
                                "({starts_in_range}) | (lo - {:#010x}u <= {:#010x}u)",
                                c.value, !c.mask
                            )
                        })
                        .collect();
                    tests.push(format!("({})", any.join(" | ")));
                }
            }
        }
        if tests.is_empty() {
            let _ = writeln!(w, "    return true;");
            let _ = writeln!(w, "}}");
            return;
        }
        groups.push(format!("({})", tests.join(" & ")));
    }
    let _ = writeln!(w, "    return {};", groups.join("\n        | "));
    let _ = writeln!(w, "}}");
}

/// Groups that get a bit of their own in `first_tests`: bit 31 stands for all the later ones,
/// which have no first test.
const FIRST_TEST_GROUPS: usize = 31;

/// The first test of a condition that comes first in its group, as a WGSL bool on s0..s7, or
/// `None` if it has none: the comparisons on x and the first step of checksum bits of a
/// condition with one place, the gate of a contains. Every x the condition holds for passes it,
/// and nearly every other x fails it.
fn first_test(places: &[Vec<Compare>]) -> Option<String> {
    match places {
        [] => Some("false".to_string()),
        [only] => {
            let (x, checksum) = split(only);
            let mut parts: Vec<String> = x.iter().map(|&c| format!("({})", all(&[c]))).collect();
            if let Some(step) = checksum_steps(&checksum).first() {
                parts.push(format!("({step})"));
            }
            (!parts.is_empty()).then(|| parts.join(" & "))
        }
        many if single_checksum_tail(many) => {
            // The gate of the places in x, or the first step of the checksum's bits. Without
            // a first test, every x went on to the rest of the match, and a warp ran the gate
            // and two steps of checksum bits for each of the three x one at a time.
            let (last, rest) = many.split_last().unwrap();
            let gate = contains_gate(rest)?;
            let mut parts: Vec<String> = gate.iter().map(|&c| format!("({})", all(&[c]))).collect();
            let (_, checksum) = split(last);
            parts.push(format!("({})", checksum_steps(&checksum).first()?));
            Some(parts.join(" | "))
        }
        many => contains_gate(many).map(|gate| {
            let parts: Vec<_> = gate.iter().map(|&c| format!("({})", all(&[c]))).collect();
            parts.join(" | ")
        }),
    }
}

/// `fn first_tests(x: U256) -> u32`: bit g for group g (g < [`FIRST_TEST_GROUPS`]) set if x
/// passes the first test of the group's first condition, or if there is none; bit 31 set if
/// there is a later group. 0 means that no group holds. `matching_group_after(x, passed)` with
/// `passed = first_tests(x)` is `matching_group(x)` without those first tests.
///
/// They are kept apart so that the check shaders can run the first tests of x, BETA * x and
/// BETA^2 * x one after the other, and the rest only for those that pass, one at a time: in a
/// loop over all three, a group of 32 threads (the RTX 4080's) runs the second step of a
/// suffix's checksum bits for each of the three whenever one of its threads got past the first,
/// which is most of the time.
fn write_first_tests(w: &mut String, firsts: &[Option<String>]) {
    let _ = writeln!(w, "fn first_tests(x: U256) -> u32 {{");
    for i in 0..X_WORDS {
        let _ = writeln!(w, "    let s{i} = x[{}];", X_WORDS - 1 - i);
    }
    let mut bits = Vec::new();
    for (g, first) in firsts.iter().enumerate() {
        let bit = 1u32 << g.min(FIRST_TEST_GROUPS);
        bits.push(match first {
            Some(test) => format!("select(0u, {bit:#x}u, {test})"),
            None => format!("{bit:#x}u"),
        });
    }
    if bits.is_empty() {
        bits.push("0u".to_string());
    }
    let _ = writeln!(w, "    return {};", bits.join("\n        | "));
    let _ = writeln!(w, "}}");
}

/// Code that leaves `holds` true only if it was and one of `places` matches. With `skip`, the
/// condition comes first in group `skip`, and `passed` (see [`write_first_tests`]) says whether
/// x passed its [`first_test`], which is not done again.
fn write_condition(w: &mut String, places: &[Vec<Compare>], skip: Option<usize>) {
    let passed = skip.map(|g| format!("((passed >> {g}u) & 1u) != 0u"));
    let _ = writeln!(w, "        if holds {{");
    match places {
        // Cannot match anywhere (a contains whose every place is impossible).
        [] => {
            let _ = writeln!(w, "            holds = false;");
        }
        [only] => {
            let (x, checksum) = split(only);
            let steps = checksum_steps(&checksum);
            if let Some(passed) = &passed {
                let _ = writeln!(w, "            holds = {passed};");
                write_checksum_steps(w, "            ", &steps[1.min(steps.len())..]);
            } else {
                let _ = writeln!(w, "            holds = {};", all(&x));
                write_checksum_steps(w, "            ", &steps);
            }
        }
        many if single_checksum_tail(many) => {
            // Keep the OR inside this condition. On failure of the payload
            // check, try the six checksum characters as a single suffix.
            let (last, rest) = many.split_last().unwrap();
            // With `passed`, x passed the first test (the gate of `rest` or the first step of
            // `last`'s checksum bits): only those go on.
            if let Some(passed) = &passed {
                let _ = writeln!(w, "            holds = {passed};");
                let _ = writeln!(w, "            if holds {{");
            }
            write_condition(w, rest, None);
            let _ = writeln!(w, "            if !holds {{");
            let _ = writeln!(w, "                holds = true;");
            write_condition(w, std::slice::from_ref(last), None);
            let _ = writeln!(w, "            }}");
            if passed.is_some() {
                let _ = writeln!(w, "            }}");
            }
        }
        many => {
            // First rule out as many places as possible using x alone. Only the full
            // comparisons below decide whether a place matches.
            let gate = contains_gate(many);
            // (None if some place is all checksum: the gate could not rule anything out.)
            if let Some(gate) = &gate {
                let parts: Vec<_> = gate.iter().map(|&c| format!("({})", all(&[c]))).collect();
                let failed = match &passed {
                    Some(passed) => format!("!({passed})"),
                    None => format!("!({})", parts.join(" | ")),
                };
                let _ = writeln!(w, "            if {failed} {{");
                let _ = writeln!(w, "                holds = false;");
                let _ = writeln!(w, "            }}");
                let _ = writeln!(w, "            if holds {{");
            }
            let _ = writeln!(w, "            var found = false;");
            for place in many {
                let (x, checksum) = split(place);
                if checksum.is_empty() {
                    let _ = writeln!(w, "            found = found || ({});", all(&x));
                } else {
                    let _ = writeln!(w, "            if !found && ({}) {{", all(&x));
                    write_ensure_checksum(w, "                ");
                    let _ = writeln!(w, "                found = {};", all(&checksum));
                    let _ = writeln!(w, "            }}");
                }
            }
            let _ = writeln!(w, "            holds = found;");
            if gate.is_some() {
                let _ = writeln!(w, "            }}");
            }
        }
    }
    let _ = writeln!(w, "        }}");
}

/// The fewest bits a test that [`contains_gate`] merges from two keeps. About one x in 2^bits
/// gets through such a test, and a warp waits for all of its threads (32 on the RTX 4080) to
/// run the full comparisons when one gets through, so too few would make them common.
const MIN_GATE_BITS: u32 = 18;

/// Pick the most selective comparison on x for each place. Nearby places can share one
/// test on the same word, particularly for repeating text: keep only bits that both masks
/// require and on which both values agree. Either original match implies the shared test.
fn contains_gate(places: &[Vec<Compare>]) -> Option<Vec<Compare>> {
    let mut gate: Vec<Compare> = Vec::new();
    for place in places {
        let &c = place
            .iter()
            .filter(|c| c.word < X_WORDS)
            .max_by_key(|c| c.mask.count_ones())?;
        if let Some(last) = gate.last_mut()
            && last.word == c.word
        {
            let common = last.mask & c.mask & !(last.value ^ c.value);
            if common.count_ones() >= MIN_GATE_BITS {
                last.mask = common;
                last.value &= common;
                continue;
            }
        }
        gate.push(c);
    }
    Some(gate)
}

/// The comparisons on x alone, then those that need the checksum.
fn split(place: &[Compare]) -> (Vec<Compare>, Vec<Compare>) {
    place.iter().partition(|compare| compare.word < X_WORDS)
}

/// The comparisons joined with `&&`, or `true` if there are none.
fn all(compares: &[Compare]) -> String {
    if compares.is_empty() {
        return "true".to_string();
    }
    let parts: Vec<String> = compares
        .iter()
        .map(|c| {
            if c.mask == u32::MAX {
                format!("s{} == {:#010x}u", c.word, c.value)
            } else {
                format!("(s{} & {:#010x}u) == {:#010x}u", c.word, c.mask, c.value)
            }
        })
        .collect();
    parts.join(" && ")
}

/// Checksum bits a check looks at in one step of [`checksum_steps`].
const CHECKSUM_BITS_PER_STEP: usize = 4;

/// Code that leaves `holds` true only if it was and every one of `steps` holds.
fn write_checksum_steps(w: &mut String, indent: &str, steps: &[String]) {
    for step in steps {
        let _ = writeln!(w, "{indent}if holds {{");
        let _ = writeln!(w, "{indent}    holds = {step};");
        let _ = writeln!(w, "{indent}}}");
    }
}

/// Tests, as WGSL bools, that together hold only if the checksum bits that `compares` (on
/// words 8 and 9) look at have their values, without the whole checksum.
///
/// Each checksum bit is a constant XORed with the parity of some of x's bits, since the
/// checksum is linear over GF(2): bit j is `parity(x & M_j)` for the mask M_j of x's bits whose
/// [`bit_contribution`] has bit j. That is 8 ANDs, 7 XORs and a popcount for each bit, against
/// 64 table lookups for the whole checksum, and the bits are checked a few at a time, stopping
/// at the first that differs: half of the x get past each bit, so a group of 32 threads is
/// usually done after two steps.
fn checksum_steps(compares: &[Compare]) -> Vec<String> {
    // (bit of the checksum, value it must have), from the most significant.
    let mut wanted = Vec::new();
    for c in compares {
        for b in (0..32).rev().filter(|b| (c.mask >> b) & 1 == 1) {
            // s8 holds checksum bits 29..2 in its bits 27..0 (its top 4 bits, the padding, are
            // never compared), s9 bits 1 and 0 in 31 and 30.
            let bit = match c.word {
                8 => b + 2,
                9 => b - 30,
                _ => unreachable!("only words 8 and 9 hold the checksum"),
            };
            wanted.push((bit, (c.value >> b) & 1));
        }
    }
    let base = checksum_base();
    let mut steps = Vec::new();
    for step in wanted.chunks(CHECKSUM_BITS_PER_STEP) {
        let mut parities = Vec::new();
        let mut expected = 0u32;
        for (k, &(bit, value)) in step.iter().enumerate() {
            // s(7 - w) is x's word w.
            let terms: Vec<String> = checksum_bit_masks(bit)
                .iter()
                .enumerate()
                .filter(|&(_, &mask)| mask != 0)
                .map(|(word, mask)| format!("(s{} & {mask:#010x}u)", 7 - word))
                .collect();
            let shift = if k == 0 {
                String::new()
            } else {
                format!(" << {k}u")
            };
            parities.push(format!(
                "((countOneBits({}) & 1u){shift})",
                terms.join(" ^ ")
            ));
            expected |= (value ^ ((base >> bit) & 1)) << k;
        }
        steps.push(format!("({}) == {expected}u", parities.join(" | ")));
    }
    steps
}

fn write_ensure_checksum(w: &mut String, indent: &str) {
    let _ = writeln!(w, "{indent}if !have_checksum {{");
    let _ = writeln!(w, "{indent}    let c = npub_checksum(x);");
    // The checksum's 30 bits start right after the 4 padding bits of word 8.
    let _ = writeln!(w, "{indent}    s8 = c >> 2u;");
    let _ = writeln!(w, "{indent}    s9 = (c & 3u) << 30u;");
    let _ = writeln!(w, "{indent}    have_checksum = true;");
    let _ = writeln!(w, "{indent}}}");
}

/// The checksum table in workgroup memory, its loader, and `npub_checksum`, unrolled.
fn write_checksum(w: &mut String) {
    let _ = writeln!(
        w,
        "@group(0) @binding(2) var<storage, read> checksum_source: array<u32>;"
    );
    let _ = writeln!(
        w,
        "var<workgroup> checksum_table: array<u32, {CHECKSUM_TABLE_WORDS}>;"
    );
    let _ = writeln!(w, "fn load_checksum_table(local_index: u32) {{");
    let _ = writeln!(
        w,
        "    for (var i = local_index; i < {CHECKSUM_TABLE_WORDS}u; i += 64u) {{"
    );
    let _ = writeln!(w, "        checksum_table[i] = checksum_source[i];");
    let _ = writeln!(w, "    }}");
    let _ = writeln!(w, "    workgroupBarrier();");
    let _ = writeln!(w, "}}");
    let _ = writeln!(
        w,
        "// The npub checksum of x: 30 bits, the first checksum character on top."
    );
    let _ = writeln!(w, "fn npub_checksum(x: U256) -> u32 {{");
    let _ = writeln!(w, "    var c = {:#010x}u;", checksum_base());
    for limb in 0..8 {
        let _ = writeln!(w, "    let x{limb} = x[{limb}];");
        for k in 0..8 {
            let nibble = limb * 8 + k;
            let _ = writeln!(
                w,
                "    c ^= checksum_table[{}u + ((x{limb} >> {}u) & 15u)];",
                nibble * 16,
                4 * k
            );
        }
    }
    let _ = writeln!(w, "    return c;");
    let _ = writeln!(w, "}}");
}

/// The table `npub_checksum` reads: entry 16·j + v is what nibble j of x (bits 4j..4j+3,
/// counting from the least significant) contributes to the checksum when it is v.
pub fn checksum_table() -> Vec<u32> {
    let bits: Vec<u32> = (0..256).map(bit_contribution).collect();
    let mut table = vec![0; CHECKSUM_TABLE_WORDS];
    for nibble in 0..64 {
        for v in 0..16 {
            table[nibble * 16 + v] = (0..4)
                .filter(|b| (v >> b) & 1 == 1)
                .fold(0, |acc, b| acc ^ bits[4 * nibble + b]);
        }
    }
    table
}

/// The generator of bech32's checksum code (BIP-173).
const GEN: [u32; 5] = [
    0x3b6a_57b2,
    0x2650_8e6d,
    0x1ea1_19fa,
    0x3d42_33dd,
    0x2a14_62b3,
];

/// "npub" as the checksum sees it: the high bits of each letter, a 0, then the low bits.
const HRP: [u32; 9] = [3, 3, 3, 3, 0, 14, 16, 21, 2];

/// Data characters: x's 256 bits and 4 bits of padding, 5 at a time.
const DATA_CHARS: usize = 52;

/// One step of bech32's polymod.
fn polymod_step(chk: u32, v: u32) -> u32 {
    let top = chk >> 25;
    let mut next = ((chk & 0x01ff_ffff) << 5) ^ v;
    for (i, gen_value) in GEN.iter().enumerate() {
        if (top >> i) & 1 == 1 {
            next ^= gen_value;
        }
    }
    next
}

/// The checksum of x = 0.
fn checksum_base() -> u32 {
    let mut chk = 1;
    for v in HRP {
        chk = polymod_step(chk, v);
    }
    for _ in 0..DATA_CHARS + 6 {
        chk = polymod_step(chk, 0);
    }
    chk ^ 1
}

/// What bit `i` of x (0 = least significant) adds to the checksum when it is set.
fn bit_contribution(i: usize) -> u32 {
    // Character g holds bits 255 − 5g (its top bit) down to 251 − 5g.
    let g = (255 - i) / 5;
    let bit_in_char = i + 5 * g - 251;
    // polymod is linear, so start from 0 and feed only this bit.
    let mut chk = polymod_step(0, 1 << bit_in_char);
    for _ in g + 1..DATA_CHARS + 6 {
        chk = polymod_step(chk, 0);
    }
    chk
}

/// For each of x's 8 words, from the least significant, the bits whose contribution has bit
/// `bit` of the checksum: that bit is the checksum of x = 0's XORed with the parity of x under
/// these masks.
fn checksum_bit_masks(bit: usize) -> [u32; 8] {
    core::array::from_fn(|word| {
        (0..32)
            .filter(|b| (bit_contribution(32 * word + b) >> bit) & 1 == 1)
            .fold(0, |m, b| m | 1 << b)
    })
}

/// The 5-bit value of a bech32 character, which must be in [`ALPHABET`].
fn char_value(c: u8) -> u32 {
    ALPHABET
        .iter()
        .position(|&a| a == c)
        .expect("checked by Condition::new") as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nip19;

    /// x as 8 little-endian limbs, from 32 big-endian bytes.
    fn limbs(bytes: &[u8; 32]) -> [u32; 8] {
        core::array::from_fn(|j| {
            u32::from_be_bytes(bytes[32 - 4 * (j + 1)..32 - 4 * j].try_into().unwrap())
        })
    }

    /// The checksum characters' values, the way the CPU encoder writes them.
    fn checksum_from_npub(bytes: &[u8; 32]) -> u32 {
        let npub = nip19::npub(bytes);
        npub.as_bytes()[npub.len() - 6..]
            .iter()
            .fold(0, |acc, &c| (acc << 5) | char_value(c))
    }

    #[test]
    fn checksum_table_agrees_with_bech32() {
        let table = checksum_table();
        let mut state = 0x1234_5678_9abc_def0u64;
        for case in 0..500 {
            let mut bytes = [0u8; 32];
            for byte in &mut bytes {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                *byte = (state >> 56) as u8;
            }
            if case == 0 {
                bytes = [0; 32];
            } else if case == 1 {
                bytes = [0xff; 32];
            }
            let x = limbs(&bytes);
            let mut chk = checksum_base();
            for nibble in 0..64 {
                chk ^= table[nibble * 16 + ((x[nibble / 8] >> (4 * (nibble % 8))) & 15) as usize];
            }
            assert_eq!(chk, checksum_from_npub(&bytes), "case {case}");
            // And bit by bit, as the parity of x under checksum_bit_masks.
            for bit in 0..30 {
                let masked = checksum_bit_masks(bit)
                    .iter()
                    .zip(x)
                    .fold(0, |acc, (mask, word)| acc ^ (mask & word));
                let parity = (checksum_base() >> bit) ^ masked.count_ones();
                assert_eq!(parity & 1, (chk >> bit) & 1, "case {case}, bit {bit}");
            }
        }
    }

    #[test]
    // The binary literals are grouped by character (5 bits).
    #[allow(clippy::unusual_byte_groupings)]
    fn places_of_a_prefix_and_a_suffix() {
        let prefix = Condition::new(Kind::Prefix, "zzzzzzzz").unwrap();
        // z = 2 = 00010: eight of them are 40 bits.
        assert_eq!(
            places(&prefix),
            vec![vec![
                Compare {
                    word: 0,
                    mask: u32::MAX,
                    value: 0b00010_00010_00010_00010_00010_00010_00, // 6.4 characters
                },
                Compare {
                    word: 1,
                    mask: 0xff00_0000,
                    value: 0b010_00010 << 24
                },
            ]]
        );
        // The last character is the low 5 bits of the checksum, the bottom of word 9's top 2
        // bits and word 8's low 3 bits.
        let suffix = Condition::new(Kind::Suffix, "l").unwrap();
        assert_eq!(
            places(&suffix),
            vec![vec![
                Compare {
                    word: 8,
                    mask: 0b111,
                    value: 0b111
                },
                Compare {
                    word: 9,
                    mask: 0xc000_0000,
                    value: 0xc000_0000
                },
            ]]
        );
    }

    #[test]
    fn p_inv_inverts_the_low_word_of_p() {
        assert_eq!(0xffff_fc2fu32.wrapping_mul(P_INV), 1);
    }

    #[test]
    fn low_bits_for_long_suffixes() {
        let bits = |groups: &[&str]| {
            let groups = groups.iter().map(|g| g.parse().unwrap()).collect();
            suffix_frac_bits(&Patterns::new(groups).unwrap())
        };
        // 6 characters are all checksum, 7 fix one bit of x, 8 six, 9 eleven, 10 sixteen.
        assert_eq!(bits(&["suffix:zzzzzz"]), None);
        assert_eq!(bits(&["suffix:szzzzzz"]), None);
        assert_eq!(bits(&["suffix:zszzzzzz"]), Some(6));
        assert_eq!(bits(&["suffix:zzszzzzzz"]), Some(11));
        assert_eq!(bits(&["suffix:zzzszzzzzz"]), Some(16));
        assert_eq!(bits(&["suffix:zzzzzzzszzzzzz"]), Some(16));
        // Every group needs it.
        assert_eq!(bits(&["suffix:zzszzzzzz", "suffix:zszzzzzz"]), Some(6));
        assert_eq!(bits(&["suffix:zzszzzzzz", "prefix:zzzzzzzz"]), None);
        assert_eq!(bits(&["prefix:zzzzzzzz,suffix:zzszzzzzz"]), Some(11));
        assert_eq!(bits(&["contains:zzszzzzzz"]), None);
    }

    #[test]
    fn field_has_fe_suffix_fracs_for_every_suffix_frac_bits() {
        for r in SUFFIX_FRAC_BITS {
            assert!(crate::shader::FIELD.contains(&format!("fn fe_suffix_fracs_{r}(")));
        }
    }

    #[test]
    fn candidates_only_for_patterns_the_top_word_decides() {
        let candidates = |groups: &[&str]| {
            let groups = groups.iter().map(|g| g.parse().unwrap()).collect();
            reports_candidates(&Patterns::new(groups).unwrap())
        };
        // Short prefixes: may_match is the whole match. Long ones: rarely wrong.
        assert!(candidates(&["prefix:q"]));
        assert!(candidates(&["prefix:zzzzzzzz"]));
        assert!(candidates(&["prefix:q", "prefix:7z"]));
        // A long prefix may come with more; a short one would let too much through.
        assert!(candidates(&["prefix:zzzzz,suffix:xyz"]));
        assert!(!candidates(&["prefix:zap,suffix:xyz"]));
        // Nothing to go on from the top word.
        assert!(!candidates(&["suffix:zzzzzz"]));
        assert!(!candidates(&["contains:zzzzzzzz"]));
        assert!(!candidates(&["prefix:zzzzzzzz", "contains:zzzz"]));
    }

    #[test]
    fn queues_checks_when_the_filter_lets_few_x_through() {
        let queues = |groups: &[&str]| {
            let groups = groups.iter().map(|g| g.parse().unwrap()).collect();
            queues_checks(&Patterns::new(groups).unwrap())
        };
        // Suffixes of 8 characters or more: the low bits of x rule most keys out.
        assert!(queues(&["suffix:zszzzzzz"]));
        assert!(queues(&["suffix:zzszzzzzz", "suffix:zszzzzzz"]));
        assert!(queues(&["prefix:zzzzzzzz,suffix:zzszzzzzz"]));
        // A prefix that comes with more.
        assert!(queues(&["prefix:zap,suffix:xyz"]));
        // So many groups that most x get through.
        let many: Vec<String> = ALPHABET[..12]
            .iter()
            .map(|&c| format!("suffix:{}szzzzzz", c as char))
            .collect();
        let many: Vec<&str> = many.iter().map(String::as_str).collect();
        assert!(!queues(&many));
        // Nothing rules keys out.
        assert!(!queues(&["suffix:zzzzzz"]));
        assert!(!queues(&["suffix:szzzzzz"]));
        assert!(!queues(&["contains:zzzzzzzz"]));
        assert!(!queues(&["prefix:zzzzzzzz", "contains:zzzz"]));
        assert!(!queues(&["suffix:zzszzzzzz", "prefix:zzzzzzzz"]));
    }

    /// Texts for the tests of [`contains_gate`]: repeating ones, which share many bits between
    /// places, and one that does not repeat.
    const GATE_TEXTS: [&str; 5] = ["zzzzzzzz", "qqqqqqqq", "qpqpqpqp", "qqqqqqqp", "qjxp0a7vz"];

    #[test]
    fn contains_gate_covers_every_possible_place() {
        for text in GATE_TEXTS {
            let positions = places(&Condition::new(Kind::Contains, text).unwrap());
            let gate = contains_gate(&positions).unwrap();
            // For each position, at least one gate test must follow from the bits fixed
            // by that position, for every possible choice of the remaining bits.
            for position in positions {
                assert!(gate.iter().any(|test| position.iter().any(|c| {
                    test.word == c.word
                        && test.mask & c.mask == test.mask
                        && test.mask & c.value == test.value
                })));
            }
        }
        let short = Condition::new(Kind::Contains, "qq").unwrap();
        assert!(contains_gate(&places(&short)).is_none());
    }

    #[test]
    fn contains_gate_merges_repeated_text() {
        let positions = places(&Condition::new(Kind::Contains, "zzzzzzzz").unwrap());
        let gate = contains_gate(&positions).unwrap();
        assert!(gate.len() < positions.len() / 2);
    }

    #[test]
    fn contains_gate_keeps_min_gate_bits_when_merging() {
        let mut merged = 0;
        for text in GATE_TEXTS {
            let positions = places(&Condition::new(Kind::Contains, text).unwrap());
            for test in contains_gate(&positions).unwrap() {
                if positions.iter().flatten().all(|&c| c != test) {
                    merged += 1;
                    assert!(
                        test.mask.count_ones() >= MIN_GATE_BITS,
                        "{text}: {test:?} keeps too few bits"
                    );
                }
            }
        }
        assert!(merged > 0, "the texts should give merged tests");
    }

    #[test]
    fn contains_skips_impossible_places() {
        // x = 6 = 00110: over the padding (character 51) it would need ones there.
        let condition = Condition::new(Kind::Contains, "x").unwrap();
        assert_eq!(places(&condition).len(), NPUB_CHARS - 1);
        // s = 16 = 10000 fits: only x's lowest bit is compared there.
        let condition = Condition::new(Kind::Contains, "s").unwrap();
        let all = places(&condition);
        assert_eq!(all.len(), NPUB_CHARS);
        assert_eq!(
            all[51],
            vec![Compare {
                word: 7,
                mask: 1,
                value: 1
            }]
        );
    }
}
