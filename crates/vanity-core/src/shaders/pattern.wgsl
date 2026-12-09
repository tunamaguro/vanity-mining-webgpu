// Matching npub characters against the patterns. Needs npub.wgsl in front of it.
//
// The patterns are groups of conditions. A key is a hit when every condition of at least one
// group holds. Conditions look at the 58 characters after "npub1" (NpubChars).
//
// Check it with `cat u256.wgsl npub.wgsl pattern.wgsl | naga --stdin-file-path pattern.wgsl`
// (in src/shaders), and the behaviour with `cargo test --test pattern`.

const KIND_PREFIX = 0u;   // the characters start with the condition's text
const KIND_SUFFIX = 1u;   // they end with it
const KIND_CONTAINS = 2u; // it appears somewhere in them

// What matching_group returns when no group holds.
const NO_MATCH = 0xffffffffu;

struct Condition {
    // The group it belongs to. Groups are numbered 0, 1, 2, ..., and the conditions of one
    // group sit next to each other in `conditions`, in group order.
    group: u32,
    // One of the KIND_* values.
    kind: u32,
    // The length of the text, 1 to 58.
    len: u32,
    // The text as 5-bit values, like NpubChars. Only the first `len` are used.
    chars: array<u32, 58>,
}

// Every condition of every group; never empty. Binding 2, because the search kernel uses 0
// and 1.
@group(0) @binding(2) var<storage, read> conditions: array<Condition>;

// Whether c's text appears in `s` starting at position `start`.
fn text_at(c: Condition, s: NpubChars, start: u32) -> bool {
    for (var j = 0u; j < c.len; j++) {
        if s[start + j] != c.chars[j] {
            return false;
        }
    }
    return true;
}

// Whether `s` satisfies `c`.
fn condition_matches(c: Condition, s: NpubChars) -> bool {
    if c.kind == KIND_PREFIX {
        return text_at(c, s, 0u);
    }
    if c.kind == KIND_SUFFIX {
        return text_at(c, s, 58u - c.len);
    }
    // KIND_CONTAINS: try every place where the text fits.
    for (var start = 0u; start + c.len <= 58u; start++) {
        if text_at(c, s, start) {
            return true;
        }
    }
    return false;
}

// The first group whose conditions all hold for `s`, or NO_MATCH if none does.
fn matching_group(s: NpubChars) -> u32 {
    // Go through the conditions in order, remembering whether everything in the current group
    // has held so far. When the next group starts, the one that just ended is the answer if
    // it held.
    var group = conditions[0].group;
    var holds = true;
    for (var i = 0u; i < arrayLength(&conditions); i++) {
        let c = conditions[i];
        if c.group != group {
            if holds {
                return group;
            }
            group = c.group;
            holds = true;
        }
        // Once one condition has failed, the rest of the group need not be checked.
        if holds && !condition_matches(c, s) {
            holds = false;
        }
    }
    // Nothing comes after the last group to end it, so check it here.
    if holds {
        return group;
    }
    return NO_MATCH;
}
