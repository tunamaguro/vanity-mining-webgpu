// Test kernels for the matcher that matcher.rs generates (appended after u256.wgsl and it).
//
// Bindings: 0 is the cases (x values), 1 is unused (the search kernel's params live there), 2
// is the checksum table, and 3 is the output, one word per case.

@group(0) @binding(0) var<storage, read> cases: array<U256>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn test_matching_group(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    load_checksum_table(local_index);
    let i = id.x;
    if i >= arrayLength(&cases) {
        return;
    }
    out[i] = matching_group(cases[i]);
}

// matching_group as check.wgsl does it: first_tests, then matching_group_after for a case that
// passes one. Should give what matching_group gives.
@compute @workgroup_size(64)
fn test_matching_group_split(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    load_checksum_table(local_index);
    let i = id.x;
    if i >= arrayLength(&cases) {
        return;
    }
    let passed = first_tests(cases[i]);
    out[i] = select(NO_MATCH, matching_group_after(cases[i], passed), passed != 0u);
}

// may_match on ranges that hold the case's top word: bit 0 for the top word alone, bit 1 for
// the range from 1 below (fe_top_word's), bit 2 for one WIDE_WIDTH wide from WIDE_BELOW below
// (both set by pattern.rs), bit 3 for one that starts at 0xffffffff and so wraps through 0. All
// should be set wherever matching_group finds a group.
@compute @workgroup_size(64)
fn test_may_match(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&cases) {
        return;
    }
    let top = cases[i][7];
    out[i] = select(0u, 1u, may_match(top, 0u)) | select(0u, 2u, may_match(top - 1u, 1u))
        | select(0u, 4u, may_match(top - WIDE_BELOW, WIDE_WIDTH))
        | select(0u, 8u, may_match(0xffffffffu, top + 1u));
}
