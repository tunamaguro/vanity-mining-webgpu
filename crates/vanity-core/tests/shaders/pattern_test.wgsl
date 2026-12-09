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

// Bit 0: may_match(top), bit 1: may_match(top - 1), with top the case's top word: both should
// be set wherever matching_group finds a group.
@compute @workgroup_size(64)
fn test_may_match(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&cases) {
        return;
    }
    let top = cases[i][7];
    out[i] = select(0u, 1u, may_match(top)) | select(0u, 2u, may_match(top - 1u));
}
