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
