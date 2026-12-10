// Test kernel for npub_checksum, which the matcher from matcher.rs only defines for patterns
// that need the checksum. Appended after u256.wgsl, such a matcher and pattern_test.wgsl, whose
// bindings it uses.

@compute @workgroup_size(64)
fn test_npub_checksum(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    load_checksum_table(local_index);
    let i = id.x;
    if i >= arrayLength(&cases) {
        return;
    }
    out[i] = npub_checksum(cases[i]);
}
