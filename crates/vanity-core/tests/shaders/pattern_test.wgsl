// Test kernels for shaders/pattern.wgsl (appended after u256.wgsl, npub.wgsl and pattern.wgsl).
//
// Bindings: 0 is the cases, 1 is unused (the search kernel's params live there), 2 is
// `conditions` from pattern.wgsl, and 3 is the output, one word per case.

@group(0) @binding(0) var<storage, read> cases: array<NpubChars>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn test_matching_group(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&cases) {
        return;
    }
    out[i] = matching_group(cases[i]);
}
