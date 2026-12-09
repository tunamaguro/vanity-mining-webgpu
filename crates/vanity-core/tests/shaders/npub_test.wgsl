// Test kernels for shaders/npub.wgsl (appended after u256.wgsl and npub.wgsl).
// Case i writes its 58 characters to out[i * 58 ..].

@group(0) @binding(0) var<storage, read> xs: array<U256>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn test_npub_chars(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&xs) {
        return;
    }
    let s = npub_chars(xs[i]);
    for (var j = 0u; j < 58u; j++) {
        out[i * 58u + j] = s[j];
    }
}
