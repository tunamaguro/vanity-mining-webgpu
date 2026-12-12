// Test kernels for shaders/u256.wgsl (appended after it). Case i reads a[i] and b[i]
// and writes its results to out[i * words_per_case ..].

@group(0) @binding(0) var<storage, read> a: array<U256>;
@group(0) @binding(1) var<storage, read> b: array<U256>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

// 9 words per case: the 8 limbs, then the carry.
@compute @workgroup_size(64)
fn test_add(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    write_carry(i, u256_add(a[i], b[i]));
}

// 9 words per case: the 8 limbs, then the borrow.
@compute @workgroup_size(64)
fn test_sub(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    write_carry(i, u256_sub(a[i], b[i]));
}

fn write_carry(i: u32, result: U256Carry) {
    for (var j = 0u; j < 8u; j++) {
        out[i * 9u + j] = result.value[j];
    }
    out[i * 9u + 8u] = result.carry;
}
