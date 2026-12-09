// Test kernels for shaders/field.wgsl (appended after u256.wgsl and field.wgsl).
// Case i reads a[i] (and b[i]) and writes 8 words to out[i * 8 ..].

@group(0) @binding(0) var<storage, read> a: array<U256>;
@group(0) @binding(1) var<storage, read> b: array<U256>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn test_fe_add(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_add(a[i], b[i]));
}

@compute @workgroup_size(64)
fn test_fe_sub(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_sub(a[i], b[i]));
}

// The 512-bit input is a[i] + b[i] * 2^256.
@compute @workgroup_size(64)
fn test_fe_reduce(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    let low = a[i];
    let high = b[i];
    var x: U512;
    for (var j = 0u; j < 8u; j++) {
        x[j] = low[j];
        x[j + 8u] = high[j];
    }
    store_result(i, fe_reduce(x));
}

@compute @workgroup_size(64)
fn test_fe_mul(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_mul(a[i], b[i]));
}

@compute @workgroup_size(64)
fn test_fe_sqr(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_sqr(a[i]));
}

@compute @workgroup_size(64)
fn test_fe_inv(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_inv(a[i]));
}

fn store_result(i: u32, value: U256) {
    for (var j = 0u; j < 8u; j++) {
        out[i * 8u + j] = value[j];
    }
}
