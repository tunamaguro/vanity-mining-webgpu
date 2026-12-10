// Test kernels for shaders/field.wgsl (appended after u256.wgsl and field.wgsl).
// Case i reads a[i] (and b[i]) and writes 8 words to out[i * 8 ..]: the canonical result of
// the operation on the limbs of a[i] and b[i].

@group(0) @binding(0) var<storage, read> a: array<U256>;
@group(0) @binding(1) var<storage, read> b: array<U256>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn test_fe_add(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(fe_add(fe_from_u256(a[i]), fe_from_u256(b[i]))));
}

@compute @workgroup_size(64)
fn test_fe_sub(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(fe_sub(fe_from_u256(a[i]), fe_from_u256(b[i]))));
}

@compute @workgroup_size(64)
fn test_fe_mul(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(fe_mul(fe_from_u256(a[i]), fe_from_u256(b[i]))));
}

@compute @workgroup_size(64)
fn test_fe_sqr(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(fe_sqr(fe_from_u256(a[i]))));
}

@compute @workgroup_size(64)
fn test_fe_inv(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(fe_inv(fe_from_u256(a[i]))));
}

// u256_neg_sum works on canonical values directly, with no limbs.
@compute @workgroup_size(64)
fn test_u256_neg_sum(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, u256_neg_sum(a[i], b[i]));
}

fn store_result(i: u32, value: U256) {
    for (var j = 0u; j < 8u; j++) {
        out[i * 8u + j] = value[j];
    }
}
