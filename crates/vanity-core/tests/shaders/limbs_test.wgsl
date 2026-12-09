// Test kernels for the Fe functions of shaders/field_limbs.wgsl on loose limbs (appended after
// u256.wgsl and field.wgsl). Case i reads a[i] (and b[i]) as limbs and writes the canonical
// result, 8 words, to out[i * 8 ..].

@group(0) @binding(0) var<storage, read> a: array<Fe>;
@group(0) @binding(1) var<storage, read> b: array<Fe>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn test_to_u256(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(a[i]));
}

@compute @workgroup_size(64)
fn test_add(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(fe_add(a[i], b[i])));
}

@compute @workgroup_size(64)
fn test_sub(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(fe_sub(a[i], b[i])));
}

@compute @workgroup_size(64)
fn test_mul(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(fe_mul(a[i], b[i])));
}

@compute @workgroup_size(64)
fn test_sqr(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(fe_sqr(a[i])));
}

@compute @workgroup_size(64)
fn test_inv(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(fe_inv(a[i])));
}

// out[i * 8] is fe_neg_sum_top_word, out[i * 8 + 1] the top word of -a - b.
@compute @workgroup_size(64)
fn test_neg_sum_top_word(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    let top = fe_to_u256(fe_sub(Fe(), fe_add(a[i], b[i])))[7];
    store_result(i, U256(fe_neg_sum_top_word(a[i], b[i]), top, 0u, 0u, 0u, 0u, 0u, 0u));
}

// out[i * 8] is fe_top_word, out[i * 8 + 1] the top word of fe_to_u256 (the rest is 0).
@compute @workgroup_size(64)
fn test_top_word(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, U256(fe_top_word(a[i]), fe_to_u256(a[i])[7], 0u, 0u, 0u, 0u, 0u, 0u));
}

fn store_result(i: u32, value: U256) {
    for (var j = 0u; j < 8u; j++) {
        out[i * 8u + j] = value[j];
    }
}

@compute @workgroup_size(64)
fn test_mul_wide(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(fe_mul_wide(a[i], b[i])));
}

// fe_add_wide and fe_sub_wide, times 1 (fe_mul_wide is the only function that takes them).
@compute @workgroup_size(64)
fn test_add_wide(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(fe_mul_wide(Fe(1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u), fe_add_wide(a[i], b[i]))));
}

@compute @workgroup_size(64)
fn test_sub_wide(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_to_u256(fe_mul_wide(Fe(1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u), fe_sub_wide(a[i], b[i]))));
}

// a[i] - b[i] - c with c = a[n - 1 - i].
@compute @workgroup_size(64)
fn test_sub2(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let n = arrayLength(&a);
    if i >= n {
        return;
    }
    store_result(i, fe_to_u256(fe_sub2(a[i], b[i], a[n - 1u - i])));
}
