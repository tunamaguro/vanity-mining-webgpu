// Test kernels for the Fe functions of shaders/field_limbs.wgsl and field_mul.wgsl (or
// field_mul_int64.wgsl) on loose limbs (appended after u256.wgsl and field.wgsl). Case i reads
// a[i] (and b[i]) as limbs and writes the canonical result, 8 words, to out[i * 8 ..].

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

// out[i * 8] and out[i * 8 + 1] are fe_beta_top_words, out[i * 8 + 2] and out[i * 8 + 3]
// fe_beta_top_words_fine (the rest is 0).
@compute @workgroup_size(64)
fn test_beta_top_words(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    let tops = fe_beta_top_words(a[i]);
    let fine = fe_beta_top_words_fine(a[i]);
    store_result(i, U256(tops.x, tops.y, fine.x, fine.y, 0u, 0u, 0u, 0u));
}

// out[i * 8..] is fe_suffix_fracs_6 (3 words), fe_suffix_fracs_11 (3) and the first 2 of
// fe_suffix_fracs_16 (its last is worked out like that of the others).
@compute @workgroup_size(64)
fn test_suffix_fracs(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    let f6 = fe_suffix_fracs_6(a[i]);
    let f11 = fe_suffix_fracs_11(a[i]);
    let f16 = fe_suffix_fracs_16(a[i]);
    store_result(i, U256(f6.x, f6.y, f6.z, f11.x, f11.y, f11.z, f16.x, f16.y));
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

@compute @workgroup_size(64)
fn test_beta_to_u256(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&a) {
        return;
    }
    store_result(i, fe_beta_to_u256(a[i]));
}
