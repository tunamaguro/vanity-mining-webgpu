// Test kernels for shaders/point.wgsl (appended after u256.wgsl, field.wgsl and point.wgsl).
// Case i writes one point, x then y (16 words), to out[i * 16 ..].

@group(0) @binding(0) var<storage, read> ps: array<Point>;
@group(0) @binding(1) var<storage, read> qs: array<Point>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn test_generator(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x == 0u {
        store_point(0u, G);
    }
}

@compute @workgroup_size(64)
fn test_point_add(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&ps) {
        return;
    }
    store_point(i, canonical_point(point_add(fe_point(ps[i]), fe_point(qs[i]))));
}

@compute @workgroup_size(64)
fn test_point_double(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&ps) {
        return;
    }
    store_point(i, canonical_point(point_double(fe_point(ps[i]))));
}

fn store_point(i: u32, point: Point) {
    for (var j = 0u; j < 8u; j++) {
        out[i * 16u + j] = point.x[j];
        out[i * 16u + 8u + j] = point.y[j];
    }
}
