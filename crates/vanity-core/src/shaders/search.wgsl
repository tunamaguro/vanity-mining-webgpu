// The key search kernel. Needs u256.wgsl, field.wgsl and point.wgsl in front of it.
//
// Keys are walked in lanes. The CPU picks a random base key k, and thread i owns the lane
//
//     k + i * 2^64,  k + i * 2^64 + 1,  k + i * 2^64 + 2,  ...
//
// One key further along a lane is one G further along its public keys, so stepping to the
// next key is a single point_add(p, G) instead of a whole k * G.
//
// points[i] is the public key lane i looks at next. The CPU fills it once with
// (k + i * 2^64) * G; after that it only lives here, and every dispatch moves each lane on by
// params.steps keys. Checking the keys against the patterns comes in the next step.
//
// Check it with `cat u256.wgsl field.wgsl point.wgsl search.wgsl | naga --stdin-file-path
// search.wgsl` (in src/shaders), and the behaviour with `cargo test --test search`.

struct Params {
    // How many keys each lane moves on by in this dispatch.
    steps: u32,
}

@group(0) @binding(0) var<storage, read_write> points: array<Point>;
@group(0) @binding(1) var<uniform> params: Params;

// One thread per lane. The dispatch is rounded up to whole workgroups of 64, so there can be
// more threads than lanes.
@compute @workgroup_size(64)
fn search(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&points) {
        return;
    }

    var p = points[id.x];
    for (var i = 0u; i < params.steps; i++) {
        p = point_add(p, G);
    }
    points[id.x] = p;
}
