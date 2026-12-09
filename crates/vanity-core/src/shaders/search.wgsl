// The key search kernel. Needs u256.wgsl, field.wgsl, point.wgsl, npub.wgsl and pattern.wgsl
// in front of it.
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
// params.steps keys, checking each key's npub against the patterns on the way. A key that
// matches only leaves a note in `hits` saying where it was (lane, step, group): the CPU can
// rebuild the secret key from that, and checks the match again before trusting it.
//
// Check it with `cat u256.wgsl field.wgsl point.wgsl npub.wgsl pattern.wgsl search.wgsl |
// naga --stdin-file-path search.wgsl` (in src/shaders), and the behaviour with
// `cargo test --test search`.

struct Params {
    // How many keys each lane moves on by in this dispatch.
    steps: u32,
}

// A key that matched: lane `lane`, `step` keys into this dispatch, and the first pattern
// group it satisfies.
struct Hit {
    lane: u32,
    step: u32,
    group: u32,
}

struct Hits {
    // How many keys matched in this dispatch; the CPU sets it to 0 before each one. It can end
    // up larger than `items`, in which case the hits that did not fit are lost.
    count: atomic<u32>,
    items: array<Hit>,
}

@group(0) @binding(0) var<storage, read_write> points: array<Point>;
@group(0) @binding(1) var<uniform> params: Params;
// Binding 2 is `conditions`, declared in pattern.wgsl.
@group(0) @binding(3) var<storage, read_write> hits: Hits;

// One thread per lane. The dispatch is rounded up to whole workgroups of 64, so there can be
// more threads than lanes.
@compute @workgroup_size(64)
fn search(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&points) {
        return;
    }

    var p = points[id.x];
    for (var i = 0u; i < params.steps; i++) {
        let group = matching_group(npub_chars(p.x));
        if group != NO_MATCH {
            // Other threads may be recording hits at the same moment. atomicAdd returns the
            // count from before this thread's increment, so every hit gets its own slot.
            let slot = atomicAdd(&hits.count, 1u);
            if slot < arrayLength(&hits.items) {
                hits.items[slot] = Hit(id.x, i, group);
            }
        }
        p = point_add(p, G);
    }
    points[id.x] = p;
}
