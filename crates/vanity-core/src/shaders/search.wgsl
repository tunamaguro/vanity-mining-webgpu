// The key search kernel. Needs u256.wgsl, field.wgsl, point.wgsl and the matcher that
// matcher.rs generates for the patterns in front of it, and a line `const BATCH: u32 = ...;`
// (search.rs puts all of that together).
//
// Keys are walked in lanes. The CPU picks a random base key k, and thread i owns the lane
//
//     k + i * 2^64,  k + i * 2^64 + 1,  k + i * 2^64 + 2,  ...
//
// points[i] is the public key lane i looks at next. The CPU fills it once with
// (k + i * 2^64) * G; after that it only lives here.
//
// A lane moves on in rounds of BATCH keys. With P the lane's point at the start of a round,
// the round checks P, P + G, ..., P + (BATCH - 1) G and moves on to P + BATCH G. Each of those
// is P + j G with j G read from `table`, so they are all independent additions to P, and an
// affine addition P + Q needs 1 / (Q.x - P.x). Instead of one inversion per key, the round
// inverts all BATCH denominators at once with Montgomery's trick:
//
//     prod[j] = d[0] * d[1] * ... * d[j]        (BATCH - 1 multiplications)
//     inv = 1 / prod[BATCH - 1]                 (one inversion)
//     going down from j = BATCH - 1:
//         1 / d[j] = inv * prod[j - 1]
//         inv = inv * d[j]                      (now 1 / prod[j - 1])
//
// so a key costs about 3 multiplications for the inversion instead of a whole fe_inv.
// This needs P != ±j G for j = 1..BATCH, that is, a lane's key is never within BATCH of 0
// (mod n). For a random base that never happens in practice; if it did, d[j] would be 0, the
// whole round would come out wrong, and the CPU would reject anything it reported.
//
// A key that matches only leaves a note in `hits` saying where it was (lane, key offset in
// this dispatch, group): the CPU rebuilds the secret key from that and checks the match again
// before trusting it.
//
// Check it with `cargo test --test search`.

struct Params {
    // How many rounds of BATCH keys each lane moves on by in this dispatch.
    rounds: u32,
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
// Binding 2 is the checksum table, declared by the matcher if the patterns need it.
@group(0) @binding(3) var<storage, read_write> hits: Hits;
// table[j] = (j + 1) G for j = 0..BATCH.
@group(0) @binding(4) var<storage, read> table: array<Point>;

fn check(x: U256, lane: u32, step: u32) {
    let group = matching_group(x);
    if group != NO_MATCH {
        // Other threads may be recording hits at the same moment. atomicAdd returns the
        // count from before this thread's increment, so every hit gets its own slot.
        let slot = atomicAdd(&hits.count, 1u);
        if slot < arrayLength(&hits.items) {
            hits.items[slot] = Hit(lane, step, group);
        }
    }
}

// One thread per lane. The dispatch is rounded up to whole workgroups of 64, so there can be
// more threads than lanes.
@compute @workgroup_size(64)
fn search(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    // Before any thread leaves: it waits for the whole workgroup.
    load_checksum_table(local_index);
    let lane = id.x;
    if lane >= arrayLength(&points) {
        return;
    }

    var p = points[lane];
    var prod: array<U256, BATCH>;
    for (var round = 0u; round < params.rounds; round++) {
        let first = round * BATCH;

        // prod[j] = d[0] * ... * d[j], with d[j] = table[j].x - p.x.
        var acc = fe_sub(table[0].x, p.x);
        prod[0] = acc;
        for (var j = 1u; j < BATCH; j++) {
            acc = fe_mul(acc, fe_sub(table[j].x, p.x));
            prod[j] = acc;
        }
        var inv = fe_inv(acc);

        check(p.x, lane, first);

        // j = BATCH - 1 first: P + BATCH G is the next round's point, so it needs y as well.
        var next: Point;
        {
            let j = BATCH - 1u;
            var inv_j = inv;
            if j > 0u {
                inv_j = fe_mul(inv, prod[j - 1u]);
                inv = fe_mul(inv, fe_sub(table[j].x, p.x));
            }
            let lambda = fe_mul(fe_sub(table[j].y, p.y), inv_j);
            let x = fe_sub(fe_sub(fe_sqr(lambda), p.x), table[j].x);
            let y = fe_sub(fe_mul(lambda, fe_sub(p.x, x)), p.y);
            next = Point(x, y);
        }
        // Then P + j G for j = BATCH - 1 down to 1: only x is needed to check them.
        for (var j = BATCH - 1u; j >= 1u; j--) {
            let i = j - 1u;
            var inv_i = inv;
            if i > 0u {
                inv_i = fe_mul(inv, prod[i - 1u]);
                inv = fe_mul(inv, fe_sub(table[i].x, p.x));
            }
            let lambda = fe_mul(fe_sub(table[i].y, p.y), inv_i);
            let x = fe_sub(fe_sub(fe_sqr(lambda), p.x), table[i].x);
            check(x, lane, first + j);
        }
        p = next;
    }
    points[lane] = p;
}
