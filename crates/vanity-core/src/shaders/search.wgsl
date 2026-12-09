// The key search kernel. Needs u256.wgsl, field.wgsl, point.wgsl and the matcher that
// matcher.rs generates for the patterns in front of it, and a line `const BATCH: u32 = ...;`
// (search.rs puts all of that together).
//
// Keys are walked in lanes. The CPU picks a random base key k, and thread i owns the lane
//
//     k + i * 2^64,  k + i * 2^64 + 1,  k + i * 2^64 + 2,  ...
//
// A lane moves on in rounds of KEYS = 2 * BATCH - 1 keys. A round looks at the keys
// c - HALF, ..., c + HALF around a centre c (HALF = BATCH - 1), and points[i] holds the public
// key C = c G of lane i's next centre. The CPU fills it once; after that it only lives here.
//
// Every key of a round is an addition to C: C ± j G for j = 1..HALF with j G read from `table`,
// and the next centre C + KEYS G. An affine addition C + Q needs 1 / (Q.x - C.x), and
// C + j G and C - j G need the same one, since -jG has the same x. So a round needs BATCH
// inverses, d[j] = table[j].x - C.x, and it gets all of them from one inversion with
// Montgomery's trick:
//
//     prod[j] = d[0] * d[1] * ... * d[j]        (BATCH - 1 multiplications)
//     inv = 1 / prod[BATCH - 1]                 (one inversion)
//     going down from j = BATCH - 1:
//         1 / d[j] = inv * prod[j - 1]
//         inv = inv * d[j]                      (now 1 / prod[j - 1])
//
// so two keys share about 3 multiplications for their inverse and 1/BATCH of an inversion.
// Only x is computed for the keys that are checked; y only for the next centre.
//
// Every x checked stands for three keys. secp256k1 has a cube root of 1 mod p, BETA, and one
// mod n, LAMBDA, with LAMBDA * (x, y) = (BETA * x, y). The npub only depends on x, so with the
// key K at x, the keys LAMBDA * K and LAMBDA^2 * K are at BETA * x and BETA^2 * x =
// -x - BETA * x: one more multiplication for two more keys. A hit says which power of LAMBDA
// it was, and the CPU multiplies the lane's key by it.
//
// This needs C != ±Q for every Q in the table, that is, a lane's key is never within KEYS of 0
// (mod n). For a random base that never happens in practice; if it did, some d[j] would be 0,
// the whole round would come out wrong, and the CPU would reject anything it reported.
//
// A key that matches only leaves a note in `hits` saying where it was (lane, key offset in
// this dispatch, group): the CPU rebuilds the secret key from that and checks the match again
// before trusting it.
//
// Check it with `cargo test --test search`.

const HALF: u32 = BATCH - 1u;
const KEYS: u32 = 2u * BATCH - 1u;

struct Params {
    // How many rounds of KEYS keys each lane moves on by in this dispatch.
    rounds: u32,
    // BATCH again. The loops over the batch read their trip count from here, so a compiler
    // cannot unroll them into BATCH copies of fe_mul: the code stays the same size for every
    // batch (the UHD 770 slows down when the code grows).
    batch: u32,
}

// A key that matched: LAMBDA^power times the key `step` keys into this dispatch in lane
// `lane`, and the first pattern group it satisfies.
struct Hit {
    lane: u32,
    step: u32,
    power: u32,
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
// table[j] = (j + 1) G for j < HALF, and table[HALF] = KEYS G.
@group(0) @binding(4) var<storage, read> table: array<Point>;

// Checks the keys at x, BETA * x and BETA^2 * x.
fn check(x: U256, lane: u32, step: u32) {
    let x1 = fe_mul(x, BETA);
    let x2 = fe_sub(U256(), fe_add(x, x1));
    for (var power = 0u; power < 3u; power++) {
        var xp = x;
        if power == 1u {
            xp = x1;
        } else if power == 2u {
            xp = x2;
        }
        let group = matching_group(xp);
        if group != NO_MATCH {
            // Other threads may be recording hits at the same moment. atomicAdd returns the
            // count from before this thread's increment, so every hit gets its own slot.
            let slot = atomicAdd(&hits.count, 1u);
            if slot < arrayLength(&hits.items) {
                hits.items[slot] = Hit(lane, step, power, group);
            }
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

    // The centre.
    var p = points[lane];
    var prod: array<U256, BATCH>;
    for (var round = 0u; round < params.rounds; round++) {
        let centre = round * KEYS + HALF;

        // prod[j] = d[0] * ... * d[j], with d[j] = table[j].x - p.x.
        var acc = fe_sub(table[0].x, p.x);
        prod[0] = acc;
        let batch = params.batch;
        for (var j = 1u; j < batch; j++) {
            acc = fe_mul(acc, fe_sub(table[j].x, p.x));
            prod[j] = acc;
        }
        var inv = fe_inv(acc);

        var next: Point;
        for (var j = batch; j > 0u; j--) {
            let k = j - 1u;
            var inv_k = inv;
            if k > 0u {
                inv_k = fe_mul(inv, prod[k - 1u]);
                inv = fe_mul(inv, fe_sub(table[k].x, p.x));
            }
            let q = table[k];
            // Two passes for every table entry, with one check between them (the shader stays
            // small that way). For table[j - 1] = jG they check C + jG, then C - jG, whose
            // slope uses -q.y. For table[HALF] = KEYS G, the first pass makes the next centre
            // instead, and the second checks the centre C itself.
            let is_next = k == HALF;
            for (var sign = 0u; sign < 2u; sign++) {
                let minus = sign == 1u;
                var x = p.x;
                var step = centre;
                if !(is_next && minus) {
                    var dy: U256;
                    if minus {
                        dy = fe_add(q.y, p.y);
                    } else {
                        dy = fe_sub(q.y, p.y);
                    }
                    // For C - q this is minus the slope, which squares to the same.
                    let lambda = fe_mul(dy, inv_k);
                    x = fe_sub(fe_sub(fe_sqr(lambda), p.x), q.x);
                    if is_next {
                        next = Point(x, fe_sub(fe_mul(lambda, fe_sub(p.x, x)), p.y));
                        continue;
                    }
                    step = select(centre + j, centre - j, minus);
                }
                check(x, lane, step);
            }
        }
        p = next;
    }
    points[lane] = p;
}
