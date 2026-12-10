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
// All of this is on the loose Fe limbs of field_limbs.wgsl. Only the x that are matched against
// the patterns, and the point stored at the end, become canonical U256 values. A sum or
// difference that only goes into a multiplication is left uncarried (fe_add_wide,
// fe_sub_wide), and fe_mul_wide takes it as is.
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
// this dispatch, power of LAMBDA, group): the CPU rebuilds the secret key from that and checks the match again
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
// table[0] = KEYS G, and table[j] = j G for j = 1..HALF, in Fe limbs.
@group(0) @binding(4) var<storage, read> table: array<FePoint>;

// Checks the keys at x, BETA * x and BETA^2 * x = -x - BETA * x.
fn check(x: Fe, lane: u32, step: u32) {
    // Making an x canonical takes a full carry, and most keys are ruled out from the top words
    // before that. fe_beta_top_words gives a range for those of BETA * x and BETA^2 * x without
    // the multiplication (20 multiply-adds instead of 300), so the other two x are only worked
    // out when a top word may match. (`|` does not short-circuit, so this is straight-line code.)
    let tops = fe_beta_top_words(x);
    let may = may_match(fe_top_word(x), 1u) | may_match(tops.x, BETA_TOP_WIDTHS.x)
        | may_match(tops.y, BETA_TOP_WIDTHS.y);
    if !may {
        return;
    }
    let x1 = fe_mul(x, fe_from_u256(BETA));
    // x and BETA * x are made canonical, and BETA^2 * x = -x - BETA * x is worked out from
    // those. (Written as a loop over the three, with fe_to_u256 only once, the kernel ran 10%
    // slower on both GPUs, also for a prefix, which almost never gets here.)
    let u0 = fe_to_u256(x);
    let u1 = fe_to_u256(x1);
    let u2 = u256_neg_sum(u0, u1);
    for (var power = 0u; power < 3u; power++) {
        var u = u0;
        if power == 1u {
            u = u1;
        } else if power == 2u {
            u = u2;
        }
        let group = matching_group(u);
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
    var p = fe_point(points[lane]);
    // prod[j], the 10 words of its Fe split over three arrays (words 0-3, 4-7 and 8-9). As
    // one array of Fe, the UHD 770 got slower with every increase of BATCH (70 Mkeys/s at 32,
    // 55 at 128); split like this, it runs at 94 and 85. Arrays whose elements are vectors
    // seem to be what its compiler handles best.
    var prod_a: array<vec4<u32>, BATCH>;
    var prod_b: array<vec4<u32>, BATCH>;
    var prod_c: array<vec2<u32>, BATCH>;
    for (var round = 0u; round < params.rounds; round++) {
        let centre = round * KEYS + HALF;

        // prod[j] = d[0] * ... * d[j], with d[j] = table[j].x - p.x.
        var acc = fe_sub(table[0].x, p.x);
        prod_a[0] = vec4(acc[0], acc[1], acc[2], acc[3]);
        prod_b[0] = vec4(acc[4], acc[5], acc[6], acc[7]);
        prod_c[0] = vec2(acc[8], acc[9]);
        let batch = params.batch;
        for (var j = 1u; j < batch; j++) {
            acc = fe_mul_wide(acc, fe_sub_wide(table[j].x, p.x));
            prod_a[j] = vec4(acc[0], acc[1], acc[2], acc[3]);
            prod_b[j] = vec4(acc[4], acc[5], acc[6], acc[7]);
            prod_c[j] = vec2(acc[8], acc[9]);
        }
        // fe_inv keeps many values live, and p.y is not needed again until after it: it waits
        // in this lane's slot of points (written again at the end of the dispatch), word by
        // word so that only its 10 words are stored and loaded.
        let y = p.y;
        points[lane].x = U256(y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
        points[lane].y[0] = y[8];
        points[lane].y[1] = y[9];
        var inv = fe_inv(acc);
        let back = points[lane].x;
        p.y = Fe(back[0], back[1], back[2], back[3], back[4], back[5], back[6], back[7],
            points[lane].y[0], points[lane].y[1]);

        for (var j = batch; j > 0u; j--) {
            let k = j - 1u;
            var inv_k = inv;
            if k > 0u {
                let a = prod_a[k - 1u];
                let b = prod_b[k - 1u];
                let c = prod_c[k - 1u];
                inv_k = fe_mul(inv, Fe(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y));
                inv = fe_mul_wide(inv, fe_sub_wide(table[k].x, p.x));
            }
            let q = table[k];
            // Two passes for every table entry, with one check between them (the shader stays
            // small that way). For table[k] = kG they check C + kG, then C - kG, whose slope
            // uses -q.y. table[0] = KEYS G comes last: the first pass checks the centre C
            // itself, and the second moves p on to the next centre. Nothing of the round is
            // needed after that, so p can change in place.
            let is_next = k == 0u;
            for (var sign = 0u; sign < 2u; sign++) {
                let minus = sign == 1u && !is_next;
                var x = p.x;
                var step = centre;
                if !(is_next && sign == 0u) {
                    var dy: Fe;
                    if minus {
                        dy = fe_add_wide(q.y, p.y);
                    } else {
                        dy = fe_sub_wide(q.y, p.y);
                    }
                    // For C - q this is minus the slope, which squares to the same.
                    let lambda = fe_mul_wide(inv_k, dy);
                    x = fe_sub2(fe_sqr(lambda), p.x, q.x);
                    if is_next {
                        p = FePoint(x, fe_sub(fe_mul_wide(lambda, fe_sub_wide(p.x, x)), p.y));
                        continue;
                    }
                    step = select(centre + k, centre - k, minus);
                }
                check(x, lane, step);
            }
        }
    }
    points[lane] = canonical_point(p);
}
