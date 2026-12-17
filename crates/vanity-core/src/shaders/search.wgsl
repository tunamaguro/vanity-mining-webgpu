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
// `lane`, and the first pattern group it satisfies. With group NO_MATCH, a candidate that the
// CPU matches, and power a set of bits, one for each power of LAMBDA that may match (see
// check_candidates.wgsl).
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

// Whether this thread has a lane of its own (see search). If not, check must not report.
var<private> has_lane: bool;

@group(0) @binding(0) var<storage, read_write> points: array<Point>;
@group(0) @binding(1) var<uniform> params: Params;
// Binding 2 is the checksum table, declared by the matcher if the patterns need it.
@group(0) @binding(3) var<storage, read_write> hits: Hits;
// table[0] = KEYS G, and table[j] = j G for j = 1..HALF, in Fe limbs. Every thread of a
// workgroup reads the same entry at the same time, which is what uniform buffers are made for.
// Their arrays need elements aligned to 16 bytes, so each FePoint is 5 vec4 here (the same
// bytes as an FePoint). 64 KiB is the most every device can bind as one, which is why
// search.rs keeps the batch at 512 or below.
@group(0) @binding(4) var<uniform> table: array<array<vec4<u32>, 5>, BATCH>;

fn table_x(j: u32) -> Fe {
    let a = table[j][0];
    let b = table[j][1];
    let c = table[j][2];
    return Fe(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y);
}

fn table_point(j: u32) -> FePoint {
    let c = table[j][2];
    let d = table[j][3];
    let e = table[j][4];
    return FePoint(table_x(j), Fe(c.z, c.w, d.x, d.y, d.z, d.w, e.x, e.y, e.z, e.w));
}

fn record_hit(lane: u32, step: u32, power: u32, group: u32) {
    let slot = atomicAdd(&hits.count, 1u);
    if slot < arrayLength(&hits.items) {
        hits.items[slot] = Hit(lane, step, power, group);
    }
}

// `fn check(x: Fe, lane: u32, step: u32)`, which looks at the keys at x, BETA * x and
// BETA^2 * x, and `fn flush_checks(local_index: u32, now: bool)`, which may finish checks
// that `check` left for later (only check_queued.wgsl does), come from check.wgsl,
// check_queued.wgsl or check_candidates.wgsl (search.rs picks one).

// t if c, else f, word by word.
fn fe_select(f: Fe, t: Fe, c: bool) -> Fe {
    return Fe(select(f[0], t[0], c), select(f[1], t[1], c), select(f[2], t[2], c),
        select(f[3], t[3], c), select(f[4], t[4], c), select(f[5], t[5], c),
        select(f[6], t[6], c), select(f[7], t[7], c), select(f[8], t[8], c),
        select(f[9], t[9], c));
}

// One thread per lane. The dispatch is rounded up to whole workgroups of 64, so there can be
// more threads than lanes.
@compute @workgroup_size(64)
fn search(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    load_checksum_table(local_index);
    // Threads past the last lane leave, except with check_queued.wgsl, which needs every
    // thread of the workgroup at its barriers: there they run along on the last lane, but
    // write nothing and report nothing.
    let lanes = arrayLength(&points);
    has_lane = id.x < lanes;
    if leaves_early(has_lane) {
        return;
    }
    let lane = min(id.x, lanes - 1u);

    var p = fe_point(points[lane]);
    // prod[j], the 10 words of its Fe as 5 vec2. How this array is laid out matters to the
    // compilers. As one array of Fe, the UHD 770 under Vulkan ran 3% slower (and once got
    // slower with every increase of BATCH). As three arrays of vec4, vec4 and vec2, which DXC
    // splits into ten arrays of single words, the RTX 4080 under DX12 ran 7% (prefixes) to
    // 15% (suffixes) slower than this.
    var prod: array<array<vec2<u32>, 5>, BATCH>;
    for (var round = 0u; round < params.rounds; round++) {
        let centre = round * KEYS + HALF;

        // prod[j] = d[0] * ... * d[j], with d[j] = table_x(j) - p.x.
        var acc = fe_sub(table_x(0u), p.x);
        prod[0][0] = vec2(acc[0], acc[1]);
        prod[0][1] = vec2(acc[2], acc[3]);
        prod[0][2] = vec2(acc[4], acc[5]);
        prod[0][3] = vec2(acc[6], acc[7]);
        prod[0][4] = vec2(acc[8], acc[9]);
        let batch = params.batch;
        for (var j = 1u; j < batch; j++) {
            acc = fe_mul_wide(acc, fe_sub_wide(table_x(j), p.x));
            prod[j][0] = vec2(acc[0], acc[1]);
            prod[j][1] = vec2(acc[2], acc[3]);
            prod[j][2] = vec2(acc[4], acc[5]);
            prod[j][3] = vec2(acc[6], acc[7]);
            prod[j][4] = vec2(acc[8], acc[9]);
        }
        // p.y stays where it is through fe_inv. (Keeping it in this lane's slot of points
        // meanwhile only helped the RTX 4080 at a batch of 32; at 64 it made no difference there,
        // and the UHD 770 spent 12 to 16% of its memory accesses on it.)
        var inv = fe_inv(acc);

        for (var j = batch; j > 0u; j--) {
            let k = j - 1u;
            let q = table_point(k);
            // Every multiplication of this body at one call of fe_mul_wide, in four passes (part):
            // inv * prod[k - 1] (1 / d[k]), inv * d[k] (the next inv), then one pass for each
            // of C + kG and C - kG with its slope. Every call is a copy of the multiplication,
            // and this body is what runs for every key. table[0] = KEYS G comes last, with no
            // multiplications for inv: its first slope pass checks the centre C itself, and the
            // second moves p on to the next centre. Nothing of the round is needed after that,
            // so p can change in place.
            let is_next = k == 0u;
            var prev = inv;
            if !is_next {
                let w = prod[k - 1u];
                prev = Fe(w[0].x, w[0].y, w[1].x, w[1].y, w[2].x, w[2].y, w[3].x, w[3].y,
                    w[4].x, w[4].y);
            }
            let d = fe_sub_wide(table_x(k), p.x);
            var inv_k = inv;
            // (From a value the compiler cannot know, so that it keeps the loop.)
            let first = select(0u, 2u, is_next) + min(batch, 1u) - 1u;
            for (var part = first; part < 4u; part++) {
                let sign = part - 2u;
                let minus = sign == 1u && !is_next;
                // The operands picked word by word (selects rather than branches: copies of
                // whole Fe between branches cost moves where the multiplications run too).
                let dy = fe_select(fe_sub_wide(q.y, p.y), fe_add_wide(q.y, p.y), minus);
                let a = fe_select(inv_k, inv, part < 2u);
                let b = fe_select(fe_select(dy, d, part == 1u), prev, part == 0u);
                var x = p.x;
                var step = centre;
                if !(is_next && sign == 0u) {
                    // For C - q the slope is negated, which squares to the same.
                    let r = fe_mul_wide(a, b);
                    inv_k = fe_select(inv_k, r, part == 0u);
                    inv = fe_select(inv, r, part == 1u);
                    if part < 2u {
                        continue;
                    }
                    let lambda = r;
                    // The top word and low bit estimates accept the wider limbs of this difference.
                    // The next centre and the full GPU checks need the usual bounds.
                    x = fe_sub2_raw(fe_sqr(lambda), p.x, q.x);
                    if is_next || !CHECK_UNCARRIED_X {
                        x = fe_spread2(x);
                    }
                    if is_next {
                        p = FePoint(x, fe_sub(fe_mul_wide(lambda, fe_sub_wide(p.x, x)), p.y));
                        continue;
                    }
                    step = select(centre + k, centre - k, minus);
                }
                check(x, lane, step);
                // From uniform control flow, after every check, and with now at the last one of
                // the round.
                flush_checks(local_index, is_next);
            }
        }
    }
    if has_lane {
        points[lane] = canonical_point(p);
    }
}
