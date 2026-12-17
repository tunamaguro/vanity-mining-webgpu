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
@group(0) @binding(4) var<uniform> table: array<array<vec4<u32>, 5>, TABLE_ENTRIES>;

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

// One thread per lane. The dispatch is rounded up to whole workgroups of 64, so there can be
// more threads than lanes.
