// Experimental B=64 kernel. A step is a slot, not a consecutive scalar.
// R = 127G, Q = jG, 43 <= j <= 63. At offsets +/-(j-21*i) we use
// P +/- phi^i(Q), where phi(x,y) = (beta*x,y). The three output powers
// still apply to the whole result. See Search::secret_key.
// Random benchmark centres must avoid +/-R and +/-phi^i(Q), as in the
// standard affine kernel there is no fallback if a denominator vanishes.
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
// Each Fe is padded to a multiple of 16 bytes. R.x, R.y, then 21 records
// containing Z, Z^2, and three triples (b_i, -b_i/2, -3*b_i^2/4).
@group(0) @binding(4) var<uniform> tab_orbit: array<array<vec4<u32>, 3>, 233>;

fn orbit_get(index: u32) -> Fe {
    let a = tab_orbit[index][0];
    let b = tab_orbit[index][1];
    let c = tab_orbit[index][2];
    return Fe(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y);
}

fn select_fe(a: Fe, b: Fe, take_b: bool) -> Fe {
    return Fe(select(a[0], b[0], take_b), select(a[1], b[1], take_b), select(a[2], b[2], take_b),
        select(a[3], b[3], take_b), select(a[4], b[4], take_b), select(a[5], b[5], take_b),
        select(a[6], b[6], take_b), select(a[7], b[7], take_b), select(a[8], b[8], take_b),
        select(a[9], b[9], take_b));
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
    var prod: array<array<vec2<u32>, 5>, 21>;
    let groups = (params.batch - 1u) / 3u;
    for (var round = 0u; round < params.rounds; round++) {
        let centre = round * KEYS + HALF;
        let yy = fe_sqr(p.y);
        var acc = fe_sub(orbit_get(0u), p.x);
        for (var q = 0u; q < groups; q++) {
            // Save the prefix BEFORE the current denominator.
            prod[q][0] = vec2(acc[0], acc[1]);
            prod[q][1] = vec2(acc[2], acc[3]);
            prod[q][2] = vec2(acc[4], acc[5]);
            prod[q][3] = vec2(acc[6], acc[7]);
            prod[q][4] = vec2(acc[8], acc[9]);
            acc = fe_mul_wide(acc, fe_sub_wide(yy, orbit_get(3u + 11u * q)));
        }
        var inv = fe_inv(acc);
        var three_xx: Fe;
        if ORBIT_TWO {
            let xx = fe_sqr(p.x);
            let minus_xx = fe_sub(Fe(), xx);
            three_xx = fe_sub(fe_sub(xx, minus_xx), minus_xx);
        }
        // SPLIT_INV: unroll the inverse into prod first (prod[q] = 1/(Y^2-Z_q^2)), so the
        // point loop below only reads it.
        if SPLIT_INV {
            for (var q = groups; q > 0u; q--) {
                let w = prod[q - 1u];
                let r = fe_mul(inv, Fe(w[0].x, w[0].y, w[1].x, w[1].y, w[2].x, w[2].y,
                    w[3].x, w[3].y, w[4].x, w[4].y));
                inv = fe_mul_wide(inv, fe_sub_wide(yy, orbit_get(2u + (q - 1u) * 11u + 1u)));
                prod[q - 1u][0] = vec2(r[0], r[1]);
                prod[q - 1u][1] = vec2(r[2], r[3]);
                prod[q - 1u][2] = vec2(r[4], r[5]);
                prod[q - 1u][3] = vec2(r[6], r[7]);
                prod[q - 1u][4] = vec2(r[8], r[9]);
            }
        }
        // The last iteration handles the centre, then advances to P + R.
        // Experiment flags (set by search.rs from VANITY_ORBIT_VARIANT, benchmark only):
        // SHARE_T: t_plus and t_minus from one fe_mul_wide in a loop.
        // SHARE_SQR: the H_i square and the slope squares share one fe_sqr (pass 0 makes H_i).
        // SHARE_SLOPE: the next-centre slope shares the fe_mul_wide of the other slopes.
        // SELECT_FE: pick t_plus / t_minus with select_fe instead of an if.
        // SPLIT_INV: see above. LATE_B: load b at its use.
        // The trip counts come from params so that compilers keep the loops.
        let two = params.batch >> 5u;
        let three = params.batch / 21u;
        for (var j = groups + 1u; j > 0u; j--) {
            let next_centre = j == 1u;
            let q = max(j, 2u) - 2u;
            let entry = 2u + q * 11u;
            var t_plus: Fe;
            var t_minus: Fe;
            if !next_centre {
                let w = prod[q];
                var r = Fe(w[0].x, w[0].y, w[1].x, w[1].y, w[2].x, w[2].y,
                    w[3].x, w[3].y, w[4].x, w[4].y);
                if !SPLIT_INV && !MERGE_HEAD {
                    r = fe_mul(inv, r);
                    inv = fe_mul_wide(inv, fe_sub_wide(yy, orbit_get(entry + 1u)));
                }
                let z = orbit_get(entry);
                // r = 1/(Y^2-Z^2), so t_plus = 1/(Y+Z), t_minus = 1/(Y-Z).
                if MERGE_HEAD && !SPLIT_INV {
                    // MERGE_HEAD: r = inv*prod[q], inv *= Y^2-Z^2, t_plus = r*(Y-Z) and
                    // t_minus = r*(Y+Z) share one fe_mul_wide (prod[q] is a reduced Fe, which
                    // the wide operand accepts). With SPLIT_INV, prod[q] is already r.
                    let four = params.batch >> 4u;
                    for (var s = 0u; s < four; s++) {
                        var a = r;
                        var m: Fe;
                        if s == 0u {
                            a = inv;
                            m = r;
                        } else if s == 1u {
                            a = inv;
                            m = fe_sub_wide(yy, orbit_get(entry + 1u));
                        } else if s == 2u {
                            m = fe_sub_wide(p.y, z);
                        } else {
                            m = fe_add_wide(p.y, z);
                        }
                        let t = fe_mul_wide(a, m);
                        if s == 0u {
                            r = t;
                        } else if s == 1u {
                            inv = t;
                        } else if s == 2u {
                            t_plus = t;
                        } else {
                            t_minus = t;
                        }
                    }
                } else if SHARE_T {
                    for (var s = 0u; s < two; s++) {
                        var d: Fe;
                        if s == 0u {
                            d = fe_sub_wide(p.y, z);
                        } else {
                            d = fe_add_wide(p.y, z);
                        }
                        let t = fe_mul_wide(r, d);
                        if s == 0u {
                            t_plus = t;
                        } else {
                            t_minus = t;
                        }
                    }
                } else {
                    t_plus = fe_mul_wide(r, fe_sub_wide(p.y, z));
                    t_minus = fe_mul_wide(r, fe_add_wide(p.y, z));
                }
            }
            var remaining = three_xx;
            let count_i = select(3u, 1u, next_centre);
            for (var i = 0u; i < count_i; i++) {
                let at = entry + 2u + 3u * i;
                var b: Fe;
                var h: Fe;
                if next_centre {
                    if !LATE_B {
                        b = orbit_get(0u);
                    }
                } else {
                    if !LATE_B {
                        b = orbit_get(at);
                    }
                    if ORBIT_TWO && i == 2u {
                        h = remaining;
                    } else if !SHARE_SQR {
                        // H_i = (X+b_i/2)^2 + 3*b_i^2/4.
                        let sq = fe_sqr(fe_sub(p.x, orbit_get(at + 1u)));
                        let correction = orbit_get(at + 2u);
                        if ORBIT_TWO {
                            h = fe_sub(sq, correction);
                            remaining = fe_sub(remaining, h);
                        } else {
                            h = fe_sub_wide(sq, correction);
                        }
                    }
                }
                // Pass 0 makes H_i (SHARE_SQR) or, for the next centre, checks the centre;
                // passes 1 and 2 are the signs.
                // MERGE_PY: pass 3 of the next centre makes its y with the shared fe_mul_wide.
                var carry_slope: Fe;
                var carry_x: Fe;
                let passes = three + select(0u, 1u, MERGE_PY && next_centre);
                for (var k = 0u; k < passes; k++) {
                    if next_centre && k == 1u {
                        continue;
                    }
                    var x = p.x;
                    var step = centre;
                    if !(next_centre && k == 0u) {
                        if k == 0u && (!SHARE_SQR || (ORBIT_TWO && i == 2u)) {
                            continue;
                        }
                        var sq_in: Fe;
                        var slope: Fe;
                        if k == 0u {
                            // H_i = (X+b_i/2)^2 + 3*b_i^2/4.
                            sq_in = fe_sub(p.x, orbit_get(at + 1u));
                        } else {
                            if next_centre && !SHARE_SLOPE {
                                slope = fe_mul_wide(inv, fe_sub_wide(orbit_get(1u), p.y));
                            } else {
                                var a = inv;
                                var m: Fe;
                                if next_centre {
                                    if MERGE_PY && k == 3u {
                                        a = carry_slope;
                                        m = fe_sub_wide(p.x, carry_x);
                                    } else {
                                        m = fe_sub_wide(orbit_get(1u), p.y);
                                    }
                                } else {
                                    if SELECT_FE {
                                        a = select_fe(t_plus, t_minus, k == 2u);
                                    } else if k == 2u {
                                        a = t_minus;
                                    } else {
                                        a = t_plus;
                                    }
                                    m = h;
                                }
                                slope = fe_mul_wide(a, m);
                                if MERGE_PY && k == 3u {
                                    p = FePoint(carry_x, fe_sub(slope, p.y));
                                    continue;
                                }
                            }
                            sq_in = slope;
                        }
                        let sq = fe_sqr(sq_in);
                        if k == 0u {
                            let correction = orbit_get(at + 2u);
                            if ORBIT_TWO {
                                h = fe_sub(sq, correction);
                                remaining = fe_sub(remaining, h);
                            } else {
                                h = fe_sub_wide(sq, correction);
                            }
                            continue;
                        }
                        if LATE_B {
                            // LATE_B: load b where it is used instead of keeping it across the passes.
                            b = orbit_get(select(at, 0u, next_centre));
                        }
                        x = fe_sub2_raw(sq, p.x, b);
                        if next_centre || !CHECK_UNCARRIED_X {
                            x = fe_spread2(x);
                        }
                        if next_centre {
                            if MERGE_PY {
                                carry_slope = slope;
                                carry_x = x;
                                continue;
                            }
                            p = FePoint(x, fe_sub(fe_mul_wide(slope, fe_sub_wide(p.x, x)), p.y));
                            continue;
                        }
                        let dist = 43u + q - 21u * i;
                        step = select(centre + dist, centre - dist, k == 2u);
                    }
                    check(x, lane, step);
                    flush_checks(local_index, next_centre);
                }
            }
        }
    }
    if has_lane {
        points[lane] = canonical_point(p);
    }
}
