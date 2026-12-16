// Experimental B=64 kernel. A step is a slot, not a consecutive scalar.
// R = 127G, Q = jG, 43 <= j <= 63. At offsets +/-(j-21*i) we use
// P +/- phi^i(Q), where phi(x,y) = (beta*x,y). The three output powers
// still apply to the whole result. See Search::secret_key.
// Random benchmark centres must avoid +/-R and +/-phi^i(Q), as in the
// standard affine kernel there is no fallback if a denominator vanishes.
const HALF: u32 = BATCH - 1u;
const KEYS: u32 = 2u * BATCH - 1u;
// Steps of the backward pass for one group of Q (see search).
const GROUP_STEPS: u32 = 13u;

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
        // The field operations are inlined at every call site, so the rest of the round goes
        // through one fe_mul_wide and one fe_sqr: each step picks their operands. Steps of a
        // group, from the last group down to group 0:
        //   0: r = inv * prod[q] (= 1/(Y^2-Z^2)), 1: inv *= Y^2-Z^2,
        //   2: t_plus = r (Y-Z), 3: t_minus = r (Y+Z),
        //   4 + 3i: H_i, 5 + 3i: slope t_plus H_i, 6 + 3i: slope t_minus H_i (i = 0, 1, 2).
        // Then step 13 checks the centre, 14 takes the slope to R and 15 moves p on to P + R.
        let group_steps = groups * GROUP_STEPS;
        var r: Fe;
        var t_plus: Fe;
        var t_minus: Fe;
        var h: Fe;
        var remaining: Fe;
        var slope: Fe;
        var next_x: Fe;
        for (var s = 0u; s < group_steps + 3u; s++) {
            let tail = s >= group_steps;
            let q = select(groups - 1u - s / GROUP_STEPS, 0u, tail);
            let k = select(s % GROUP_STEPS, s - group_steps + GROUP_STEPS, tail);
            let entry = 2u + q * 11u;
            let in_triple = k >= 4u && k < GROUP_STEPS;
            let i = (k - 4u) / 3u;
            let phase = (k - 4u) % 3u;
            let at = entry + 2u + 3u * i;
            let is_h = in_triple && phase == 0u;
            let is_slope = in_triple && phase != 0u;

            var a = inv;
            var b: Fe;
            var has_mul = true;
            if k == 0u {
                let w = prod[q];
                b = Fe(w[0].x, w[0].y, w[1].x, w[1].y, w[2].x, w[2].y, w[3].x, w[3].y, w[4].x, w[4].y);
            } else if k == 1u {
                b = fe_sub_wide(yy, orbit_get(entry + 1u));
            } else if k == 2u {
                a = r;
                b = fe_sub_wide(p.y, orbit_get(entry));
            } else if k == 3u {
                a = r;
                b = fe_add_wide(p.y, orbit_get(entry));
            } else if is_slope {
                if phase == 1u {
                    a = t_plus;
                } else {
                    a = t_minus;
                }
                b = h;
            } else if k == GROUP_STEPS + 1u {
                b = fe_sub_wide(orbit_get(1u), p.y);
            } else if k == GROUP_STEPS + 2u {
                a = slope;
                b = fe_sub_wide(p.x, next_x);
            } else {
                has_mul = false;
            }
            var m: Fe;
            if has_mul {
                m = fe_mul_wide(a, b);
            }
            if k == 0u {
                r = m;
                remaining = three_xx;
            } else if k == 1u {
                inv = m;
            } else if k == 2u {
                t_plus = m;
            } else if k == 3u {
                t_minus = m;
            } else if k == GROUP_STEPS + 2u {
                p = FePoint(next_x, fe_sub(m, p.y));
            }

            // H_i = (X+b_i/2)^2 + 3*b_i^2/4, or for 2S H_2 = 3X^2 - H_0 - H_1.
            var c = m;
            var has_sqr = is_slope || k == GROUP_STEPS + 1u;
            if is_h && !(ORBIT_TWO && i == 2u) {
                has_sqr = true;
                c = fe_sub(p.x, orbit_get(at + 1u));
            }
            var sq: Fe;
            if has_sqr {
                sq = fe_sqr(c);
            }
            if is_h {
                if ORBIT_TWO {
                    if i == 2u {
                        h = remaining;
                    } else {
                        h = fe_sub(sq, orbit_get(at + 2u));
                        remaining = fe_sub(remaining, h);
                    }
                } else {
                    h = fe_sub_wide(sq, orbit_get(at + 2u));
                }
            }

            var x = p.x;
            if is_slope || k == GROUP_STEPS + 1u {
                var base_x = orbit_get(0u);
                if is_slope {
                    base_x = orbit_get(at);
                }
                x = fe_sub2_raw(sq, p.x, base_x);
                if k == GROUP_STEPS + 1u || !CHECK_UNCARRIED_X {
                    x = fe_spread2(x);
                }
                if k == GROUP_STEPS + 1u {
                    slope = m;
                    next_x = x;
                }
            }
            if is_slope || k == GROUP_STEPS {
                var step = centre;
                if is_slope {
                    let dist = 43u + q - 21u * i;
                    step = select(centre + dist, centre - dist, phase == 2u);
                }
                check(x, lane, step);
                flush_checks(local_index, k == GROUP_STEPS);
            }
        }
    }
    if has_lane {
        points[lane] = canonical_point(p);
    }
}
