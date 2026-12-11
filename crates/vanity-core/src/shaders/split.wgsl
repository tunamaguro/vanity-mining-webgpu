// EXPERIMENT: the search kernel split into two pipelines, `generate` (public keys) and
// `check_pass` (matching), to measure what such a split costs (see search.rs, `Pipeline`).
// Goes after search.wgsl and its check, with lines `const SPLIT_MODE: u32 = ...;` and
// `const SPLIT_WORDS: u32 = ...;` in front, and the generated `store_point`, `load_x`,
// `load_y` and (modes 3 and 4) `eth_check` (search.rs writes them out word by word).
//
// SPLIT_MODE 0: generate stores x of every point (10 words), check_pass matches it.
// SPLIT_MODE 1: generate also works out y of every point and stores x and y (20 words), and
//               check_pass loads both: what an address made from the whole public key
//               (Ethereum, Bitcoin) would have to move between the passes.
// SPLIT_MODE 2: no split: generate works out y like mode 1, but checks x right away, as
//               search does, and only folds y into `sink` (the cost of y alone).
// SPLIT_MODE 3: no split, Ethereum-like: generate works out y and hashes the three public keys
//               (x, y), (BETA x, y), (BETA^2 x, y) with keccak-256 right away.
// SPLIT_MODE 4: mode 3 split: generate stores x and y like mode 1, check_pass hashes them.
//
// The buffer `xs` holds, for step s of this chunk and word w, the words of all lanes side by
// side: xs[(s * SPLIT_WORDS + w) * lanes + lane], so that a warp's stores and loads are
// contiguous.

@group(0) @binding(5) var<storage, read_write> xs: array<u32>;
// The step of the chunk's first round within this dispatch.
@group(0) @binding(6) var<uniform> step_base: vec4<u32>;

// Work that is not matched (y, the hashes) is folded into this value, which is stored at the
// end, so that no compiler can drop or sink the work behind it.
var<private> sink: u32;

fn consume_y(y: Fe) {
    sink ^= y[0] ^ y[1] ^ y[2] ^ y[3] ^ y[4] ^ y[5] ^ y[6] ^ y[7] ^ y[8] ^ y[9];
}

fn emit(x: Fe, y: Fe, lane: u32, step: u32, local_index: u32, now: bool) {
    if SPLIT_MODE == 2u {
        check(x, lane, step);
        consume_y(y);
        flush_checks(local_index, now);
    } else if SPLIT_MODE == 3u {
        eth_check(x, y);
    } else if has_lane {
        store_point(x, y, step, arrayLength(&points), lane);
    }
}

@compute @workgroup_size(64)
fn generate(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    if SPLIT_MODE == 2u {
        load_checksum_table(local_index);
    }
    let lanes = arrayLength(&points);
    has_lane = id.x < lanes;
    if SPLIT_MODE != 2u && !has_lane {
        return;
    }
    if SPLIT_MODE == 2u && leaves_early(has_lane) {
        return;
    }
    let lane = min(id.x, lanes - 1u);

    var p = fe_point(points[lane]);
    var prod: array<array<vec2<u32>, 5>, BATCH>;
    for (var round = 0u; round < params.rounds; round++) {
        let centre = round * KEYS + HALF;

        var acc = fe_sub(table[0].x, p.x);
        prod[0][0] = vec2(acc[0], acc[1]);
        prod[0][1] = vec2(acc[2], acc[3]);
        prod[0][2] = vec2(acc[4], acc[5]);
        prod[0][3] = vec2(acc[6], acc[7]);
        prod[0][4] = vec2(acc[8], acc[9]);
        let batch = params.batch;
        for (var j = 1u; j < batch; j++) {
            acc = fe_mul_wide(acc, fe_sub_wide(table[j].x, p.x));
            prod[j][0] = vec2(acc[0], acc[1]);
            prod[j][1] = vec2(acc[2], acc[3]);
            prod[j][2] = vec2(acc[4], acc[5]);
            prod[j][3] = vec2(acc[6], acc[7]);
            prod[j][4] = vec2(acc[8], acc[9]);
        }
        let y = p.y;
        if has_lane {
            points[lane].x = U256(y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
            points[lane].y[0] = y[8];
            points[lane].y[1] = y[9];
        }
        var inv = fe_inv(acc);
        let back = points[lane].x;
        p.y = Fe(back[0], back[1], back[2], back[3], back[4], back[5], back[6], back[7],
            points[lane].y[0], points[lane].y[1]);

        for (var j = batch; j > 0u; j--) {
            let k = j - 1u;
            var inv_k = inv;
            if k > 0u {
                let w = prod[k - 1u];
                inv_k = fe_mul(inv, Fe(w[0].x, w[0].y, w[1].x, w[1].y, w[2].x, w[2].y,
                    w[3].x, w[3].y, w[4].x, w[4].y));
                inv = fe_mul_wide(inv, fe_sub_wide(table[k].x, p.x));
            }
            let q = table[k];
            let is_next = k == 0u;
            for (var sign = 0u; sign < 2u; sign++) {
                let minus = sign == 1u && !is_next;
                var x = p.x;
                var y = p.y;
                var step = centre;
                if !(is_next && sign == 0u) {
                    var dy: Fe;
                    if minus {
                        dy = fe_add_wide(q.y, p.y);
                    } else {
                        dy = fe_sub_wide(q.y, p.y);
                    }
                    let lambda = fe_mul_wide(inv_k, dy);
                    x = fe_sub2(fe_sqr(lambda), p.x, q.x);
                    if is_next {
                        p = FePoint(x, fe_sub(fe_mul_wide(lambda, fe_sub_wide(p.x, x)), p.y));
                        continue;
                    }
                    if SPLIT_MODE != 0u {
                        // For C - q, lambda is minus the slope.
                        let t = fe_mul_wide(lambda, fe_sub_wide(p.x, x));
                        if minus {
                            y = fe_sub2(Fe(), t, p.y);
                        } else {
                            y = fe_sub(t, p.y);
                        }
                    }
                    step = select(centre + k, centre - k, minus);
                }
                emit(x, y, lane, step, local_index, is_next);
            }
        }
    }
    if has_lane {
        points[lane] = canonical_point(p);
        if SPLIT_MODE == 2u || SPLIT_MODE == 3u {
            xs[lane] = sink;
        }
    }
}

// Matches the points that generate stored for this chunk: one thread per lane, which goes
// through the lane's steps in order.
@compute @workgroup_size(64)
fn check_pass(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    load_checksum_table(local_index);
    let lanes = arrayLength(&points);
    has_lane = id.x < lanes;
    if leaves_early(has_lane) {
        return;
    }
    let lane = min(id.x, lanes - 1u);
    let steps = params.rounds * KEYS;
    let base = step_base.x;
    for (var s = 0u; s < steps; s++) {
        let x = load_x(s, lanes, lane);
        if SPLIT_MODE == 4u {
            eth_check(x, load_y(s, lanes, lane));
        } else {
            check(x, lane, base + s);
        }
        if SPLIT_MODE == 1u {
            consume_y(load_y(s, lanes, lane));
        }
        flush_checks(local_index, s % KEYS == KEYS - 1u);
    }
    // After the thread's last load, so it only overwrites a word that it has read.
    if has_lane && SPLIT_MODE != 0u {
        xs[lane] = sink;
    }
}
