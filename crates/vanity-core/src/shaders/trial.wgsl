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

    let first = id.x * 2u;
    has_lane = first < lanes;
    if leaves_early(has_lane) { return; }
    var p0 = fe_point(points[min(first, lanes-1u)]);
    var p1 = fe_point(points[min(first+1u, lanes-1u)]);
    var prod: array<array<vec2<u32>, 5>, 128>;
    for (var round = 0u; round < params.rounds; round++) {
        let centre = round * KEYS + HALF;
        var acc = fe_sub(table_x(0u), p0.x);
        let batch = params.batch * 2u;
        for (var j = 1u; j < batch; j++) {
            prod[j-1u][0] = vec2(acc[0], acc[1]);
            prod[j-1u][1] = vec2(acc[2], acc[3]);
            prod[j-1u][2] = vec2(acc[4], acc[5]);
            prod[j-1u][3] = vec2(acc[6], acc[7]);
            prod[j-1u][4] = vec2(acc[8], acc[9]);
            var cx = p0.x;
            if j >= 64u { cx = p1.x; }
            acc = fe_mul_wide(acc, fe_sub_wide(table_x(j & 63u), cx));
        }
        var inv = fe_inv(acc);
        var p = p1;
        for (var j = batch; j > 0u; j--) {
            let idx = j - 1u;
            let k = idx & 63u;
            let lane = first + (idx >> 6u);
            has_lane = lane < lanes;
            if idx == 63u { p1 = p; p = p0; }
            var inv_k = inv;
            if idx > 0u {
                let w = prod[idx - 1u];
                inv_k = fe_mul(inv, Fe(w[0].x, w[0].y, w[1].x, w[1].y, w[2].x, w[2].y,
                    w[3].x, w[3].y, w[4].x, w[4].y));
                inv = fe_mul_wide(inv, fe_sub_wide(table_x(k), p.x));
            }
            let q = table_point(k);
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

        p0 = p;
    }
    if first < lanes { points[first] = canonical_point(p0); }
    if first+1u < lanes { points[first+1u] = canonical_point(p1); }
}
