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
    var prod: array<array<vec2<u32>, 5>, 62>;
    for (var round = 0u; round < params.rounds; round++) {
        let centre = round * KEYS + HALF;


        let pairs = params.batch / 2u;
        var acc: Fe;
        for (var i = 0u; i < pairs; i++) {
            let mh = table_point(64u + i);
            let d = fe_sub(fe_sqr(fe_sub(p.x, mh.x)), mh.y);
            if i == 0u {
                acc = d;
            } else {
                prod[2u*i - 2u][0] = vec2(acc[0], acc[1]);
                prod[2u*i - 2u][1] = vec2(acc[2], acc[3]);
                prod[2u*i - 2u][2] = vec2(acc[4], acc[5]);
                prod[2u*i - 2u][3] = vec2(acc[6], acc[7]);
                prod[2u*i - 2u][4] = vec2(acc[8], acc[9]);
                prod[2u*i - 1u][0] = vec2(d[0], d[1]);
                prod[2u*i - 1u][1] = vec2(d[2], d[3]);
                prod[2u*i - 1u][2] = vec2(d[4], d[5]);
                prod[2u*i - 1u][3] = vec2(d[6], d[7]);
                prod[2u*i - 1u][4] = vec2(d[8], d[9]);
                acc = fe_mul(acc,d);
            }
        }
        var inv = fe_inv(acc);
        for (var j = pairs; j > 0u; j--) {
            let i = j - 1u;
            var both = inv;
            if i > 0u {
                let w = prod[2u*i - 2u];
                let z = prod[2u*i - 1u];
                both = fe_mul(inv, Fe(w[0].x, w[0].y, w[1].x, w[1].y, w[2].x, w[2].y, w[3].x, w[3].y, w[4].x, w[4].y));
                inv = fe_mul(inv, Fe(z[0].x, z[0].y, z[1].x, z[1].y, z[2].x, z[2].y, z[3].x, z[3].y, z[4].x, z[4].y));
            }
            for (var side = 0u; side < 2u; side++) {
                let k = 2u*i + 1u - side;
                let inv_k = fe_mul_wide(both, fe_sub_wide(table_x(k ^ 1u), p.x));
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
        }
        }
    if has_lane {
        points[lane] = canonical_point(p);
    }
}
