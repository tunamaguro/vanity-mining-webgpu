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
        let shift_xy = vec2(fe_top_word(p.x), fe_beta_top_words_fine(p.x).x);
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
            var inv_k = inv;
            if k > 0u {
                let w = prod[k - 1u];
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
                    if !is_next {
                        let corr = shift_xy + table[64u + k/5u][k%5u].xy;
                        if !raw_may(lambda, corr) { continue; }
                    }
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

fn raw_may(a: Fe, corr: vec2<u32>) -> bool {
    let a0 = a[0] & 0xffffu;
    let a1 = a[0] >> 16u;
    let a2 = a[1] & 0xffffu;
    let a3 = a[1] >> 16u;
    let a4 = a[2] & 0xffffu;
    let a5 = a[2] >> 16u;
    let a6 = a[3] & 0xffffu;
    let a7 = a[3] >> 16u;
    let a8 = a[4] & 0xffffu;
    let a9 = a[4] >> 16u;
    let a10 = a[5] & 0xffffu;
    let a11 = a[5] >> 16u;
    let a12 = a[6] & 0xffffu;
    let a13 = a[6] >> 16u;
    let a14 = a[7] & 0xffffu;
    let a15 = a[7] >> 16u;
    let a16 = a[8] & 0xffffu;
    let a17 = a[8] >> 16u;
    let a18 = a[9] & 0xffffu;
    let a19 = a[9] >> 16u;
    // Karatsuba on the cross terms: s = a0 + a1.
    let sa0 = a[0] + a[5];
    let sa0_0 = sa0 & 0xffffu;
    let sa0_1 = sa0 >> 16u;
    let sa1 = a[1] + a[6];
    let sa1_0 = sa1 & 0xffffu;
    let sa1_1 = sa1 >> 16u;
    let sa2 = a[2] + a[7];
    let sa2_0 = sa2 & 0xffffu;
    let sa2_1 = sa2 >> 16u;
    let sa3 = a[3] + a[8];
    let sa3_0 = sa3 & 0xffffu;
    let sa3_1 = sa3 >> 16u;
    let sa4 = a[4] + a[9];
    let sa4_0 = sa4 & 0xffffu;
    let sa4_1 = sa4 >> 16u;
    // For k = 0..9: L, H and T of k and k + 10, then columns k, k + 30, k + 10 and k + 20.
    let mid0 = a0 * a10;
    let c0 = a0 * a0;
    let lo10 = a1 * a9 + a2 * a8 + a3 * a7 + a4 * a6;
    let hi10 = a11 * a19 + a12 * a18 + a13 * a17 + a14 * a16;
    let mid10 = sa0_1 * sa4_1 + sa1_0 * sa4_0 + sa1_1 * sa3_1 + sa2_0 * sa3_0 + a5 * a15;
    let c30 = (hi10 << 1u) + a15 * a15;
    let q10 = mid0 + lo10;
    let q20 = mid10 - lo10 - hi10;
    let c10 = (q10 << 1u) + a5 * a5;
    let c20 = (q20 << 1u) + a10 * a10;
    let lo1 = a0 * a1;
    let hi1 = a10 * a11;
    let mid1 = sa0_0 * sa0_1;
    let c1 = lo1 << 1u;
    let lo11 = a2 * a9 + a3 * a8 + a4 * a7 + a5 * a6;
    let hi11 = a12 * a19 + a13 * a18 + a14 * a17 + a15 * a16;
    let mid11 = sa1_0 * sa4_1 + sa1_1 * sa4_0 + sa2_0 * sa3_1 + sa2_1 * sa3_0;
    let c31 = hi11 << 1u;
    let d1 = lo11 - hi1;
    let q11 = mid1 + d1 - lo1;
    let q21 = mid11 - hi11 - d1;
    let c11 = q11 << 1u;
    let c21 = q21 << 1u;
    let lo2 = a0 * a2;
    let hi2 = a10 * a12;
    let mid2 = sa0_0 * sa1_0 + a1 * a11;
    let c2 = (lo2 << 1u) + a1 * a1;
    let lo12 = a3 * a9 + a4 * a8 + a5 * a7;
    let hi12 = a13 * a19 + a14 * a18 + a15 * a17;
    let mid12 = sa1_1 * sa4_1 + sa2_0 * sa4_0 + sa2_1 * sa3_1 + a6 * a16;
    let c32 = (hi12 << 1u) + a16 * a16;
    let d2 = lo12 - hi2;
    let q12 = mid2 + d2 - lo2;
    let q22 = mid12 - hi12 - d2;
    let c12 = (q12 << 1u) + a6 * a6;
    let c22 = (q22 << 1u) + a11 * a11;
    let lo3 = a0 * a3 + a1 * a2;
    let hi3 = a10 * a13 + a11 * a12;
    let mid3 = sa0_0 * sa1_1 + sa0_1 * sa1_0;
    let c3 = lo3 << 1u;
    let lo13 = a4 * a9 + a5 * a8 + a6 * a7;
    let hi13 = a14 * a19 + a15 * a18 + a16 * a17;
    let mid13 = sa2_0 * sa4_1 + sa2_1 * sa4_0 + sa3_0 * sa3_1;
    let c33 = hi13 << 1u;
    let d3 = lo13 - hi3;
    let q13 = mid3 + d3 - lo3;
    let q23 = mid13 - hi13 - d3;
    let c13 = q13 << 1u;
    let c23 = q23 << 1u;
    let lo4 = a0 * a4 + a1 * a3;
    let hi4 = a10 * a14 + a11 * a13;
    let mid4 = sa0_0 * sa2_0 + sa0_1 * sa1_1 + a2 * a12;
    let c4 = (lo4 << 1u) + a2 * a2;
    let lo14 = a5 * a9 + a6 * a8;
    let hi14 = a15 * a19 + a16 * a18;
    let mid14 = sa2_1 * sa4_1 + sa3_0 * sa4_0 + a7 * a17;
    let c34 = (hi14 << 1u) + a17 * a17;
    let d4 = lo14 - hi4;
    let q14 = mid4 + d4 - lo4;
    let q24 = mid14 - hi14 - d4;
    let c14 = (q14 << 1u) + a7 * a7;
    let c24 = (q24 << 1u) + a12 * a12;
    let lo5 = a0 * a5 + a1 * a4 + a2 * a3;
    let hi5 = a10 * a15 + a11 * a14 + a12 * a13;
    let mid5 = sa0_0 * sa2_1 + sa0_1 * sa2_0 + sa1_0 * sa1_1;
    let c5 = lo5 << 1u;
    let lo15 = a6 * a9 + a7 * a8;
    let hi15 = a16 * a19 + a17 * a18;
    let mid15 = sa3_0 * sa4_1 + sa3_1 * sa4_0;
    let c35 = hi15 << 1u;
    let d5 = lo15 - hi5;
    let q15 = mid5 + d5 - lo5;
    let q25 = mid15 - hi15 - d5;
    let c15 = q15 << 1u;
    let c25 = q25 << 1u;
    let lo6 = a0 * a6 + a1 * a5 + a2 * a4;
    let hi6 = a10 * a16 + a11 * a15 + a12 * a14;
    let mid6 = sa0_0 * sa3_0 + sa0_1 * sa2_1 + sa1_0 * sa2_0 + a3 * a13;
    let c6 = (lo6 << 1u) + a3 * a3;
    let lo16 = a7 * a9;
    let hi16 = a17 * a19;
    let mid16 = sa3_1 * sa4_1 + a8 * a18;
    let c36 = (hi16 << 1u) + a18 * a18;
    let d6 = lo16 - hi6;
    let q16 = mid6 + d6 - lo6;
    let q26 = mid16 - hi16 - d6;
    let c16 = (q16 << 1u) + a8 * a8;
    let c26 = (q26 << 1u) + a13 * a13;
    let lo7 = a0 * a7 + a1 * a6 + a2 * a5 + a3 * a4;
    let hi7 = a10 * a17 + a11 * a16 + a12 * a15 + a13 * a14;
    let mid7 = sa0_0 * sa3_1 + sa0_1 * sa3_0 + sa1_0 * sa2_1 + sa1_1 * sa2_0;
    let c7 = lo7 << 1u;
    let lo17 = a8 * a9;
    let hi17 = a18 * a19;
    let mid17 = sa4_0 * sa4_1;
    let c37 = hi17 << 1u;
    let d7 = lo17 - hi7;
    let q17 = mid7 + d7 - lo7;
    let q27 = mid17 - hi17 - d7;
    let c17 = q17 << 1u;
    let c27 = q27 << 1u;
    let lo8 = a0 * a8 + a1 * a7 + a2 * a6 + a3 * a5;
    let hi8 = a10 * a18 + a11 * a17 + a12 * a16 + a13 * a15;
    let mid8 = sa0_0 * sa4_0 + sa0_1 * sa3_1 + sa1_0 * sa3_0 + sa1_1 * sa2_1 + a4 * a14;
    let c8 = (lo8 << 1u) + a4 * a4;
    let mid18 = a9 * a19;
    let c38 = a19 * a19;
    let q18 = mid8 - lo8 - hi8;
    let q28 = mid18 + hi8;
    let c18 = (q18 << 1u) + a9 * a9;
    let c28 = (q28 << 1u) + a14 * a14;
    let lo9 = a0 * a9 + a1 * a8 + a2 * a7 + a3 * a6 + a4 * a5;
    let hi9 = a10 * a19 + a11 * a18 + a12 * a17 + a13 * a16 + a14 * a15;
    let mid9 = sa0_0 * sa4_1 + sa0_1 * sa4_0 + sa1_0 * sa3_1 + sa1_1 * sa3_0 + sa2_0 * sa2_1;
    let c9 = lo9 << 1u;
    let q19 = mid9 - lo9 - hi9;
    let q29 = hi9;
    let c19 = q19 << 1u;
    let c29 = q29 << 1u;

    let v = (c15 >> 29u) * 1u + (c16 >> 16u) * 1u + (c17 >> 3u) * 1u + c18 * 1024u + c19 * 8388608u + (c33 >> 19u) * 1u + (c34 >> 6u) * 1u + c35 * 128u + (c35 >> 21u) * 61u + c36 * 1048576u + (c36 >> 12u) * 977u + c37 * 1954u + c38 * 16007168u - corr.x;
    let w = c0 * 2062117419u + (c0 >> 9u) * 203u + c1 * 759524528u + (c1 >> 11u) * 4294966279u + c2 * 2912284700u + (c2 >> 13u) * 2103u + c3 * 3187902519u + (c3 >> 14u) * 3209u + c4 * 1896277572u + (c4 >> 14u) * 7803u + c5 * 3704131389u + (c5 >> 13u) * 2829u + c6 * 300395277u + (c6 >> 15u) * 1693u + c7 * 4116816295u + (c7 >> 13u) * 2461u + c8 * 875882909u + (c8 >> 15u) * 4294965285u + c9 * 2637405705u + (c9 >> 15u) * 5969u + c10 * 1942037972u + (c10 >> 15u) * 9707u + c11 * 616204667u + (c11 >> 16u) * 4294952139u + c12 * 1362057369u + (c12 >> 14u) * 5893u + c13 * 3943902082u + (c13 >> 13u) * 3675u + c14 * 1701858907u + (c14 >> 16u) * 2619u + c15 * 164323655u + (c15 >> 14u) * 6397u + c16 * 1814621310u + (c16 >> 15u) * 14071u + c17 * 495963582u + (c17 >> 16u) * 4294954825u + c18 * 4189567465u + (c18 >> 16u) * 10459u + c19 * 4147979547u + (c19 >> 15u) * 11183u + c20 * 2762173164u + (c20 >> 14u) * 4294963949u + c21 * 1834842486u + (c21 >> 13u) * 3925u + c22 * 2939080533u + (c22 >> 17u) * 4294966389u + c23 * 3656032199u + (c23 >> 14u) * 4883u + c24 * 1408821641u + (c24 >> 12u) * 1933u + c25 * 489762586u + (c25 >> 16u) * 1479u + c26 * 635650233u + (c26 >> 14u) * 4294965509u + c27 * 1746345091u + (c27 >> 7u) * 4294967233u + c28 * 3817885760u + (c28 >> 15u) * 4294962955u + c29 * 168295363u + (c29 >> 13u) * 4294965447u + c30 * 4286077127u + (c30 >> 11u) * 151u + c31 * 186180188u + (c31 >> 16u) * 1403u + c32 * 474710191u + (c32 >> 14u) * 5673u + c33 * 1880484629u + (c33 >> 14u) * 4294959537u + c34 * 3177353432u + (c34 >> 14u) * 7433u + c35 * 1377504900u + (c35 >> 11u) * 815u + c36 * 1641057468u + (c36 >> 13u) * 927u + c37 * 295142303u + (c37 >> 14u) * 4294965499u + c38 * 4034124925u + (c38 >> 12u) * 1977u - corr.y;
    return may_match(v - 6u, 1058u)
        | may_match(w - 135418u, 327562u)
        | may_match(0u - v - w - 193198u, 328618u);
}
