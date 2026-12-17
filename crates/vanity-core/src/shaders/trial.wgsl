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
                    let a = lambda;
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
                    if !is_next {
                        let corr = shift_xy + table[64u + k/5u][k%5u].xy;
                        let t0 = (c0 & 8191u) + 0u;
                    let t1 = (c1 & 8191u) + (c0 >> 13u);
                    let t2 = (c2 & 8191u) + (c1 >> 13u);
                    let t3 = (c3 & 8191u) + (c2 >> 13u);
                    let t4 = (c4 & 8191u) + (c3 >> 13u);
                    let t5 = (c5 & 8191u) + (c4 >> 13u);
                    let t6 = (c6 & 8191u) + (c5 >> 13u);
                    let t7 = (c7 & 8191u) + (c6 >> 13u);
                    let t8 = (c8 & 8191u) + (c7 >> 13u);
                    let t9 = (c9 & 8191u) + (c8 >> 13u);
                    let t10 = (c10 & 8191u) + (c9 >> 13u);
                    let t11 = (c11 & 8191u) + (c10 >> 13u);
                    let t12 = (c12 & 8191u) + (c11 >> 13u);
                    let t13 = (c13 & 8191u) + (c12 >> 13u);
                    let t14 = (c14 & 8191u) + (c13 >> 13u);
                    let t15 = (c15 & 8191u) + (c14 >> 13u);
                    let t16 = (c16 & 8191u) + (c15 >> 13u);
                    let t17 = (c17 & 8191u) + (c16 >> 13u);
                    let t18 = (c18 & 8191u) + (c17 >> 13u);
                    let t19 = (c19 & 8191u) + (c18 >> 13u);
                    let t20 = (c20 & 8191u) + (c19 >> 13u);
                    let t21 = (c21 & 8191u) + (c20 >> 13u);
                    let t22 = (c22 & 8191u) + (c21 >> 13u);
                    let t23 = (c23 & 8191u) + (c22 >> 13u);
                    let t24 = (c24 & 8191u) + (c23 >> 13u);
                    let t25 = (c25 & 8191u) + (c24 >> 13u);
                    let t26 = (c26 & 8191u) + (c25 >> 13u);
                    let t27 = (c27 & 8191u) + (c26 >> 13u);
                    let t28 = (c28 & 8191u) + (c27 >> 13u);
                    let t29 = (c29 & 8191u) + (c28 >> 13u);
                    let t30 = (c30 & 8191u) + (c29 >> 13u);
                    let t31 = (c31 & 8191u) + (c30 >> 13u);
                    let t32 = (c32 & 8191u) + (c31 >> 13u);
                    let t33 = (c33 & 8191u) + (c32 >> 13u);
                    let t34 = (c34 & 8191u) + (c33 >> 13u);
                    let t35 = (c35 & 8191u) + (c34 >> 13u);
                    let t36 = (c36 & 8191u) + (c35 >> 13u);
                    let t37 = (c37 & 8191u) + (c36 >> 13u);
                    let t38 = (c38 & 8191u) + (c37 >> 13u);
                    let t39 = 0u + (c38 >> 13u);
                        let v = t18 * 1024u + t19 * 8388608u + t35 * 128u + t36 * 1048576u + t37 * 1954u + t38 * 16007168u + t39 * 2281701376u - corr.x;
                        let w = t0 * 2062117419u + t1 * 759524528u + t2 * 2912284700u + t3 * 3187902519u + t4 * 1896277572u + t5 * 3704131389u + t6 * 300395277u + t7 * 4116816295u + t8 * 875882909u + t9 * 2637405705u + t10 * 1942037972u + t11 * 616204667u + t12 * 1362057369u + t13 * 3943902082u + t14 * 1701858907u + t15 * 164323655u + t16 * 1814621310u + t17 * 495963582u + t18 * 4189567465u + t19 * 4147979547u + t20 * 2762173164u + t21 * 1834842486u + t22 * 2939080533u + t23 * 3656032199u + t24 * 1408821641u + t25 * 489762586u + t26 * 635650233u + t27 * 1746345091u + t28 * 3817885760u + t29 * 168295363u + t30 * 4286077127u + t31 * 186180188u + t32 * 474710191u + t33 * 1880484629u + t34 * 3177353432u + t35 * 1377504900u + t36 * 1641057468u + t37 * 295142303u + t38 * 4034124925u + t39 * 2073014130u - corr.y;
                        let possible = may_match(v - 6u, 29904u)
                             | may_match(w - 248520u, 967514u)
                             | may_match(0u - v - w - 748894u, 997416u);
                        if !possible { continue; }
                    }
                    // h_i: the low 13 bits of column 20 + i and the rest of column 19 + i (2^260 and up).
                        // Column 19 stays whole.
                        let h0 = c20 & 8191u;
                        let h1 = (c21 & 8191u) + (c20 >> 13u);
                        let h2 = (c22 & 8191u) + (c21 >> 13u);
                        let h3 = (c23 & 8191u) + (c22 >> 13u);
                        let h4 = (c24 & 8191u) + (c23 >> 13u);
                        let h5 = (c25 & 8191u) + (c24 >> 13u);
                        let h6 = (c26 & 8191u) + (c25 >> 13u);
                        let h7 = (c27 & 8191u) + (c26 >> 13u);
                        let h8 = (c28 & 8191u) + (c27 >> 13u);
                        let h9 = (c29 & 8191u) + (c28 >> 13u);
                        let h10 = (c30 & 8191u) + (c29 >> 13u);
                        let h11 = (c31 & 8191u) + (c30 >> 13u);
                        let h12 = (c32 & 8191u) + (c31 >> 13u);
                        let h13 = (c33 & 8191u) + (c32 >> 13u);
                        let h14 = (c34 & 8191u) + (c33 >> 13u);
                        let h15 = (c35 & 8191u) + (c34 >> 13u);
                        let h16 = (c36 & 8191u) + (c35 >> 13u);
                        let h17 = (c37 & 8191u) + (c36 >> 13u);
                        let h18 = (c38 & 8191u) + (c37 >> 13u);
                        let h19 = c38 >> 13u;
                        // Fold h into limbs 11..21 and carry them: vh11..vh21, and vh22 above them.
                        // vh20 and up are 2^260 and up.
                        let u11 = c11 + h11 * 15632u + (h9 << 10u);
                        let vh11 = u11 & 8191u;
                        let u12 = c12 + h12 * 15632u + (h10 << 10u);
                        let vht12 = (u11 >> 13u) + u12;
                        let vh12 = vht12 & 8191u;
                        let u13 = c13 + h13 * 15632u + (h11 << 10u);
                        let vht13 = (vht12 >> 13u) + u13;
                        let vh13 = vht13 & 8191u;
                        let u14 = c14 + h14 * 15632u + (h12 << 10u);
                        let vht14 = (vht13 >> 13u) + u14;
                        let vh14 = vht14 & 8191u;
                        let u15 = c15 + h15 * 15632u + (h13 << 10u);
                        let vht15 = (vht14 >> 13u) + u15;
                        let vh15 = vht15 & 8191u;
                        let u16 = c16 + h16 * 15632u + (h14 << 10u);
                        let vht16 = (vht15 >> 13u) + u16;
                        let vh16 = vht16 & 8191u;
                        let u17 = c17 + h17 * 15632u + (h15 << 10u);
                        let vht17 = (vht16 >> 13u) + u17;
                        let vh17 = vht17 & 8191u;
                        let u18 = c18 + h18 * 15632u + (h16 << 10u);
                        let vht18 = (vht17 >> 13u) + u18;
                        let vh18 = vht18 & 8191u;
                        let u19 = c19 + h19 * 15632u + (h17 << 10u);
                        let vht19 = (vht18 >> 13u) + u19;
                        let vh19 = vht19 & 8191u;
                        let u20 = h18 << 10u;
                        let vht20 = (vht19 >> 13u) + u20;
                        let vh20 = vht20 & 8191u;
                        let u21 = h19 << 10u;
                        let vht21 = (vht20 >> 13u) + u21;
                        let vh21 = vht21 & 8191u;
                        let vh22 = vht21 >> 13u;
                        // Add vh20..vh22 to h0..h2, fold into limbs 0..10 and carry them: v0..v10, and v11 to add to
                        // limb 11.
                        let hf0 = h0 + vh20;
                        let hf1 = h1 + vh21;
                        let hf2 = h2 + vh22;
                        let u0 = c0 + hf0 * 15632u;
                        let v0 = u0 & 8191u;
                        let u1 = c1 + hf1 * 15632u;
                        let vt1 = (u0 >> 13u) + u1;
                        let v1 = vt1 & 8191u;
                        let u2 = c2 + hf2 * 15632u + (hf0 << 10u);
                        let vt2 = (vt1 >> 13u) + u2;
                        let v2 = vt2 & 8191u;
                        let u3 = c3 + h3 * 15632u + (hf1 << 10u);
                        let vt3 = (vt2 >> 13u) + u3;
                        let v3 = vt3 & 8191u;
                        let u4 = c4 + h4 * 15632u + (hf2 << 10u);
                        let vt4 = (vt3 >> 13u) + u4;
                        let v4 = vt4 & 8191u;
                        let u5 = c5 + h5 * 15632u + (h3 << 10u);
                        let vt5 = (vt4 >> 13u) + u5;
                        let v5 = vt5 & 8191u;
                        let u6 = c6 + h6 * 15632u + (h4 << 10u);
                        let vt6 = (vt5 >> 13u) + u6;
                        let v6 = vt6 & 8191u;
                        let u7 = c7 + h7 * 15632u + (h5 << 10u);
                        let vt7 = (vt6 >> 13u) + u7;
                        let v7 = vt7 & 8191u;
                        let u8 = c8 + h8 * 15632u + (h6 << 10u);
                        let vt8 = (vt7 >> 13u) + u8;
                        let v8 = vt8 & 8191u;
                        let u9 = c9 + h9 * 15632u + (h7 << 10u);
                        let vt9 = (vt8 >> 13u) + u9;
                        let v9 = vt9 & 8191u;
                        let u10 = c10 + h10 * 15632u + (h8 << 10u);
                        let vt10 = (vt9 >> 13u) + u10;
                        let v10 = vt10 & 8191u;
                        let v11 = vt10 >> 13u;
                        let j11 = vh11 + v11;
                        let r11 = j11 & 8191u;
                        let r12 = vh12 + (j11 >> 13u);
                        let square = Fe(v0 | (v1 << 16u), v2 | (v3 << 16u), v4 | (v5 << 16u), v6 | (v7 << 16u), v8 | (v9 << 16u), v10 | (r11 << 16u), r12 | (vh13 << 16u), vh14 | (vh15 << 16u), vh16 | (vh17 << 16u), vh18 | (vh19 << 16u));
                    x = fe_sub2_raw(square, p.x, q.x);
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
