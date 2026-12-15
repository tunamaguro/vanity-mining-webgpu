// The full check of search.wgsl, as in check.wgsl, for patterns whose filter (may_match and
// may_match_low) lets few keys through (see matcher::queues_checks): matches the keys at x,
// BETA * x and BETA^2 * x = -x - BETA * x against the patterns on the GPU and records the ones
// that match. Needs search.wgsl and the matcher from matcher::wgsl.
//
// check.wgsl runs the whole check right where an x gets through the filter. Threads that run
// together (a warp of 32 on the RTX 4080, 16 on the UHD 770) wait for each other there, so the
// check takes as long as if every x of the warp had got through as soon as one has: for a
// suffix of 8 characters, which lets one x in 20 through, that is 8 in 10 on the RTX 4080.
// Here an x that gets through goes into a queue of the workgroup, and once the queue holds
// THRESHOLD, every thread takes its share of them: for that suffix, the RTX 4080 ran 32 to 40%
// faster and the UHD 770 24 to 25%.
//
// The queue lives in workgroup memory, which the UHD 770 shares between the workgroups that run
// at the same time. At 9 KB, so few of them fit that it ran a fifth slower than check.wgsl;
// THRESHOLD 48 (5.3 KB) was the fastest on both GPUs. When nearly every x gets through, it
// is slower than check.wgsl (8% on the UHD 770), which is why only some patterns use it.

// The filter takes x before the carry (the top word and low bit estimates are bounded for the
// limbs of fe_sub2_raw), and only the x that get through are carried, in flush_checks: for an 8
// character suffix, the RTX 4080 ran 1 to 2% faster and the UHD 770 under Vulkan up to 2%
// (under DX12, 0.8% slower for 8 characters and up to 0.5% faster for 9 and 10).
const CHECK_UNCARRIED_X = true;

// How many queued x make every thread take its share.
const THRESHOLD: u32 = 48u;
// flush_checks runs after each check, which adds at most one x for each of the 64 threads.
const QUEUE: u32 = THRESHOLD + 63u;
// The queued x, the 10 words of each as 5 vec2 (as search.wgsl keeps prod), and their lane and
// step.
var<workgroup> queue_x: array<array<vec2<u32>, 5>, QUEUE>;
var<workgroup> queue_where: array<vec2<u32>, QUEUE>;
var<workgroup> queued: atomic<u32>;

fn check(x: Fe, lane: u32, step: u32) {
    // The filter of check.wgsl.
    let tops = fe_beta_top_words(x);
    let lows = suffix_fracs(x);
    let may = (may_match(fe_top_word(x), 1u) & may_match_low(lows.x, SUFFIX_FRAC_WIDTHS.x))
        | (may_match(tops.x, BETA_TOP_WIDTHS.x) & may_match_low(lows.y, SUFFIX_FRAC_WIDTHS.y))
        | (may_match(tops.y, BETA_TOP_WIDTHS.y) & may_match_low(lows.z, SUFFIX_FRAC_WIDTHS.z));
    if !may || !has_lane {
        return;
    }
    let i = atomicAdd(&queued, 1u);
    queue_x[i][0] = vec2(x[0], x[1]);
    queue_x[i][1] = vec2(x[2], x[3]);
    queue_x[i][2] = vec2(x[4], x[5]);
    queue_x[i][3] = vec2(x[6], x[7]);
    queue_x[i][4] = vec2(x[8], x[9]);
    queue_where[i] = vec2(lane, step);
}

// Runs the queued checks, shared among the threads, if there are THRESHOLD or, with `now`,
// any. Every thread of the workgroup calls it at the same points, from uniform control flow.
fn flush_checks(local_index: u32, now: bool) {
    // A barrier, then the count every thread has queued so far.
    let n = workgroupUniformLoad(&queued);
    if n < THRESHOLD && !(now && n > 0u) {
        return;
    }
    for (var i = local_index; i < n; i += 64u) {
        let w = queue_x[i];
        let x = fe_spread2(Fe(w[0].x, w[0].y, w[1].x, w[1].y, w[2].x, w[2].y, w[3].x, w[3].y, w[4].x, w[4].y));
        let lane = queue_where[i].x;
        let step = queue_where[i].y;
        // As in check.wgsl, but with the whole match in a loop over the three: first_tests and
        // matching_group_after made the UHD 770 2% slower here under DX12 (2% faster under
        // Vulkan, and no change on the RTX 4080).
        let u1 = fe_beta_to_u256(x);
        let u0 = fe_to_u256(x);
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
                record_hit(lane, step, power, group);
            }
        }
    }
    // Every thread is done with the queue before it starts again from 0, and the 0 is seen
    // before any thread queues the next x.
    workgroupBarrier();
    if local_index == 0u {
        atomicStore(&queued, 0u);
    }
    workgroupBarrier();
}

// Every thread stays for the barriers of flush_checks.
fn leaves_early(has_lane: bool) -> bool {
    return false;
}
