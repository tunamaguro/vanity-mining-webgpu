// The full check of search.wgsl: matches the keys at x, BETA * x and BETA^2 * x = -x - BETA * x
// against the patterns on the GPU and records the ones that match. Needs search.wgsl and the
// matcher from matcher::wgsl.

// suffix_fracs, fe_to_u256 and fe_beta_to_u256 need the usual limb bounds, so x is carried.
const CHECK_UNCARRIED_X = false;

fn check(x: Fe, lane: u32, step: u32) {
    // Making an x canonical takes a full carry, and most keys are ruled out from the top words
    // before that. fe_beta_top_words gives a range for those of BETA * x and BETA^2 * x without
    // the multiplication (20 multiply-adds instead of 300), so the other two x are only worked
    // out when a top word may match. Likewise suffix_fracs, from the low bits, for a suffix of 8
    // or more characters.
    let tops = fe_beta_top_words(x);
    let lows = suffix_fracs(x);
    let may = (may_match(fe_top_word(x), 1u) & may_match_low(lows.x, SUFFIX_FRAC_WIDTHS.x))
        | (may_match(tops.x, BETA_TOP_WIDTHS.x) & may_match_low(lows.y, SUFFIX_FRAC_WIDTHS.y))
        | (may_match(tops.y, BETA_TOP_WIDTHS.y) & may_match_low(lows.z, SUFFIX_FRAC_WIDTHS.z));
    if !may || !has_lane {
        return;
    }
    // x and BETA * x are made canonical, BETA * x straight from the limbs of x (fe_beta_to_u256:
    // short suffixes and contains ran up to 8% faster than with fe_mul by BETA and fe_to_u256),
    // and BETA^2 * x = -x - BETA * x is worked out from those. (Written as a loop over the
    // three, with fe_to_u256 only once, the kernel ran 10% slower on both GPUs, also for a
    // prefix, which almost never gets here. Written out without the loop, it ran 1 to 6% slower
    // everywhere but on the UHD 770 under DX12.) BETA * x comes first, so the 8 words of the
    // canonical x are not kept through its long sums: the UHD 770 ran short suffixes about 1%
    // faster, and the queued check of an 8 character suffix 4% faster under DX12.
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

// check does all its work at once.
fn flush_checks(local_index: u32, now: bool) {}

// Threads without a lane can leave: there are no barriers here.
fn leaves_early(has_lane: bool) -> bool {
    return !has_lane;
}
