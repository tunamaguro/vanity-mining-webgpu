// The check of search.wgsl for patterns that the top word all but decides (prefixes; see
// matcher::reports_candidates): a key at x, BETA * x or BETA^2 * x whose top word may match is
// recorded as a candidate (group NO_MATCH), and the CPU, which checks every hit anyway, works
// out whether it matches. Needs search.wgsl and the matcher from matcher::wgsl_candidates.
//
// With no multiplication by BETA, no fe_to_u256 and no matcher, the kernel is smaller: the UHD
// 770 runs prefixes about a sixth faster this way. Before carrying, fe_beta_top_words gives
// ranges about 2^18 top words wide. For the few that get through, fe_beta_top_words_fine
// narrows these to a few dozen, so only about one key in 2^27 is a false candidate.
//
// All three estimates are bounded for the limbs of fe_sub2_raw. No carry is needed here.
const CHECK_UNCARRIED_X = true;

// One candidate stands for all three keys of x: its power is a set of bits, bit m for
// BETA^m * x. (Recording the three apart, from three places in the code, made the UHD 770
// lose most of the gain under Vulkan.)
fn check(x: Fe, lane: u32, step: u32) {
    let tops = fe_beta_top_words(x);
    let may0 = may_match(fe_top_word(x), 1u);
    let may1 = may_match(tops.x, BETA_TOP_WIDTHS.x);
    let may2 = may_match(tops.y, BETA_TOP_WIDTHS.y);
    if !(may0 | may1 | may2) {
        return;
    }
    let fine = fe_beta_top_words_fine(x);
    let powers = select(0u, 1u, may0)
        | select(0u, 2u, may1 && may_match(fine.x, BETA_TOP_FINE_WIDTHS.x))
        | select(0u, 4u, may2 && may_match(fine.y, BETA_TOP_FINE_WIDTHS.y));
    if powers != 0u && has_lane {
        record_hit(lane, step, powers, NO_MATCH);
    }
}

// check does all its work at once.
fn flush_checks(local_index: u32, now: bool) {}

// Threads without a lane can leave: there are no barriers here.
fn leaves_early(has_lane: bool) -> bool {
    return !has_lane;
}

// Prefix filter from the columns of the square. Recheck every survivor with the original
// reduced square and check_candidates.wgsl, including the CPU confirmation.
fn centre_tops(x: Fe) -> vec2<u32> {
    return vec2(fe_top_word(x), fe_beta_top_words_fine(x).x);
}

fn may_match_slope(a: Fe, centre: vec2<u32>, k: u32) -> bool {
    let correction = centre + table[BATCH + k / 5u][k % 5u].xy;
    let lo = fe_square_tops(a, correction);
    return may_match(lo.x, SQUARE_WIDTHS.x)
        | may_match(lo.y, SQUARE_WIDTHS.y)
        | may_match(lo.z, SQUARE_WIDTHS.z);
}
