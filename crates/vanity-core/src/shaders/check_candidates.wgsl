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

// fe_sub2_raw(sq, p, q) is sq + D - p - q in each limb, without carries.
// Keep the high words and the beta projection of D - p for the whole round.
fn centre_bias(p: Fe) -> vec3<u32> {
    let offset = fe_sub2_raw(Fe(), p, Fe());
    // fe_beta_top_words(a).x is S(a) - 1. Cancel both -1 terms here.
    return vec3(offset[8], offset[9], fe_beta_top_words(offset).x + 2u);
}

// Form only the two high words of x until one of check's three intervals passes.
fn may_match_square(sq: Fe, q: Fe, bias: vec3<u32>, k: u32) -> bool {
    var high: Fe;
    high[8] = sq[8] + bias.x - q[8];
    high[9] = sq[9] + bias.y - q[9];
    let top = fe_top_word(high);
    let correction = table[BATCH + k / 20u][k % 20u / 4u][k % 4u];
    let s = fe_beta_top_words(sq).x + bias.z - correction;
    return may_match(top, 1u)
        | may_match(s - 1u, BETA_TOP_WIDTHS.x)
        | may_match(0u - top - s - BETA_TOP_WIDTHS.y, BETA_TOP_WIDTHS.y);
}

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
