// Prefix filter for batch 64. Recheck every survivor with the original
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
