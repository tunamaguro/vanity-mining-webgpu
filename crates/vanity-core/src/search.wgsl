// Vanity search for Nostr public keys on secp256k1.
//
// Every invocation owns one affine point P (its "center") and, per iteration,
// examines the x coordinates of P + j*G for j in [-BATCH, BATCH] using one
// shared field inversion (Montgomery batch inversion). The GLV endomorphism
// (x, y) -> (beta*x, y) == lambda*(x, y) gives two more x coordinates per point
// for one multiplication each. Afterwards P advances by (2*BATCH+1)*G.
//
// Field elements are 8 little-endian u32 limbs, always fully reduced mod p.

const BATCH: u32 = __BATCH__u;
const MAX_RESULTS: u32 = __MAX_RESULTS__u;

alias Fe = array<u32, 8>;

// Params layout (u32 words); keep in sync with gpu.rs.
const P_THREADS: u32 = 0u;
const P_ITERS: u32 = 1u;
const P_FORMAT: u32 = 2u;      // 0 = npub, 1 = hex
const P_NEED_FULL: u32 = 3u;   // build the whole string (checksum) before matching
const P_CHK_INIT: u32 = 4u;    // bech32 checksum state after the HRP
const P_PREFIX_LEN: u32 = 5u;
const P_SUFFIX_LEN: u32 = 6u;
const P_CONTAINS_LEN: u32 = 7u;
const P_PREFIX: u32 = 8u;
const P_SUFFIX: u32 = 72u;
const P_CONTAINS: u32 = 136u;

struct Results {
    count: atomic<u32>,
    // MAX_RESULTS entries of (thread, iteration, offset (i32), endomorphism)
    entries: array<u32>,
}

@group(0) @binding(0) var<storage, read_write> state: array<u32>;
// Params (words 0..TABLE_BASE) followed by the point table. One buffer so the
// shader stays within 4 storage buffers (the downlevel / mobile limit).
@group(0) @binding(2) var<storage, read> params: array<u32>;
const TABLE_BASE: u32 = 200u;
@group(0) @binding(3) var<storage, read_write> results: Results;

// Batch-inversion prefix products. By default they live in a per-invocation
// array; in "low memory" mode they go to a storage buffer instead, which
// keeps register / private memory use small on mobile GPUs.
//@private
var<private> acc_priv: array<Fe, BATCH + 1u>;
fn acc_set(thread: u32, j: u32, v: Fe) { acc_priv[j] = v; }
fn acc_get(thread: u32, j: u32) -> Fe { return acc_priv[j]; }
//@end
//@storage
@group(0) @binding(1) var<storage, read_write> scratch: array<u32>;
fn acc_set(thread: u32, j: u32, v_in: Fe) {
    var v = v_in;
    let base = (j * params[P_THREADS] + thread) * 8u;
    for (var i = 0u; i < 8u; i++) { scratch[base + i] = v[i]; }
}
fn acc_get(thread: u32, j: u32) -> Fe {
    var r: Fe;
    let base = (j * params[P_THREADS] + thread) * 8u;
    for (var i = 0u; i < 8u; i++) { r[i] = scratch[base + i]; }
    return r;
}
//@end

const FE_P: Fe = Fe(0xFFFFFC2Fu, 0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu,
                    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
const FE_ONE: Fe = Fe(1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
// beta: cube root of unity mod p; (beta*x, y) == lambda*(x, y).
const FE_BETA: Fe = Fe(0x719501EEu, 0xC1396C28u, 0x12F58995u, 0x9CF04975u,
                       0xAC3434E9u, 0x6E64479Eu, 0x657C0710u, 0x7AE96A2Bu);

// ---------------------------------------------------------------------------
// 256-bit field arithmetic mod p = 2^256 - 2^32 - 977
// ---------------------------------------------------------------------------

// Full 32x32 -> 64 bit product as (lo, hi).
fn mul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = p01 + p10;
    let mid_carry = select(0u, 0x10000u, mid < p01);
    let lo = p00 + (mid << 16u);
    let c = select(0u, 1u, lo < p00);
    let hi = p11 + (mid >> 16u) + mid_carry + c;
    return vec2<u32>(lo, hi);
}

fn fe_ge_p(a: ptr<function, Fe>) -> bool {
    for (var i = 7u; i >= 2u; i--) {
        if ((*a)[i] != 0xFFFFFFFFu) { return false; }
    }
    if ((*a)[1] != 0xFFFFFFFEu) { return (*a)[1] > 0xFFFFFFFEu; }
    return (*a)[0] >= 0xFFFFFC2Fu;
}

// a += 2^32 + 977 (mod 2^256). Used to fold a carry out of bit 256 and to
// subtract p (a - p == a + C - 2^256).
fn fe_add_c(a: ptr<function, Fe>) {
    var s = (*a)[0] + 977u;
    var c = select(0u, 1u, s < 977u);
    (*a)[0] = s;
    s = (*a)[1] + 1u;
    var c2 = select(0u, 1u, s < 1u);
    s += c;
    c2 += select(0u, 1u, s < c);
    (*a)[1] = s;
    c = c2;
    for (var i = 2u; i < 8u; i++) {
        s = (*a)[i] + c;
        c = select(0u, 1u, s < c);
        (*a)[i] = s;
    }
}

fn fe_normalize(a: ptr<function, Fe>) {
    if (fe_ge_p(a)) { fe_add_c(a); }
}

fn fe_add(a_in: Fe, b_in: Fe) -> Fe {
    var a = a_in;
    var b = b_in;
    var r: Fe;
    var c = 0u;
    for (var i = 0u; i < 8u; i++) {
        var s = a[i] + b[i];
        var c2 = select(0u, 1u, s < a[i]);
        s += c;
        c2 += select(0u, 1u, s < c);
        r[i] = s;
        c = c2;
    }
    if (c != 0u) { fe_add_c(&r); }
    fe_normalize(&r);
    return r;
}

fn fe_sub(a_in: Fe, b_in: Fe) -> Fe {
    var a = a_in;
    var b = b_in;
    var r: Fe;
    var borrow = 0u;
    for (var i = 0u; i < 8u; i++) {
        let d = a[i] - b[i];
        var b2 = select(0u, 1u, a[i] < b[i]);
        b2 += select(0u, 1u, d < borrow);
        r[i] = d - borrow;
        borrow = b2;
    }
    if (borrow != 0u) {
        // r += p (mod 2^256)
        var p = FE_P;
        var c = 0u;
        for (var i = 0u; i < 8u; i++) {
            var s = r[i] + p[i];
            var c2 = select(0u, 1u, s < p[i]);
            s += c;
            c2 += select(0u, 1u, s < c);
            r[i] = s;
            c = c2;
        }
    }
    return r;
}

// Reduce a 512-bit product: lo + hi*2^256 == lo + hi*(2^32 + 977).
fn fe_reduce(r: ptr<function, array<u32, 16>>) -> Fe {
    var out: Fe;
    var carry = 0u;
    var prev_hi = 0u;
    var prev_h = 0u;
    for (var i = 0u; i < 8u; i++) {
        let h = (*r)[8u + i];
        let p = mul32(h, 977u);
        var s = (*r)[i];
        var c = 0u;
        s += carry;   c += select(0u, 1u, s < carry);
        s += p.x;     c += select(0u, 1u, s < p.x);
        s += prev_hi; c += select(0u, 1u, s < prev_hi);
        s += prev_h;  c += select(0u, 1u, s < prev_h);
        out[i] = s;
        carry = c;
        prev_hi = p.y;
        prev_h = h;
    }
    // Remaining top value T = prev_h + prev_hi + carry (< 2^33) as (t0, t1).
    var t0 = prev_h + prev_hi;
    var t1 = select(0u, 1u, t0 < prev_hi);
    t0 += carry;
    t1 += select(0u, 1u, t0 < carry);
    // Add T*977 + T*2^32.
    let q = mul32(t0, 977u);
    let a0 = q.x;
    var a1 = q.y + t1 * 977u;
    var a2 = t1;
    a1 += t0;
    a2 += select(0u, 1u, a1 < t0);

    var s = out[0] + a0;
    var c = select(0u, 1u, s < a0);
    out[0] = s;
    s = out[1] + a1;
    var c2 = select(0u, 1u, s < a1);
    s += c;
    c2 += select(0u, 1u, s < c);
    out[1] = s;
    s = out[2] + a2;
    c = c2;
    c2 = select(0u, 1u, s < a2);
    s += c;
    c2 += select(0u, 1u, s < c);
    out[2] = s;
    c = c2;
    for (var i = 3u; i < 8u; i++) {
        s = out[i] + c;
        c = select(0u, 1u, s < c);
        out[i] = s;
    }
    if (c != 0u) { fe_add_c(&out); }
    fe_normalize(&out);
    return out;
}

fn fe_mul(a_in: Fe, b_in: Fe) -> Fe {
    var a = a_in;
    var b = b_in;
    var r: array<u32, 16>;
    var c0 = 0u;
    var c1 = 0u;
    var c2 = 0u;
    for (var k = 0u; k < 15u; k++) {
        let lo_i = select(0u, k - 7u, k > 7u);
        let hi_i = min(k, 7u);
        for (var i = lo_i; i <= hi_i; i++) {
            let p = mul32(a[i], b[k - i]);
            c0 += p.x;
            let h = p.y + select(0u, 1u, c0 < p.x);
            c1 += h;
            c2 += select(0u, 1u, c1 < h);
        }
        r[k] = c0;
        c0 = c1;
        c1 = c2;
        c2 = 0u;
    }
    r[15] = c0;
    return fe_reduce(&r);
}

fn fe_sqr(a: Fe) -> Fe {
    return fe_mul(a, a);
}

fn fe_sqrn(a: Fe, n: u32) -> Fe {
    var r = a;
    for (var i = 0u; i < n; i++) { r = fe_sqr(r); }
    return r;
}

// a^(p-2) with the addition chain from libsecp256k1.
fn fe_inv(a: Fe) -> Fe {
    let x2 = fe_mul(fe_sqr(a), a);
    let x3 = fe_mul(fe_sqr(x2), a);
    let x6 = fe_mul(fe_sqrn(x3, 3u), x3);
    let x9 = fe_mul(fe_sqrn(x6, 3u), x3);
    let x11 = fe_mul(fe_sqrn(x9, 2u), x2);
    let x22 = fe_mul(fe_sqrn(x11, 11u), x11);
    let x44 = fe_mul(fe_sqrn(x22, 22u), x22);
    let x88 = fe_mul(fe_sqrn(x44, 44u), x44);
    let x176 = fe_mul(fe_sqrn(x88, 88u), x88);
    let x220 = fe_mul(fe_sqrn(x176, 44u), x44);
    let x223 = fe_mul(fe_sqrn(x220, 3u), x3);
    var t = fe_mul(fe_sqrn(x223, 23u), x22);
    t = fe_mul(fe_sqrn(t, 5u), a);
    t = fe_mul(fe_sqrn(t, 3u), x2);
    return fe_mul(fe_sqrn(t, 2u), a);
}

// ---------------------------------------------------------------------------
// Pattern matching on the npub / hex string of x
// ---------------------------------------------------------------------------

// `n` (<= 5) bits of x starting at bit `start` counted from the most
// significant bit; bits past 256 read as zero (bech32 padding).
fn get_bits(x: ptr<function, Fe>, start: u32, n: u32) -> u32 {
    var take = n;
    var pad = 0u;
    if (start + n > 256u) {
        take = 256u - start;
        pad = start + n - 256u;
    }
    let lsb = 256u - start - take;
    let limb = lsb / 32u;
    let off = lsb % 32u;
    var v = (*x)[limb] >> off;
    if (off + take > 32u && limb < 7u) {
        v |= (*x)[limb + 1u] << (32u - off);
    }
    v &= (1u << take) - 1u;
    return v << pad;
}

fn char_at(x: ptr<function, Fe>, i: u32, format: u32) -> u32 {
    if (format == 0u) { return get_bits(x, i * 5u, 5u); }
    return get_bits(x, i * 4u, 4u);
}

fn polymod_step(chk: u32, v: u32) -> u32 {
    let top = chk >> 25u;
    var c = ((chk & 0x1FFFFFFu) << 5u) ^ v;
    if ((top & 1u) != 0u) { c ^= 0x3B6A57B2u; }
    if ((top & 2u) != 0u) { c ^= 0x26508E6Du; }
    if ((top & 4u) != 0u) { c ^= 0x1EA119FAu; }
    if ((top & 8u) != 0u) { c ^= 0x3D4233DDu; }
    if ((top & 16u) != 0u) { c ^= 0x2A1462B3u; }
    return c;
}

fn matches(x_in: Fe) -> bool {
    var x = x_in;
    let format = params[P_FORMAT];
    let data_len = select(52u, 64u, format == 1u);
    let total_len = select(58u, 64u, format == 1u);
    let prefix_len = params[P_PREFIX_LEN];

    // Fast path: compare the prefix straight from the key bits.
    let quick = min(prefix_len, data_len);
    for (var i = 0u; i < quick; i++) {
        if (char_at(&x, i, format) != params[P_PREFIX + i]) { return false; }
    }
    if (params[P_NEED_FULL] == 0u) { return true; }

    // The checksum (npub only) is the one part not readable from x directly.
    // Characters are recomputed on demand instead of being kept in a local
    // array: large private arrays are what some mobile GPU compilers choke on.
    var chk = 0u;
    if (format == 0u) {
        chk = params[P_CHK_INIT];
        for (var i = 0u; i < data_len; i++) {
            chk = polymod_step(chk, char_at(&x, i, format));
        }
        for (var i = 0u; i < 6u; i++) { chk = polymod_step(chk, 0u); }
        chk ^= 1u;
    }

    for (var i = quick; i < prefix_len; i++) {
        if (full_char(&x, i, format, data_len, chk) != params[P_PREFIX + i]) { return false; }
    }
    let suffix_len = params[P_SUFFIX_LEN];
    for (var i = 0u; i < suffix_len; i++) {
        let c = full_char(&x, total_len - suffix_len + i, format, data_len, chk);
        if (c != params[P_SUFFIX + i]) { return false; }
    }
    let contains_len = params[P_CONTAINS_LEN];
    if (contains_len == 0u) { return true; }
    for (var start = 0u; start + contains_len <= total_len; start++) {
        var ok = true;
        for (var i = 0u; i < contains_len; i++) {
            if (full_char(&x, start + i, format, data_len, chk) != params[P_CONTAINS + i]) {
                ok = false;
                break;
            }
        }
        if (ok) { return true; }
    }
    return false;
}

// Character `i` of the whole string: key bits, then (npub) the checksum.
fn full_char(x: ptr<function, Fe>, i: u32, format: u32, data_len: u32, chk: u32) -> u32 {
    if (i < data_len) { return char_at(x, i, format); }
    return (chk >> (5u * (5u - (i - data_len)))) & 31u;
}

fn record(thread: u32, iter: u32, offset: i32, endo: u32) {
    let idx = atomicAdd(&results.count, 1u);
    if (idx < MAX_RESULTS) {
        results.entries[idx * 4u] = thread;
        results.entries[idx * 4u + 1u] = iter;
        results.entries[idx * 4u + 2u] = bitcast<u32>(offset);
        results.entries[idx * 4u + 3u] = endo;
    }
}

// Check x, beta*x and beta^2*x.
fn check_x(x: Fe, thread: u32, iter: u32, offset: i32) {
    if (matches(x)) { record(thread, iter, offset, 0u); }
    let x1 = fe_mul(x, FE_BETA);
    if (matches(x1)) { record(thread, iter, offset, 1u); }
    let x2 = fe_mul(x1, FE_BETA);
    if (matches(x2)) { record(thread, iter, offset, 2u); }
}

fn load_fe(buf_index: u32) -> Fe {
    var r: Fe;
    for (var i = 0u; i < 8u; i++) { r[i] = state[buf_index + i]; }
    return r;
}

fn table_fe(index: u32) -> Fe {
    var r: Fe;
    for (var i = 0u; i < 8u; i++) { r[i] = params[TABLE_BASE + index + i]; }
    return r;
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn search(@builtin(global_invocation_id) gid: vec3<u32>) {
    let thread = gid.x;
    if (thread >= params[P_THREADS]) { return; }
    let base = thread * 16u;
    var px = load_fe(base);
    var py = load_fe(base + 8u);

    // acc[j] = prod_{k<=j} (G_k.x - P.x); table entry j < BATCH is (j+1)*G,
    // entry BATCH is (2*BATCH+1)*G used to move to the next center.
    let iters = params[P_ITERS];
    for (var it = 0u; it < iters; it++) {
        check_x(px, thread, it, 0);

        var run = FE_ONE;
        for (var j = 0u; j <= BATCH; j++) {
            run = fe_mul(run, fe_sub(table_fe(j * 16u), px));
            acc_set(thread, j, run);
        }
        var inv = fe_inv(run);

        var nx: Fe;
        var ny: Fe;
        for (var jj = 0u; jj <= BATCH; jj++) {
            let j = BATCH - jj;
            let gx = table_fe(j * 16u);
            let gy = table_fe(j * 16u + 8u);
            let dx = fe_sub(gx, px);
            var inv_j = inv;
            if (j > 0u) {
                inv_j = fe_mul(inv, acc_get(thread, j - 1u));
                inv = fe_mul(inv, dx);
            }
            let sum_x = fe_add(px, gx);
            if (j == BATCH) {
                let lam = fe_mul(fe_sub(gy, py), inv_j);
                nx = fe_sub(fe_sqr(lam), sum_x);
                ny = fe_sub(fe_mul(lam, fe_sub(px, nx)), py);
            } else {
                let k = i32(j + 1u);
                let lam_p = fe_mul(fe_sub(gy, py), inv_j);
                check_x(fe_sub(fe_sqr(lam_p), sum_x), thread, it, k);
                // P - kG: slope (-gy - py)/dx; only its square matters.
                let lam_m = fe_mul(fe_add(gy, py), inv_j);
                check_x(fe_sub(fe_sqr(lam_m), sum_x), thread, it, -k);
            }
        }
        px = nx;
        py = ny;
    }

    for (var i = 0u; i < 8u; i++) {
        state[base + i] = px[i];
        state[base + 8u + i] = py[i];
    }
}

// ---------------------------------------------------------------------------
// Diagnostics: run one building block at a time so a driver crash can be
// pinned to it. Inputs/outputs live in `state`: [0] = mode, [8..16) = a,
// [16..24) = b, results from [24].
// ---------------------------------------------------------------------------

fn diag_store(at: u32, v_in: Fe) {
    var v = v_in;
    for (var i = 0u; i < 8u; i++) { state[at + i] = v[i]; }
}

@compute @workgroup_size(1)
fn diag() {
    let mode = state[0];
    let a = load_fe(8u);
    let b = load_fe(16u);
    switch mode {
        case 0u: {
            state[24] = 0x12345678u;
        }
        case 1u: {
            let r = mul32(a[0], b[0]);
            state[24] = r.x;
            state[25] = r.y;
        }
        case 2u: {
            diag_store(24u, fe_add(a, b));
            diag_store(32u, fe_sub(a, b));
        }
        case 3u: {
            diag_store(24u, fe_mul(a, b));
        }
        case 4u: {
            diag_store(24u, fe_inv(a));
        }
        case 5u: {
            // All 58 npub characters of a (data + checksum).
            var x = a;
            var chk = params[P_CHK_INIT];
            for (var i = 0u; i < 52u; i++) { chk = polymod_step(chk, char_at(&x, i, 0u)); }
            for (var i = 0u; i < 6u; i++) { chk = polymod_step(chk, 0u); }
            chk ^= 1u;
            for (var i = 0u; i < 58u; i++) { state[24u + i] = full_char(&x, i, 0u, 52u, chk); }
        }
        case 6u: {
            state[24] = select(0u, 1u, matches(a));
            record(1u, 2u, -3, 2u);
        }
        default: {}
    }
}
