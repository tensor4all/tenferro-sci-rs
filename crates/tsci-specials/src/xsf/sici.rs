//! The sine and cosine integrals Si and Ci for real `x`, for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/sici.h` (`sici`) at commit
//! `31177fd9a458539cf05c04d215341245d0245e53`; xsf's public real overload
//! `sici(double, double&, double&)` of `include/xsf/sici.h` only calls it (the
//! complex overloads of that header are not ported).
//! Cephes Math Library Release 2.1, Copyright 1984, 1987, 1989 by Stephen L.
//! Moshier; C++ translation by SciPy developers (2024).
//!
//! Deviation from upstream: for `|x|` in `[0.5, 0.75]` and `[2, 4]`, about
//! Ci's first two positive zeros 0.6165 and 3.3842, Ci is evaluated as the
//! distance to the zero times a polynomial on each of four and eight pieces,
//! generated independently from DLMF 6.2.13 and 6.13 by `scripts/gen_ci_f64.py`.
//! xsf's `gamma + ln(x) + c` is accurate there in absolute terms only
//! (`docs/upstream-issues.md`).
//!
//! Deviation from upstream: for `|x|` in `(4, 128)` Si and Ci come from polynomials on the
//! half-pieces `[h pi/2, (h + 1) pi/2]`, Ci again with the distance to the zero next to `k pi`
//! factored out; for `|x|` in `[128, 2^53)` Ci is recomputed next to its zeros in phase form.
//! xsf's `f sin x - g cos x` is accurate there in absolute terms only. Both from
//! `scripts/gen_ci_f64.py` (DLMF 6.2, 6.12 and 6.13). Si is xsf's everywhere else.
//!
//! xsf's `x > 1e9` branch computes `si = pi/2 - cos(x)/x`, `ci = sin(x)/x` and
//! then continues into the `x > 4` branch, which overwrites both; this port
//! keeps the behavior (the dead computation is not reproduced), see
//! `docs/upstream-issues.md`.

use super::consts::SCIPY_EULER;
use super::polevl::{p1evl, polevl};
use super::two_word::{fast_two_sum, tw_add, tw_mul, two_prod, TwoWord};

mod ci_coefficients;
mod large_coefficients;

const SICI_SN: [f64; 6] = [
    -8.39167827910303881427E-11,
    4.62591714427012837309E-8,
    -9.75759303843632795789E-6,
    9.76945438170435310816E-4,
    -4.13470316229406538752E-2,
    1.00000000000000000302E0,
];

const SICI_SD: [f64; 6] = [
    2.03269266195951942049E-12,
    1.27997891179943299903E-9,
    4.41827842801218905784E-7,
    9.96412122043875552487E-5,
    1.42085239326149893930E-2,
    9.99999999999999996984E-1,
];

const SICI_CN: [f64; 6] = [
    2.02524002389102268789E-11,
    -1.35249504915790756375E-8,
    3.59325051419993077021E-6,
    -4.74007206873407909465E-4,
    2.89159652607555242092E-2,
    -1.00000000000000000080E0,
];

const SICI_CD: [f64; 6] = [
    4.07746040061880559506E-12,
    3.06780997581887812692E-9,
    1.23210355685883423679E-6,
    3.17442024775032769882E-4,
    5.10028056236446052392E-2,
    4.00000000000000000080E0,
];

const SICI_FN8: [f64; 9] = [
    4.55880873470465315206E-1,
    7.13715274100146711374E-1,
    1.60300158222319456320E-1,
    1.16064229408124407915E-2,
    3.49556442447859055605E-4,
    4.86215430826454749482E-6,
    3.20092790091004902806E-8,
    9.41779576128512936592E-11,
    9.70507110881952024631E-14,
];

const SICI_FD8: [f64; 8] = [
    9.17463611873684053703E-1,
    1.78685545332074536321E-1,
    1.22253594771971293032E-2,
    3.58696481881851580297E-4,
    4.92435064317881464393E-6,
    3.21956939101046018377E-8,
    9.43720590350276732376E-11,
    9.70507110881952025725E-14,
];

const SICI_GN8: [f64; 9] = [
    6.97359953443276214934E-1,
    3.30410979305632063225E-1,
    3.84878767649974295920E-2,
    1.71718239052347903558E-3,
    3.48941165502279436777E-5,
    3.47131167084116673800E-7,
    1.70404452782044526189E-9,
    3.85945925430276600453E-12,
    3.14040098946363334640E-15,
];

const SICI_GD8: [f64; 9] = [
    1.68548898811011640017E0,
    4.87852258695304967486E-1,
    4.67913194259625806320E-2,
    1.90284426674399523638E-3,
    3.68475504442561108162E-5,
    3.57043223443740838771E-7,
    1.72693748966316146736E-9,
    3.87830166023954706752E-12,
    3.14040098946363335242E-15,
];

/// `(Si(x), Ci(x))`; for `x < 0` the second value is the real part `Ci(|x|)`.
pub(crate) fn sici(x: f64) -> (f64, f64) {
    use core::f64::consts::FRAC_PI_2;

    let (sign, x) = if x < 0.0 { (true, -x) } else { (false, x) };

    if x == 0.0 {
        return (0.0, f64::NEG_INFINITY);
    }

    if x > 1.0e9 && x.is_infinite() {
        return if sign {
            (-FRAC_PI_2, f64::NAN)
        } else {
            (FRAC_PI_2, 0.0)
        };
    }

    if x > 4.0 {
        if x < 128.0 {
            return sici_half_pieces(x, sign);
        }
        return sici_cephes_large(x, sign);
    }

    let z = x * x;
    // Nonnegative binary64 values are ordered by their bits, so one unsigned
    // comparison tests x in [2, 4], one x in [0.5, 0.75].
    const SECOND_START: u64 = 2.0_f64.to_bits();
    const SECOND_WIDTH: u64 = 4.0_f64.to_bits() - SECOND_START;
    const FIRST_START: u64 = 0.5_f64.to_bits();
    const FIRST_WIDTH: u64 = 0.75_f64.to_bits() - FIRST_START;
    if x.to_bits().wrapping_sub(SECOND_START) <= SECOND_WIDTH {
        use ci_coefficients::{NEAR_SECOND_ZERO, SECOND_ZERO_HI, SECOND_ZERO_LO};
        let zero = (SECOND_ZERO_HI, SECOND_ZERO_LO);
        return sici_near_ci_zero(x, z, sign, zero, 2.0, &NEAR_SECOND_ZERO);
    }
    if x.to_bits().wrapping_sub(FIRST_START) <= FIRST_WIDTH {
        use ci_coefficients::{FIRST_ZERO_HI, FIRST_ZERO_LO, NEAR_FIRST_ZERO};
        let zero = (FIRST_ZERO_HI, FIRST_ZERO_LO);
        return sici_near_ci_zero(x, z, sign, zero, 0.5, &NEAR_FIRST_ZERO);
    }
    // The Si and Ci rational functions stay in one block, where the compiler
    // pairs their polynomial evaluations.
    let mut s = x * polevl(z, &SICI_SN) / polevl(z, &SICI_SD);
    let c = z * polevl(z, &SICI_CN) / polevl(z, &SICI_CD);

    if sign {
        s = -s;
    }
    // real part if x < 0
    (s, SCIPY_EULER + x.ln() + c)
}

/// `sici` for `|x|` in `[0.5, 0.75]` or `[2, 4]`, about the first or the second
/// positive zero `zero.0 + zero.1` of Ci. The interval starts at the power of
/// two `start` and is cut into pieces of width `start / 8`, one row of `pieces`
/// each.
///
/// `ln(x) + γ + correction` cancels to a few ULP of absolute error near a zero,
/// which flips the sign of the result next to it; the local approximation
/// factors out the distance to the zero instead. It stays out of line so that
/// the common path compiles to the same paired evaluation as before.
#[inline(never)]
fn sici_near_ci_zero<const N: usize, const M: usize>(
    x: f64,
    z: f64,
    sign: bool,
    zero: (f64, f64),
    start: f64,
    pieces: &[[f64; N]; M],
) -> (f64, f64) {
    let s = x * polevl(z, &SICI_SN) / polevl(z, &SICI_SD);
    // The subtraction of zero.0 is exact for x in [zero.0 / 2, 2 zero.0]
    // (Sterbenz), which contains both intervals: [0.31, 1.23] and [1.69, 6.77].
    let d = (x - zero.0) - zero.1;
    // In the binade of start, the three leading bits of the fraction number the
    // pieces, and setting the next bit gives the midpoint m; the upper end of
    // the interval belongs to the last piece. Integer operations keep this off
    // the path to the polynomial; t = x - m is exact (Sterbenz).
    const PIECE: u32 = f64::MANTISSA_DIGITS - 1 - 3;
    let first = start.to_bits();
    let k = ((x.to_bits() - first) >> PIECE).min(M as u64 - 1);
    let middle = f64::from_bits(first + (k << PIECE) + (1 << (PIECE - 1)));
    let t = x - middle;
    let c = d * even_odd(t, &pieces[k as usize]);
    (if sign { -s } else { s }, c)
}

/// The polynomial with the descending coefficients `coef`, as `E(u^2) + u O(u^2)`:
/// two Horner chains of half the length that run in parallel (`u` is at most
/// half a piece and the terms decrease, so the two parts do not cancel).
fn even_odd<const N: usize>(u: f64, coef: &[f64; N]) -> f64 {
    let v = u * u;
    // a holds the powers of the parity of N - 1, b the others.
    let (mut a, mut b) = (coef[0], coef[1]);
    let (pairs, rest) = coef[2..].as_chunks::<2>();
    for &[p, q] in pairs {
        a = a * v + p;
        b = b * v + q;
    }
    match rest {
        [c] => (a * v + c) + u * b,
        _ => b + u * a,
    }
}

/// `sici` for `|x| >= 128`: xsf's auxiliary functions, with the phase form next to a zero of Ci.
#[inline(never)]
fn sici_cephes_large(x: f64, sign: bool) -> (f64, f64) {
    use core::f64::consts::FRAC_PI_2;
    // The auxiliary functions are:
    //
    // *si = *si - M_PI_2;
    // c = cos(x);
    // s = sin(x);
    //
    // t = *ci * s - *si * c;
    // a = *ci * c + *si * s;
    //
    // *si = t;
    // *ci = -a;
    let z = 1.0 / (x * x);
    // xsf's rational functions for 4 < x < 8 (FN4, GN4) are not reached any more.
    let f = polevl(z, &SICI_FN8) / (x * p1evl(z, &SICI_FD8));
    let g = z * polevl(z, &SICI_GN8) / p1evl(z, &SICI_GD8);
    let s = x.sin();
    let c = x.cos();
    let si = FRAC_PI_2 - f * c - g * s;
    let si = if sign { -si } else { si };
    let ci = f * s - g * c;
    // Next to a zero f sin x and g cos x are both about g and cancel: their
    // roundings and those of f and g cost a few g / |ci| ULP of ci. Below 2^53 the
    // phase form takes over there; above, g < 2^-106 (see `ci_near_zero`).
    if x < 9_007_199_254_740_992.0 && ci.abs() < 4.0 * g {
        return (si, ci_near_zero(x, f, g));
    }
    (si, ci)
}

/// `sici` for `|x|` in `(4, 128)`: on the half-piece `[h pi/2, (h + 1) pi/2]` with midpoint
/// `m`, `Si = P(x - m)` and `Ci = (x - r) Q(x - m)`, `r` the zero of Ci next to `k pi`,
/// `k = (h + 1) / 2`, held as two words. Each half-piece holds one zero or none, so `Q`
/// does not vanish on it.
#[inline(never)]
fn sici_half_pieces(x: f64, sign: bool) -> (f64, f64) {
    use core::f64::consts::FRAC_2_PI;
    use large_coefficients::{CI_PIECES, MIDDLES, SI_PIECES, ZEROS};
    // h is 2..=81. An input within a rounding of an edge may land in the neighbouring
    // half-piece; the interpolants extend 2^-30 beyond their edges.
    let h = (x * FRAC_2_PI) as usize;
    let i = h - 2;
    // Both subtractions are exact (Sterbenz): x lies within a factor 2 of m and of r.
    let t = x - MIDDLES[i];
    let (hi, lo) = ZEROS[h.div_ceil(2) - 1];
    let d = (x - hi) - lo;
    let si = even_odd(t, &SI_PIECES[i]);
    let ci = d * even_odd(t, &CI_PIECES[i]);
    (if sign { -si } else { si }, ci)
}

/// Ci for `x` in `[128, 2^53)` next to a zero, `|ci| < 4 g`, given xsf's `f` and `g`.
///
/// `f + i g = R e^(i theta)` gives `Ci = f sin x - g cos x = R sin(x - theta)`
/// (DLMF 6.2.20) `= (-1)^n R sin(u)` with `u = (x - n pi) - theta` and `n` the nearest
/// integer to `x / pi`. `x - n pi` is carried in two words and `theta` accurately enough for
/// `u`, so the cancellation that `f sin x - g cos x` suffers happens exactly; `sin u` and `R`
/// are then relatively accurate.
///
/// `theta` is the series of `arg(f + i g)` in `t = 1/x` from DLMF 6.12.3 and 6.12.4,
/// `t (1 + a_1 t^2 + a_2 t^4 + ...)`. The first estimate keeps `t` in two words and the rest,
/// through `a_10`, in binary64: within `2^-62 theta`, enough unless `|u| < 2^-6 theta`. There
/// [`theta_two_words`] takes over (about one call in 250 here).
#[inline(never)]
fn ci_near_zero(x: f64, f: f64, g: f64) -> f64 {
    use core::f64::consts::{FRAC_1_PI, PI};
    use large_coefficients::{PI_LO, PI_MID, THETA_HEAD, THETA_TAIL};
    let n = (x * FRAC_1_PI).round();
    // x - n pi: n PI exactly as a product of two words; x - its high word is exact
    // (Sterbenz, n >= 41).
    let (p, e) = two_prod(n, PI);
    let v = tw_add((x - p, 0.0), (-e, 0.0));
    let (p, e) = two_prod(n, PI_MID);
    let v = tw_add(v, (-p, -e));
    let v = tw_add(v, (-n * PI_LO, 0.0));
    // t = 1/x in two words: x t_hi = 1 - r exactly, t_lo = r / x.
    let t_hi = 1.0 / x;
    let (p, e) = two_prod(x, t_hi);
    let t = (t_hi, ((1.0 - p) - e) / x);
    // a_1 + a_2 w + ... + a_10 w^9, w = t^2, by Estrin's scheme; the terms fall by 2^-7 or
    // more each at x = 128, so there is no cancellation.
    let a = |m: usize| {
        if m < 7 {
            THETA_HEAD[m].0
        } else {
            THETA_TAIL[m - 7]
        }
    };
    let w = t_hi * t_hi;
    let w2 = w * w;
    let w4 = w2 * w2;
    let q0 = (a(1) + a(2) * w) + (a(3) + a(4) * w) * w2;
    let q1 = (a(5) + a(6) * w) + (a(7) + a(8) * w) * w2;
    let q2 = a(9) + a(10) * w;
    let series = q0 + w4 * (q1 + w4 * q2);
    let theta = fast_two_sum(t.0, t.1 + t_hi * w * series);
    let mut u = tw_add(v, (-theta.0, -theta.1));
    if u.0.abs() < t_hi * 0.015_625 {
        let theta = theta_two_words(t);
        u = tw_add(v, (-theta.0, -theta.1));
    }
    // |u| < 0.04 here (|sin u| < 4 g / R < 4 / x); the series of sin u through u^9 is then
    // within 2^-60 of it, and sin(u_hi + u_lo) = sin(u_hi) + u_lo to the same order.
    const S3: f64 = -1.0 / 6.0;
    const S5: f64 = 1.0 / 120.0;
    const S7: f64 = -1.0 / 5040.0;
    const S9: f64 = 1.0 / 362_880.0;
    let u2 = u.0 * u.0;
    let sin_u = u.0 + (u.1 + u.0 * u2 * (S3 + u2 * (S5 + u2 * (S7 + u2 * S9))));
    let y = (f * f + g * g).sqrt() * sin_u;
    // n < 2^52, so its parity is that of the integer conversion.
    if (n as u64) & 1 == 1 {
        -y
    } else {
        y
    }
}

/// `theta` of [`ci_near_zero`] from `t = 1/x` (two words) to `2^-105` of itself: 20 terms,
/// the first seven in two words. At `x = 128` the next term is `2^-112 theta`; against Arb
/// the result is within `2^-105 theta` (tenferro-sci-benchmark, 2026-12-02). Next to a zero
/// `r`, `|u| >= |x - r| / 2`, so this error adds at most `2 / (x^2 d)` ULP when `x` is `d`
/// ULP of `x` from `r`.
#[cold]
fn theta_two_words(t: TwoWord) -> TwoWord {
    use large_coefficients::{THETA_HEAD, THETA_TAIL};
    let t2 = tw_mul(t, t);
    let mut tail = 0.0;
    for &a in THETA_TAIL.iter().rev() {
        tail = tail * t2.0 + a;
    }
    let mut sum = (tail, 0.0);
    for &a in THETA_HEAD.iter().rev() {
        sum = tw_add(tw_mul(sum, t2), a);
    }
    tw_mul(sum, t)
}
