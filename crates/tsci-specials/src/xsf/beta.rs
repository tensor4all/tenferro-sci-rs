//! B(a, b) and ln|B(a, b)| for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/beta.h`.
//! Cephes Math Library, Copyright 1984, 1987 by Stephen L. Moshier.
//!
//! Deviations from upstream (tensor4all/tenferro-sci-rs#318), written from
//! DLMF 5.5.3 and 5.11.1, not ported: where `a + b` or an argument is beyond
//! Γ's range and the arguments are not covered by xsf's asymptotic expansion,
//! xsf's `lgam(a) + (lgam(b) - lgam(a + b))` is kept only where its terms do
//! not cancel; elsewhere positive arguments take [`lbeta_positive`] and
//! negative ones the reflection formula to positive ones
//! ([`lbeta_reflected`]). Arguments whose gamma quotient leaves the range are
//! treated the same way.

use super::consts::{MAXGAM, MAXLOG};
use super::gamma::{gamma, gammasgn, lgam_sgn, rgamma};
use super::sinpi;
use super::two_word::two_sum;

const ASYMP_FACTOR: f64 = 1e6;

/// Asymptotic expansion of ln|B(a, b)| for a > ASYMP_FACTOR max(|b|, 1).
fn lbeta_asymp(a: f64, b: f64) -> (f64, f64) {
    let (mut r, sgn) = lgam_sgn(b);
    r -= b * a.ln();
    // Evaluate the corrections through b/a and (1-b)/a, which do not overflow.
    let t = b / a;
    let u = (1.0 - b) / a;
    r += t * (1.0 - b) / 2.0;
    r += t * u * (1.0 - 2.0 * b) / 12.0;
    r += -t * t * u * (1.0 - b) / 12.0;
    (r, sgn)
}

/// `Some(n)` when `x` is a value of the C++ `static_cast<int>` round trip.
fn as_int(x: f64) -> Option<i32> {
    let i = x as i32;
    (f64::from(i) == x).then_some(i)
}

fn beta_negint(a: i32, b: f64) -> f64 {
    match as_int(b) {
        Some(bi) if 1.0 - f64::from(a) - b > 0.0 => {
            let sgn = if bi % 2 == 0 { 1.0 } else { -1.0 };
            sgn * beta(1.0 - f64::from(a) - b, b)
        }
        _ => f64::INFINITY,
    }
}

fn lbeta_negint(a: i32, b: f64) -> f64 {
    match as_int(b) {
        Some(_) if 1.0 - f64::from(a) - b > 0.0 => lbeta(1.0 - f64::from(a) - b, b),
        _ => f64::INFINITY,
    }
}

/// Shared head of `beta` and `lbeta`: the negative-integer cases.
enum Head {
    Done(f64),
    Go(f64, f64),
}

fn head(a: f64, b: f64, negint: fn(i32, f64) -> f64) -> Head {
    if a <= 0.0 && a == a.floor() {
        return Head::Done(as_int(a).map_or(f64::INFINITY, |ai| negint(ai, b)));
    }
    if b <= 0.0 && b == b.floor() {
        return Head::Done(as_int(b).map_or(f64::INFINITY, |bi| negint(bi, a)));
    }
    if a.abs() < b.abs() {
        Head::Go(b, a)
    } else {
        Head::Go(a, b)
    }
}

/// Finite, and with at least 45 of its 53 bits: at least 2^-1030. Γ(-171.5),
/// 1.9e-310, passes.
fn full(x: f64) -> bool {
    x.is_finite() && x.abs() >= f64::MIN_POSITIVE / 256.0
}

/// Largest rounding error of `a + b`, relative to its distance from a pole of
/// Γ(a + b), that the gamma quotient accepts.
const ROUNDING_LIMIT: f64 = 1e-13;

/// Whether the rounding error of `a + b = sum + error` counts against the
/// distance of `sum` from a pole of Γ.
fn rounds_next_to_pole(sum: f64, error: f64) -> bool {
    sum < 0.0 && error.abs() > ROUNDING_LIMIT * (sum - sum.round()).abs()
}

/// Γ(a) Γ(b) / Γ(a + b) in the order that keeps the product in range, or
/// `None` where a factor or a partial product is infinite, 0 or deep in the
/// subnormal range: then the quotient is infinite, 0 or short of digits
/// although B need not be. Also `None` where the rounding error of `a + b`, over
/// its distance from a pole of Γ, exceeds the accuracy of the quotient: that
/// rounding, not the arguments, would then set the error. A 0 from a pole of
/// Γ(a + b) is kept (B = 0).
fn gamma_ratio(a: f64, b: f64) -> Option<f64> {
    let (sum, error) = two_sum(a, b);
    if rounds_next_to_pole(sum, error) {
        return None;
    }
    let y = rgamma(sum);
    let ga = gamma(a);
    let gb = gamma(b);
    if !full(ga) || !full(gb) {
        return None;
    }
    if y == 0.0 && sum <= 0.0 && sum == sum.floor() {
        return Some((ga * y) * gb);
    }
    if !full(y) {
        return None;
    }
    let (first, second) = if ((ga * y).abs() - 1.0).abs() > ((gb * y).abs() - 1.0).abs() {
        (gb * y, ga)
    } else {
        (ga * y, gb)
    };
    let value = first * second;
    (full(first) && full(value)).then_some(value)
}

/// ln B(a, b) for `a, b > 1e10` (Stirling, DLMF 5.11.1), with the large
/// `a ln a` terms of `lgam(a) + lgam(b) - lgam(a + b)` cancelled beforehand,
/// `-a ln(1 + b/a) - b ln(1 + a/b) + (ln 2 pi + ln(a + b) - ln a - ln b) / 2`.
/// The `1/(12 x)` corrections are below 1e-20 relative.
fn lbeta_huge(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let r = lo / hi; // in (0, 1], so `ln_1p(r)` and `ln_1p(1/r)` do not overflow
    -(hi * r.ln_1p() + lo * (1.0 / r).ln_1p())
        + 0.5 * (core::f64::consts::TAU.ln() + r.ln_1p() - lo.ln())
}

/// xsf's quotient, for infinite and NaN arguments.
fn xsf_ratio(a: f64, b: f64) -> Option<f64> {
    let y = rgamma(a + b);
    let ga = gamma(a);
    let gb = gamma(b);
    if y.is_infinite() {
        return None;
    }
    Some(
        if ((ga * y).abs() - 1.0).abs() > ((gb * y).abs() - 1.0).abs() {
            (gb * y) * ga
        } else {
            (ga * y) * gb
        },
    )
}

/// xsf's sum of logarithms, for infinite and NaN arguments.
fn lgam_sum(a: f64, b: f64) -> (f64, f64) {
    if a > 1e10 && b > 1e10 {
        return (lbeta_huge(a, b), 1.0);
    }
    let (y, s1) = lgam_sgn(a + b);
    let (lb, s2) = lgam_sgn(b);
    let (la, s3) = lgam_sgn(a);
    (la + (lb - y), s1 * s2 * s3)
}

/// From here on Stirling's series with the four terms of [`stirling_tail`] is
/// accurate to `f64`: the next term is below 2e-15 absolute.
const STIRLING_MIN: f64 = 20.0;

/// `S(x)` of ln Γ(x) = (x - 1/2) ln x - x + ln √(2π) + S(x) for `x >= 20`
/// (DLMF 5.11.1).
fn stirling_tail(x: f64) -> f64 {
    let w = 1.0 / (x * x);
    (1.0 / 12.0 + w * (-1.0 / 360.0 + w * (1.0 / 1260.0 - w / 1680.0))) / x
}

/// ln B(a, b) for `a >= b > 0` with `a >= 20` (not both beyond 1e10), without
/// the cancellation of ln Γ(a + b) against ln Γ(a) (DLMF 5.11.1):
///
/// * `b >= 20`: the three Stirling series combined,
///   `(a - 1/2) ln(a/(a+b)) + (b - 1/2) ln(b/(a+b)) - ln(a+b)/2 + ln √(2π)
///   + S(a) + S(b) - S(a+b)`. The first three terms are negative, so nothing
///     cancels;
/// * `b < 20`: `ln Γ(b) - [ln Γ(a+b) - ln Γ(a)]`, the bracket being
///   `(a - 1/2) ln(1 + b/a) - b + b ln(a+b) + S(a+b) - S(a)`. The two parts
///   cancel only next to a zero of ln B, where the error is that of the
///   parts, of the order of the condition number of the arguments.
///
/// `a + b` may overflow: only `ln(a + b) = ln a + ln(1 + b/a)` is used.
fn lbeta_positive(a: f64, b: f64) -> f64 {
    let r = b / a;
    let l1p = r.ln_1p(); // ln((a+b)/a)
    let ln_sum = a.ln() + l1p;
    let s_sum = stirling_tail(a + b); // 0 for an infinite sum
    if b >= STIRLING_MIN {
        -(a - 0.5) * l1p + (b - 0.5) * (r.ln() - l1p) - 0.5 * ln_sum
            + 0.5 * core::f64::consts::TAU.ln()
            + (stirling_tail(a) - s_sum + stirling_tail(b))
    } else {
        let difference = ((a - 0.5) * l1p - b) + b * ln_sum + (s_sum - stirling_tail(a));
        lgam_sgn(b).0 - difference
    }
}

/// `(sin π(a + b), its ln|.|)` from the exact sum: `a + b` rounded would lose
/// the distance from an integer.
fn sinpi_sum(a: f64, b: f64) -> (f64, f64) {
    let (sum, error) = two_sum(a, b);
    let n = sum.round();
    let d = (sum - n) + error;
    let odd = n % 2.0 != 0.0;
    let s = sinpi(d);
    (if odd { -s } else { s }, ln_abs_sine(d, s))
}

/// `ln|sin π(n + d)|` from `s = sin πd`: next to an integer `ln π|d|`, whose
/// product may be subnormal.
fn ln_abs_sine(d: f64, s: f64) -> f64 {
    if d.abs() < 1e-20 {
        d.abs().ln() + core::f64::consts::PI.ln()
    } else {
        s.abs().ln()
    }
}

/// `(sin πx, ln|sin πx|)`.
fn sine(x: f64) -> (f64, f64) {
    let s = sinpi(x);
    (s, ln_abs_sine(x - x.round(), s))
}

/// ln B(x, y) for the positive arguments of [`lbeta_reflected`]: beyond Γ's
/// range the form without cancellation, not xsf's sum, whose error the
/// reflection would add to.
fn lbeta_of_positive(x: f64, y: f64) -> f64 {
    let (x, y) = if x >= y { (x, y) } else { (y, x) };
    let asymptotic = x > ASYMP_FACTOR * y && x > ASYMP_FACTOR;
    if asymptotic || !beyond_gamma(x, y) {
        lbeta(x, y)
    } else if x > 1e10 && y > 1e10 {
        lbeta_huge(x, y)
    } else {
        lbeta_positive(x, y)
    }
}

/// `(ln|B(a, b)|, sign)` for non-integer negative arguments, `|a| >= |b|`,
/// reduced by the reflection formula (DLMF 5.5.3) to B of positive arguments:
///
/// * `a > 0 > b`, `a + b > 0`: `B(a, b) = π / (sin(-πb) a B(1-b, a+b))`, up to
///   sign;
/// * `a < 0 < b`: `B(a, b) = B(b, 1-a-b) sin π(a+b) / sin πa`;
/// * `a, b < 0`: `B(a, b) = π sin π(a+b) / (sin πa sin πb (1-a-b) B(1-a, 1-b))`.
fn lbeta_reflected(a: f64, b: f64) -> (f64, f64) {
    let ln_pi = core::f64::consts::PI.ln();
    if a > 0.0 {
        if a + b == 0.0 {
            // A pole of Γ(a + b): B = 0.
            return (f64::NEG_INFINITY, 1.0);
        }
        let (_, ln_sb) = sine(b);
        return (
            ln_pi - ln_sb - a.ln() - lbeta_of_positive(1.0 - b, a + b),
            gammasgn(b),
        );
    }
    let (sab, ln_sab) = sinpi_sum(a, b);
    if sab == 0.0 {
        return (f64::NEG_INFINITY, 1.0);
    }
    let (sa, ln_sa) = sine(a);
    let sign = sab.signum() * sa.signum();
    if b > 0.0 {
        // 1 - (a + b) from the exact sum: `1 - a` alone rounds from 2^52 on.
        let (sum, error) = two_sum(a, b);
        let c = (1.0 - sum) - error;
        return (lbeta_of_positive(b, c) + (ln_sab - ln_sa), sign);
    }
    let (sb, ln_sb) = sine(b);
    let c = 1.0 - a - b;
    (
        ln_pi + (ln_sab - ln_sa - ln_sb) - c.ln() - lbeta_of_positive(1.0 - a, 1.0 - b),
        sign * sb.signum(),
    )
}

/// How far the terms of [`lgam_sum`] may exceed their sum: their rounding then
/// costs at most about `2 CANCELLATION ε`, below 2e-14.
const CANCELLATION: f64 = 32.0;

/// xsf's `lgam(a) + (lgam(b) - lgam(a + b))` where it keeps its digits: the
/// terms do not cancel, and `a + b` is not rounded next to a pole. `None`
/// elsewhere.
fn lgam_sum_if_accurate(a: f64, b: f64) -> Option<(f64, f64)> {
    let (sum, error) = two_sum(a, b);
    if !sum.is_finite() || rounds_next_to_pole(sum, error) {
        return None;
    }
    let (y, s1) = lgam_sgn(sum);
    let (lb, s2) = lgam_sgn(b);
    let (la, s3) = lgam_sgn(a);
    let value = la + (lb - y);
    let largest = la.abs().max(lb.abs()).max(y.abs());
    (value.is_finite() && largest <= CANCELLATION * value.abs()).then_some((value, s1 * s2 * s3))
}

/// `(ln|B(a, b)|, sign)` for finite `|a| >= |b|` where the gamma quotient is
/// not used.
fn lbeta_signed(a: f64, b: f64) -> (f64, f64) {
    if a > 1e10 && b > 1e10 {
        return (lbeta_huge(a, b), 1.0);
    }
    if let Some(value) = lgam_sum_if_accurate(a, b) {
        value
    } else if a < 0.0 || b < 0.0 {
        lbeta_reflected(a, b)
    } else if a >= STIRLING_MIN {
        (lbeta_positive(a, b), 1.0)
    } else {
        // Both below 20, one of them next to 0: the logarithms are small, or
        // that of the other argument cancels against ln Γ(a + b).
        (lgam_sgn(a).0 + (lgam_sgn(b).0 - lgam_sgn(a + b).0), 1.0)
    }
}

/// Whether Γ(a), Γ(b) or Γ(a + b) is beyond the range of the quotient.
fn beyond_gamma(a: f64, b: f64) -> bool {
    (a + b).abs() > MAXGAM || a.abs() > MAXGAM || b.abs() > MAXGAM
}

/// `sign exp(l)` as xsf forms it: the sign of a zero is kept, which decides
/// that of an infinite `1 / B` in `binom`.
fn signed_exp((l, sign): (f64, f64)) -> f64 {
    if l > MAXLOG {
        return sign * f64::INFINITY;
    }
    sign * l.exp()
}

pub(crate) fn beta(a: f64, b: f64) -> f64 {
    let (a, b) = match head(a, b, beta_negint) {
        Head::Done(v) => return v,
        Head::Go(a, b) => (a, b),
    };
    if a.abs() > ASYMP_FACTOR * b.abs() && a > ASYMP_FACTOR {
        // Avoids the loss of precision in lgam(a + b) - lgam(a).
        let (y, sign) = lbeta_asymp(a, b);
        return sign * y.exp();
    }
    if a.is_finite() && b.is_finite() {
        let quotient = (!beyond_gamma(a, b)).then(|| gamma_ratio(a, b));
        return quotient
            .flatten()
            .unwrap_or_else(|| signed_exp(lbeta_signed(a, b)));
    }
    // An infinite or NaN argument: xsf's values.
    if beyond_gamma(a, b) {
        return signed_exp(lgam_sum(a, b));
    }
    xsf_ratio(a, b).unwrap_or(f64::INFINITY)
}

/// [`beta`] as xsf computes it, to tell where the value here departs from it.
pub(super) fn xsf_beta(a: f64, b: f64) -> f64 {
    let (a, b) = match head(a, b, beta_negint) {
        Head::Done(v) => return v,
        Head::Go(a, b) => (a, b),
    };
    if a.abs() > ASYMP_FACTOR * b.abs() && a > ASYMP_FACTOR {
        let (y, sign) = lbeta_asymp(a, b);
        return sign * y.exp();
    }
    if beyond_gamma(a, b) {
        return signed_exp(lgam_sum(a, b));
    }
    xsf_ratio(a, b).unwrap_or(f64::INFINITY)
}

pub(crate) fn lbeta(a: f64, b: f64) -> f64 {
    let (a, b) = match head(a, b, lbeta_negint) {
        Head::Done(v) => return v,
        Head::Go(a, b) => (a, b),
    };
    if a.abs() > ASYMP_FACTOR * b.abs() && a > ASYMP_FACTOR {
        return lbeta_asymp(a, b).0;
    }
    if a.is_finite() && b.is_finite() {
        let direct = !beyond_gamma(a, b) && b.abs() >= f64::MIN_POSITIVE;
        return match direct.then(|| gamma_ratio(a, b)).flatten() {
            Some(value) => value.abs().ln(),
            None => lbeta_signed(a, b).0,
        };
    }
    if beyond_gamma(a, b) || b.abs() < f64::MIN_POSITIVE {
        return lgam_sum(a, b).0;
    }
    match xsf_ratio(a, b) {
        Some(y) => y.abs().ln(),
        None => f64::INFINITY,
    }
}
