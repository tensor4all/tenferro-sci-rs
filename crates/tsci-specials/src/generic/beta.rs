//! B(a, b) and ln|B(a, b)|, precision-adaptive.
//!
//! Written from DLMF 5.12.1 (B = Γ(a)Γ(b)/Γ(a+b)). The handling of negative
//! integer arguments follows xsf's `beta` / `lbeta` (`beta_negint`), so that
//! both strategies agree at SciPy's special values. For large arguments,
//! ln Γ(a+b) - ln Γ(a) is evaluated from the Stirling series directly to
//! avoid the cancellation of two large logarithms.

use super::gamma::{
    exp_neg, gamma, gammasgn, lbeta_large, lgamma, lgamma_diff_large, ln_abs_sinpi, rgamma,
    STIRLING_MIN,
};
use super::tables::EULER_GAMMA;
use super::{add, div, ldexp, ln, mul, sinpi};
use crate::real::{c, k, Real};

/// Γ arguments up to here are evaluated directly.
pub(super) const DIRECT_MAX: f64 = 170.0;

/// `Some(n)` when `x` is an integer that fits in `i32`.
fn as_int<T: Real>(x: T) -> Option<i32> {
    let f = x.approx_f64();
    let i = f as i32;
    (x == x.floor() && f64::from(i) == f).then_some(i)
}

enum Head<T> {
    Done(T),
    Go(T, T),
}

/// The negative-integer cases shared by `beta` and `lbeta`, then |a| >= |b|.
fn head<T: Real>(a: T, b: T, negint: fn(i32, T) -> T) -> Head<T> {
    if a <= T::zero() && a == a.floor() {
        return Head::Done(as_int(a).map_or(T::infinity(), |ai| negint(ai, b)));
    }
    if b <= T::zero() && b == b.floor() {
        return Head::Done(as_int(b).map_or(T::infinity(), |bi| negint(bi, a)));
    }
    if a.abs() < b.abs() {
        Head::Go(b, a)
    } else {
        Head::Go(a, b)
    }
}

fn beta_negint<T: Real>(a: i32, b: T) -> T {
    match as_int(b) {
        Some(bi) if T::one() - k::<T>(f64::from(a)) - b > T::zero() => {
            let sgn = if bi % 2 == 0 { T::one() } else { -T::one() };
            mul(sgn, beta(T::one() - k::<T>(f64::from(a)) - b, b))
        }
        _ => T::infinity(),
    }
}

fn lbeta_negint<T: Real>(a: i32, b: T) -> T {
    match as_int(b) {
        Some(_) if T::one() - k::<T>(f64::from(a)) - b > T::zero() => {
            lbeta(T::one() - k::<T>(f64::from(a)) - b, b)
        }
        _ => T::infinity(),
    }
}

/// `(ln|B(a, b)|, sign)` for |a| >= |b| outside the direct range.
fn lbeta_signed<T: Real>(a: T, b: T) -> (T, T) {
    if a >= k(STIRLING_MIN) && b >= k(STIRLING_MIN) {
        // Both large (a >= b): no cancellation, and a + b may overflow.
        return (lbeta_large(a, b), T::one());
    }
    if a >= k(STIRLING_MIN) && a + b >= k(STIRLING_MIN) {
        // ln Γ(a+b) - ln Γ(a) from the Stirling series, without cancellation;
        // valid for either sign of b.
        return (lgamma(b) - lgamma_diff_large(a, b), gammasgn(b));
    }
    if a <= -k::<T>(STIRLING_MIN) && T::one() - a - b >= k(STIRLING_MIN) {
        // Large negative a: by reflection (DLMF 5.5.3),
        // Γ(a)/Γ(a+b) = [sin π(a+b) / sin πa] Γ(1-a-b)/Γ(1-a),
        // and the gamma ratio has large positive arguments.
        let c = T::one() - a - b;
        let (sab, sa) = (sinpi(a + b), sinpi(a));
        if sab == T::zero() {
            // a + b is a pole of Γ: B = 0.
            return (T::neg_infinity(), T::one());
        }
        let l = lgamma(b) - lgamma_diff_large(c, b) + ln_abs_sinpi(a + b) - ln_abs_sinpi(a);
        return (l, gammasgn(b) * sab.signum() * sa.signum());
    }
    let ab = a + b;
    let sign = gammasgn(a) * gammasgn(b) * gammasgn(ab);
    (add(add(lgamma(a), lgamma(b)), -lgamma(ab)), sign)
}

fn in_direct_range<T: Real>(a: T, b: T) -> bool {
    let m = k::<T>(DIRECT_MAX);
    a.abs() <= m && b.abs() <= m && (a + b).abs() <= m
}

// ---- values as `m 2^e`
//
// The direct quotient is formed from factors with a mantissa near 1 and a
// separate exponent, scaled once at the end: no order of the operations can
// then overflow or underflow.

/// `x = m 2^e` with `1 <= |m| < 2`, exactly; zero, ∞ and NaN stay, with `e = 0`.
pub(super) fn frexp<T: Real>(x: T) -> (T, i32) {
    let h = x.approx_f64();
    if h == 0.0 || !h.is_finite() {
        return (x, 0);
    }
    let exponent = |v: f64| ((v.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let e = match exponent(h) {
        // Subnormal: read the exponent of the scaled value.
        -1023 => exponent(h * 2.0_f64.powi(600)) - 600,
        e => e,
    };
    (ldexp(x, -e), e)
}

/// `x (x + 1) ... (x + n - 1)` as `m 2^e`.
fn product<T: Real>(x: T, n: i32) -> (T, i32) {
    let (mut m, mut e) = (T::one(), 0);
    for j in 0..n {
        let (f, fe) = frexp(x + k(f64::from(j)));
        let (next, ne) = frexp(m * f);
        m = next;
        e += fe + ne;
    }
    (m, e)
}

/// Below this distance from a pole, the first two terms of the expansion of
/// Γ are exact to double-double precision.
pub(super) const NEXT_TO_POLE: f64 = 1e-20;

/// Γ(x) as `m 2^e`, for `|x| <= DIRECT_MAX` and `x` not a pole.
pub(super) fn gamma_scaled<T: Real>(x: T) -> (T, i32) {
    let one = T::one();
    let euler = c::<T>(EULER_GAMMA);
    if x.abs() < k(NEXT_TO_POLE) {
        // DLMF 5.7.1: 1/Γ(x) = x (1 + γx) + O(x³). Γ(x) itself may overflow.
        let (m, e) = frexp(x);
        return (div(one, m * (one + euler * x)), -e);
    }
    let n = x.round();
    let d = x - n;
    if x < T::zero() && d.abs() < k(NEXT_TO_POLE) {
        // Γ(x) = Γ(1 + d) / (x (x+1) ... (x - n)) with x - n = d, which is
        // exact; Γ(1 + d) = 1 - γd + O(d²).
        let (p, pe) = product(x, 1 - n.approx_f64() as i32);
        return (div(one - euler * d, p), -pe);
    }
    let g = gamma(x);
    if x < T::zero() && g != T::zero() && g.abs() < k(1e-280) {
        // The low word of Γ(x) would be subnormal (x below about -155).
        let (g, ge) = frexp(gamma(x + k(f64::from(SHIFT))));
        let (p, pe) = product(x, SHIFT);
        return (div(g, p), ge - pe);
    }
    frexp(g)
}

/// See [`gamma_scaled`].
const SHIFT: i32 = 64;

/// B(a, b) = Γ(a) Γ(b) / Γ(a + b) as `m 2^e`, for arguments in the direct range.
/// `m` is zero where `a + b` is zero or a pole.
fn gamma_ratio_scaled<T: Real>(a: T, b: T) -> (T, i32) {
    let (ga, ea) = gamma_scaled(a);
    let (gb, eb) = gamma_scaled(b);
    let ab = a + b;
    if ab == T::zero() || (ab < T::zero() && ab == ab.floor()) {
        // 1/Γ(a + b) = 0.
        return (mul(mul(ga, rgamma(ab)), gb), 0);
    }
    let (gab, eab) = gamma_scaled(ab);
    (mul(div(gb, gab), ga), ea + eb - eab)
}

/// `m 2^e`, keeping the sign of a result that underflows.
fn unscale<T: Real>(m: T, e: i32) -> T {
    let v = ldexp(m, e);
    if v == T::zero() && m < T::zero() {
        -T::zero()
    } else {
        v
    }
}

/// B(a, b) as `m 2^e`: for a caller that inverts it. A value next to the
/// underflow range has a subnormal low word; its mantissa does not. Outside the
/// direct range, and for a non-positive integer argument, `e = 0`.
pub(super) fn beta_scaled<T: Real>(a: T, b: T) -> (T, i32) {
    let negint = |x: T| x <= T::zero() && x == x.floor();
    if !a.is_nan() && !b.is_nan() && !negint(a) && !negint(b) && in_direct_range(a, b) {
        // The order of `head`.
        return if a.abs() < b.abs() {
            gamma_ratio_scaled(b, a)
        } else {
            gamma_ratio_scaled(a, b)
        };
    }
    (beta(a, b), 0)
}

pub(crate) fn beta<T: Real>(a: T, b: T) -> T {
    if a.is_nan() || b.is_nan() {
        return T::nan();
    }
    let (a, b) = match head(a, b, beta_negint) {
        Head::Done(v) => return v,
        Head::Go(a, b) => (a, b),
    };
    if in_direct_range(a, b) {
        let (m, e) = gamma_ratio_scaled(a, b);
        return unscale(m, e);
    }
    let (l, sign) = lbeta_signed(a, b);
    if l.is_nan() {
        return l;
    }
    if l == T::neg_infinity() {
        // a + b at a pole of Γ: B = 0. The sign is not formed there (Γ has
        // none at a pole), so it must not enter the result.
        return T::zero();
    }
    let mut value = l.exp();
    if value == T::zero() {
        // xprec's `exp` flushes to 0 where the result is still a subnormal.
        value = exp_neg(l);
    }
    mul(sign, value)
}

pub(crate) fn lbeta<T: Real>(a: T, b: T) -> T {
    if a.is_nan() || b.is_nan() {
        return T::nan();
    }
    let (a, b) = match head(a, b, lbeta_negint) {
        Head::Done(v) => return v,
        Head::Go(a, b) => (a, b),
    };
    if in_direct_range(a, b) {
        let (m, e) = gamma_ratio_scaled(a, b);
        if m.is_finite() && m != T::zero() {
            return if e.abs() < 900 {
                ln(ldexp(m, e).abs())
            } else {
                // The value itself would lose its low word, or leave the range.
                ln(m.abs()) + k::<T>(f64::from(e)) * T::LN_2()
            };
        }
    }
    lbeta_signed(a, b).0
}
