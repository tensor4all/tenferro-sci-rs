//! Hurwitz ζ(s, q) and Riemann ζ(s), precision-adaptive.
//!
//! Written from the Euler–Maclaurin formula (DLMF 2.10.1 applied to
//! Σ (q+k)^-s; see also DLMF 25.11.5) and, for the Riemann function at
//! s < 0, the functional equation (DLMF 25.4.1). The domain conventions
//! follow xsf's `zeta(x, q)`: q = 1 is the Riemann function for every real s;
//! otherwise s = 1 gives +∞, s < 1 NaN, q a non-positive integer +∞, and q < 0
//! needs an integer s. For `|s| < 0.1` the Riemann function uses its Taylor
//! series about 0 (coefficients ζ⁽ⁿ⁾(0)/n! from mpmath).
//!
//! For an odd `s` and `q < 0` the terms `(q+k)^-s` on the two sides of zero
//! cancel next to the half-integers; they are then summed in symmetric pairs
//! (see `paired`).

use super::gamma::{gamma, lgamma};
use super::tables::{EULER_MACLAURIN, ZETA_TAYLOR0};
use super::{add, mul, power_series, sinpi};
use crate::real::{c, k, Real, Strategy};

/// `y^-s` for `y != 0`; a negative `y` requires an integer `s`.
fn pow_neg<T: Real>(y: T, s: T, s_int: Option<i32>) -> T {
    #[cfg(test)]
    work::POWERS.with(|n| n.set(n.get() + 1));
    match s_int {
        Some(n) => {
            // For |y| < 1, invert first: y^n would lose the low word to
            // subnormal range long before 1/y^n overflows.
            // Where the double-double `powi` cannot express the result (it
            // overflows to NaN, or is below the normal range) use `f64`,
            // which has all the digits a subnormal number can hold.
            let coarse = || T::from_dd(y.approx_f64().powf(-f64::from(n)), 0.0);
            if y.abs() < T::one() {
                let r = y.recip().powi(n);
                return if r.is_finite() { r } else { coarse() };
            }
            let p = y.powi(n);
            if p.is_finite() {
                p.recip()
            } else if y.abs() > T::one() {
                // |y|^n overflowed, but |y|^-n may be a subnormal number.
                coarse()
            } else {
                T::infinity()
            }
        }
        None => (-s * y.ln()).exp(),
    }
}

pub(crate) fn zeta<T: Real>(s: T, q: T) -> T {
    if s.is_nan() || q.is_nan() {
        return T::nan();
    }
    if q == T::one() {
        return riemann(s);
    }
    if s == T::one() {
        return T::infinity();
    }
    if s < T::one() {
        return T::nan();
    }
    let s_is_int = s == s.floor();
    if q <= T::zero() {
        if q == q.floor() {
            return T::infinity();
        }
        if !s_is_int {
            return T::nan();
        }
    }
    if s.is_infinite() {
        // ζ(∞, q) = lim q^-s.
        return if q > T::one() {
            T::zero()
        } else if q == T::one() {
            T::one()
        } else {
            T::infinity()
        };
    }
    if q <= k(FAR_NEGATIVE_Q) {
        return paired(s, q);
    }
    if s_is_int && s >= k(HUGE_S) && q < T::zero() {
        return huge_order(s, q);
    }
    if s_is_int && q < T::zero() && needs_pairs(s, q) {
        return paired(s, q);
    }
    let s_int = (s_is_int && s < k(HUGE_S)).then(|| s.approx_f64() as i32);
    let first = pow_neg(q, s, s_int);
    if first.is_nan() || first.is_infinite() {
        // q^-s alone overflows (or is undefined): so does the sum, with the
        // sign of that term.
        return first;
    }
    // Sum directly up to a = q + N with a >= max(25, s), so that the
    // Euler–Maclaurin tail, whose terms shrink like ((s+2j)/(2πa))², converges
    // fast. For large s the direct terms vanish long before that, and the
    // loop stops early.
    euler_maclaurin(s, q, s.max(k(25.0)), s_int)
}

/// From here on an integer `s` is not passed to `powi`.
const HUGE_S: f64 = 1e9;

/// ζ(s, q) for an integer `s >= HUGE_S` and a non-integer `q < 0`. The term
/// next to zero, at the distance `d <= 1/2`, is at least `2^s` and outweighs
/// the others, with the sign of `(q + k)^s`. At `d = 1/2` two terms share it:
/// for an odd `s` they cancel, and all that is left underflows.
fn huge_order<T: Real>(s: T, q: T) -> T {
    let d = q - q.round();
    let odd = (s / k(2.0)).fract() != T::zero();
    if odd && d.abs() == k(0.5) {
        T::zero()
    } else if odd && d < T::zero() {
        T::neg_infinity()
    } else {
        T::infinity()
    }
}

/// From here down the direct sum, of length `|q|`, gives way to [`paired`]
/// for every integer `s`.
pub(crate) const FAR_NEGATIVE_Q: f64 = -1024.0;

/// Within `min(PAIR_WINDOW, 1 / (2 s))` of a half-integer an odd `s` takes
/// [`paired`] also above [`FAR_NEGATIVE_Q`]. Farther away the direct sum is
/// well conditioned: the two terms next to zero, at the distances `1/2 - t`
/// and `1/2 + t`, differ at least by `(5/3)^3` (`s = 3`, `t = 1/8`) and by
/// `e^2` for a larger `s`, so the sum of the magnitudes is below 1.6 times the
/// magnitude of their sum.
const PAIR_WINDOW: f64 = 0.125;

/// `ln(f64::MAX)`, rounded down: a power above `e^709` may overflow.
const LN_OVERFLOW: f64 = 709.0;

/// Whether the direct sum fails at the integer `s >= 2` and the non-integer
/// `q < 0`: `s` is odd and `q` is next to a half-integer, where the terms
/// cancel, or both terms next to zero overflow and give `∞ - ∞`.
pub(crate) fn needs_pairs<T: Real>(s: T, q: T) -> bool {
    let odd = (s / k(2.0)).fract() != T::zero();
    if !odd || q == q.floor() {
        return false;
    }
    let t = (q - (q.floor() + k(0.5))).abs().approx_f64();
    let s = s.approx_f64();
    // The farther of the two terms is at the distance 1/2 + t.
    t <= PAIR_WINDOW.min(0.5 / s) || -s * (0.5 + t).ln() > LN_OVERFLOW
}

/// ζ(s, q) for an integer `s >= 2` and a non-integer `q < 0`, pairing the
/// terms symmetrically about zero. With `N = ceil(-q)`, `r = q + N` in
/// `(0, 1)` and `v = 1 - r`, the terms with `q + k < 0` are
/// `(-1)^s (v + i)^-s`, `i < N`, so (DLMF 25.11.1, 25.11.4)
///
/// `ζ(s, q) = ζ(s, r) + (-1)^s (ζ(s, v) - ζ(s, 1 - q))`.
///
/// Every function on the right has a positive argument, and the cost does not
/// grow with `|q|` beyond that of `ζ(s, 1 - q)`. For an odd `s` the
/// difference `ζ(s, r) - ζ(s, v)` cancels next to `r = 1/2` and is summed pair
/// by pair ([`difference`]) from `t = q - floor(q) - 1/2`, the distance from
/// the half-integer, which is exact there: `r = 1/2 + t`, `v = 1/2 - t`,
/// `v - r = -2t`. (For `q` in `(-1/2, 0)`, `q + 1` itself would be rounded.)
///
/// The error is at most about `(s + 16) ε (|ζ(s, q)| + 2 ζ(s, 1 - q))`: the
/// only subtraction left is between the difference and `ζ(s, 1 - q)`. That is
/// within what the condition number with respect to `q`,
/// `|q ∂ζ/∂q| = |q| s ζ(s + 1, q)`, allows. `ζ(s, q)` decreases from `+∞` to
/// `-∞` between two negative integers for an odd `s`; next to that zero only
/// the absolute part of the bound is small.
fn paired<T: Real>(s: T, q: T) -> T {
    let t = q - (q.floor() + k(0.5));
    let r = k::<T>(0.5) + t;
    let v = k::<T>(0.5) - t;
    let far = T::one() - q;
    if (s / k(2.0)).fract() == T::zero() {
        add(zeta(s, r), add(zeta(s, v), -zeta(s, far)))
    } else {
        // Above the switch `f64` takes the powers of the pairs from libm:
        // `powi` is off by up to about `s` units, more than the direct sum
        // that this replaces at the edge of the window.
        let libm = T::STRATEGY == Strategy::F64Kernels && q > k(FAR_NEGATIVE_Q);
        add(difference(s, r, v, -t - t, libm), zeta(s, far))
    }
}

/// `a^-p - b^-p` for `a, b > 0` with `d = b - a` given exactly, to full
/// relative accuracy also where `a` and `b` are close. With `libm` the power is
/// the type's `powf` instead of [`pow_neg`].
fn power_difference<T: Real>(a: T, b: T, d: T, p: T, libm: bool) -> T {
    let p_int = (p == p.floor() && p < k(1e9)).then(|| p.approx_f64() as i32);
    // Factor out the larger of the two powers, that of the smaller base.
    let (base, d, sign) = if d >= T::zero() {
        (a, d, T::one())
    } else {
        (b, -d, -T::one())
    };
    if d == T::zero() {
        // Not the formula below: the power may overflow, and `∞ * 0` is NaN.
        return T::zero();
    }
    let one_minus_ratio = -(-mul(p, (d / base).ln_1p())).exp_m1();
    let power = if libm {
        #[cfg(test)]
        work::POWERS.with(|n| n.set(n.get() + 1));
        base.powf(-p)
    } else {
        pow_neg(base, p, p_int)
    };
    if power.is_finite() {
        return mul(sign, mul(power, one_minus_ratio));
    }
    // The power overflows although the difference may not: take it in halves.
    let half = (p * k(0.5)).floor();
    let half_int = |h: T| p_int.map(|_| h.approx_f64() as i32);
    let first = pow_neg(base, half, half_int(half));
    let second = pow_neg(base, p - half, half_int(p - half));
    mul(sign, mul(mul(one_minus_ratio, first), second))
}

/// `ζ(s, r) - ζ(s, v)` for `r, v` in `(0, 1)` and `s > 1`, with `d = v - r`
/// given exactly: the differences of the terms, then of the Euler–Maclaurin
/// tails.
fn difference<T: Real>(s: T, r: T, v: T, d: T, libm: bool) -> T {
    let eps = T::epsilon();
    let target = s.max(k(25.0));
    let sm1 = s - T::one();
    let (mut a, mut b) = (r, v);
    let mut sum = T::zero();
    while a < target {
        let t = power_difference(a, b, d, s, libm);
        if !t.is_finite() {
            // The first difference overflowed: it decides the result.
            return t;
        }
        sum = add(sum, t);
        a = a + T::one();
        b = b + T::one();
        // The remaining differences add up to about |t| a / (s - 1).
        if t.abs() <= eps * sum.abs() && mul(t.abs(), a) <= eps * sum.abs() * sm1 {
            return sum;
        }
    }
    let lead = power_difference(a, b, d, sm1, libm) / sm1;
    sum = sum + lead + power_difference(a, b, d, s, libm) / k(2.0);
    // (s)_{2j-1} and the exponent s + 2j - 1.
    let mut rising = s;
    let mut j = 0.0;
    for &cf in &EULER_MACLAURIN {
        let p = s + k(2.0 * j + 1.0);
        let term = c::<T>(cf) * mul(rising, power_difference(a, b, d, p, libm));
        sum = sum + term;
        if term.abs() <= eps * sum.abs() {
            break;
        }
        j += 1.0;
        rising = rising * (s + k(2.0 * j - 1.0)) * (s + k(2.0 * j));
    }
    sum
}

/// Counts the powers [`zeta`] evaluates, for the work bound.
#[cfg(test)]
pub(crate) mod work {
    std::thread_local! {
        pub(crate) static POWERS: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    }
}

/// Σ_{k>=0} (q+k)^-s: direct sum while q + k < `target` (stopping early when
/// the rest is below epsilon), then the Euler–Maclaurin tail.
fn euler_maclaurin<T: Real>(s: T, q: T, target: T, s_int: Option<i32>) -> T {
    let eps = T::epsilon();
    let mut sum = T::zero();
    let mut a = q;
    while a < target {
        let t = pow_neg(a, s, s_int);
        if t.is_nan() {
            return t;
        }
        // `add`, not `+`: a term next to zero can overflow after finite ones
        // (`q < 0`), where a raw double-double sum becomes NaN.
        sum = add(sum, t);
        a = a + T::one();
        if t.abs() <= eps * sum.abs() && a > T::zero() {
            // The remaining terms, including the tail ~ a^(1-s)/(s-1), are below eps.
            let tail = pow_neg(a, s, s_int) * a / (s - T::one());
            if tail.abs() <= eps * sum.abs() {
                return sum;
            }
        }
    }
    if !sum.approx_f64().is_finite() {
        // An overflowed term: the tail would only turn it into NaN.
        return sum;
    }

    // Tail: a^(1-s)/(s-1) + a^-s/2 + Σ_j B_{2j}/(2j)! (s)_{2j-1} a^(-s-2j+1).
    // The leading term a^(1-s)/(s-1) is computed directly: a^-s alone can
    // underflow while it does not.
    let sm1 = s - T::one();
    let lead = pow_neg(a, sm1, s_int.map(|n| n - 1)) / sm1;
    let b = lead * sm1 / a; // a^-s
    sum = sum + lead + b / k(2.0);
    let ai = a.recip();
    let ai2 = ai * ai;
    let mut fac = s * b / a; // (s)_1 a^(-s-1)
    let mut j = 0.0;
    for &cf in &EULER_MACLAURIN {
        let term = c::<T>(cf) * fac;
        sum = sum + term;
        if term.abs() <= eps * sum.abs() {
            break;
        }
        // (s)_{2j+1} = (s)_{2j-1} (s + 2j - 1)(s + 2j).
        j += 1.0;
        fac = fac * (s + k(2.0 * j - 1.0)) * (s + k(2.0 * j)) * ai2;
    }
    sum
}

/// Below this, ζ(s) for s < 0 uses the functional equation in log form.
const REFLECT_LOG: f64 = -160.0;

/// The Riemann zeta function ζ(s) for every real s.
fn riemann<T: Real>(s: T) -> T {
    let one = T::one();
    if s == one {
        return T::infinity();
    }
    if s.is_infinite() {
        // ζ(+∞) = 1; ζ(s) oscillates without limit as s → -∞.
        return if s > T::zero() { one } else { T::nan() };
    }
    if s.abs() < k(0.1) {
        // Taylor series about 0 (radius 1). Near 0 the reflection formula
        // would need 1 - s, which cannot hold the low word of a tiny `s`
        // next to the pole of ζ at 1.
        return power_series(&ZETA_TAYLOR0[1..], s, c(ZETA_TAYLOR0[0]));
    }
    if s > one {
        return euler_maclaurin(s, one, s.max(k(25.0)), None);
    }
    if s > T::zero() {
        // 0 < s < 1: Euler–Maclaurin is valid here too (DLMF 25.2.8 with N
        // terms); with N = 13 the tail reaches double-double epsilon, and
        // the cancellation between the direct sum and N^(1-s)/(s-1) costs
        // about one digit.
        return euler_maclaurin(s, one, k(13.0), None);
    }
    // s < 0: ζ(s) = 2 (2π)^(s-1) sin(πs/2) Γ(1-s) ζ(1-s) (DLMF 25.4.1).
    let half = s / k(2.0);
    if half == half.floor() {
        // Trivial zeros at the negative even integers.
        return T::zero();
    }
    let t = one - s;
    let two_pi = k::<T>(2.0) * T::PI();
    let z = riemann(t);
    let sn = sinpi(half);
    if s > k(REFLECT_LOG) {
        let f = k::<T>(2.0) * ((s - one) * two_pi.ln()).exp();
        return mul(mul(f, sn), mul(gamma(t), z));
    }
    // Γ(1-s) overflows: combine in logarithms (relative error ~ |log| ε).
    let l = k::<T>(2.0).ln() + (s - one) * two_pi.ln() + lgamma(t);
    let v = l.exp();
    let v = if v.is_finite() { v } else { T::infinity() };
    mul(mul(v, sn), z)
}

/// Above this, ζ(s) - 1 < 1e-292 and equals 2^-s to 1e-170.
const LOW_WORD_UNDERFLOW: f64 = 970.0;

/// ζ(s) - 1 (SciPy's `zetac`).
///
/// For `s > 1` this is the Hurwitz function ζ(s, 2) (DLMF 25.11.1 with the
/// first term removed), which has no cancellation. For `s < 1` the Riemann
/// function is far from 1 except near the isolated points where ζ(s) = 1
/// (the first one at s ≈ -17.2); there the result is accurate in absolute
/// terms only.
pub(crate) fn zetac<T: Real>(s: T) -> T {
    if s.is_nan() {
        return s;
    }
    if s == T::one() {
        return T::infinity();
    }
    if s == T::infinity() {
        return T::zero();
    }
    if s == T::neg_infinity() {
        return T::nan();
    }
    if s > T::one() {
        // 2^-s underflows to zero beyond s = 1075.
        if s > k(1080.0) {
            return T::zero();
        }
        if s > k(LOW_WORD_UNDERFLOW) {
            // ζ(s, 2) = 2^-s (1 + (2/3)^s + ...) = 2^-s to better than 1e-170,
            // and below 1e-292 the low word of a double-double is subnormal:
            // evaluate 2^-(s-600) in the type and scale by the exact 2^-600.
            let v = (-(s - k(600.0)) * T::LN_2()).exp();
            return v * k(2.0_f64.powi(-600));
        }
        return zeta(s, k(2.0));
    }
    // `add`, not `-`: for s < about -260 `riemann` returns (±∞, 0) and a raw
    // subtraction makes the error term NaN where the f64 path returns ±∞.
    super::add(riemann(s), -T::one())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn powers<T: Real>(s: f64, q: f64) -> u64 {
        work::POWERS.with(|n| n.set(0));
        let v = zeta(k::<T>(s), k::<T>(q));
        assert!(!v.is_nan(), "zeta({s}, {q})");
        work::POWERS.with(|n| n.get())
    }

    /// Next to a half-integer an odd `s` takes the paired sum, whose cost is
    /// bounded also below the switch at `q = -1024`.
    #[test]
    fn near_half_integers_take_bounded_work() {
        for s in [3.0, 13.0, 101.0, 2001.0, 1e8 + 1.0] {
            for q in [-0.5, -10.5000001, -177.5, -1023.5, -1023.5001] {
                let f = powers::<f64>(s, q);
                assert!(f <= 600, "zeta({s}, {q}): {f} powers");
                #[cfg(feature = "xprec")]
                {
                    let d = powers::<xprec::Df64>(s, q);
                    assert!(d <= 600, "Df64 zeta({s}, {q}): {d} powers");
                }
            }
        }
    }

    /// The number of terms does not grow with `|q|`.
    #[test]
    fn far_negative_q_takes_bounded_work() {
        for s in [2.0, 3.0, 25.0, 1000.0, 1001.0, 1e8] {
            for q in [-1024.5, -999999.25, -999999999999.5, -4503599627370495.5] {
                let f = powers::<f64>(s, q);
                assert!(f <= 600, "zeta({s}, {q}): {f} powers");
                #[cfg(feature = "xprec")]
                {
                    let d = powers::<xprec::Df64>(s, q);
                    assert!(d <= 600, "Df64 zeta({s}, {q}): {d} powers");
                }
            }
        }
    }
}
