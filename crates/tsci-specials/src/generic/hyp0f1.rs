//! The Bessel-type hypergeometric function `0F1(; v; x)` for real `x <= 0`, written for the
//! precision-adaptive scalar types.
//!
//! Written independently from DLMF (§16.2(i) the series 16.2.1 and §10.16 the relation 10.16.9
//! to the Bessel function); no code was translated and none of xsf's thresholds is used.
//!
//! For `x < 0`, with `t = sqrt(-x)`:
//!
//! * The series `Σ x^k / ((v)_k k!)` (DLMF 16.2.1) where it does not cancel (`series_value`): its
//!   terms are formed by the ratio `x / ((v + k)(k + 1))` (no `Γ(v)`, no power, so nothing
//!   overflows for `v` beyond 171.6 or below -170.6). It is run where `|x| <= 2 (|v| + 1)` and, for
//!   `v < 0`, where the positive terms dominate (`4 |x| <= (|v| + 1)^2`), and accepted where the sum
//!   of the absolute values of its terms is at most [`CANCELLATION_LIMIT`] times the sum and its
//!   rounding loss is not larger than that of the next method.
//! * Otherwise the Bessel relation (DLMF 10.16.9) `0F1(; v; -t^2) = Γ(v) t^(1-v) J_(v-1)(2t)`
//!   (`bessel_relation`), in the real-order `J` of this crate, with the prefactor
//!   `exp(ln|Γ(v)| + (1 - v) ln t)` formed in the logarithm and as a scaled number (neither `Γ(v)`
//!   nor `t^(1-v)` is ever formed alone, so a value between `1e-308` and `1e308` is found although
//!   both factors are beyond the range).
//! * Where `J_(v-1)(2t)` underflows (`v - 1 > 2t`, `t^2 > v`: below `1e-290`) the value does not:
//!   the backward recurrence in `v` (`recurrence`, DLMF 10.6.1), started from the series at a large
//!   order where it does not cancel.
//!
//! `x > 0` (the modified Bessel function `I_(v-1)`, DLMF 10.16.9 with `-z^2/4` replaced by `z^2/4`)
//! is not provided: it needs the real-order `I_v` of issue #13 and returns NaN.
//!
//! Accuracy: about `6.5 C ε` for the series (`C` its cancellation), `0.3 Λ ε` for the Bessel
//! relation with `Λ = |ln|Γ(v)|| + |(v - 1) ln t|` (the rounding of the two logarithms of the
//! prefactor; the accuracy of `J_(v-1)(2t)` is that of [`jv`](super::bessel_jv::jv), absolute next
//! to its zeros), and `C_0 ε` plus the steps' rounding for the recurrence. **Declared limits** (NaN):
//! `J` underflows and the recurrence would take more than [`MAX_STEPS`] steps (`t^2` beyond about
//! `1.7e6`, with `v - 1 > 2t`), and `J` overflows (a negative order below about `-170` with the
//! series cancelling by more than [`CANCELLATION_LIMIT`]).

use super::bessel_jv::jv;
use super::gamma::{gammasgn, lgamma};
use super::hyp2f1::{exp_sc, rescale, Sc};
use super::{add, div, ln, mul, sqrt};
use crate::real::{k, Real};

/// The sum of the absolute values of the terms of the series may exceed the sum at most by this
/// factor (the series then loses at most 6 bits).
pub(crate) const CANCELLATION_LIMIT: f64 = 64.0;

/// Terms of the series before it is given up.
const MAX_TERMS: usize = 4096;

/// Longest backward recurrence in the order ([`recurrence`], work `O(steps)`).
const MAX_STEPS: f64 = 1_048_576.0;

/// `v` is a pole of `0F1(; v; x)` (`v = 0, -1, -2, ...`, also `-inf`).
pub(crate) fn is_pole<T: Real>(v: T) -> bool {
    v <= T::zero() && (v == v.floor() || v == T::neg_infinity())
}

/// `Σ x^k / ((v)_k k!)` (DLMF 16.2.1) with the sum of the absolute values of its terms, or `None`
/// if the terms do not fall below `ε/4` of the sum within [`MAX_TERMS`] (or overflow).
pub(crate) fn series<T: Real>(v: T, x: T) -> Option<(T, T)> {
    let eps = T::epsilon();
    let one = T::one();
    let mut term = one;
    let mut sum = one;
    let mut abs_sum = one;
    for i in 0..MAX_TERMS {
        let kf = k::<T>(i as f64);
        let d = mul(v + kf, kf + one);
        if d == T::zero() {
            return None;
        }
        term = mul(term, div(x, d));
        if !term.is_finite() {
            return None;
        }
        sum = add(sum, term);
        abs_sum = add(abs_sum, term.abs());
        // The next ratio `|x| / ((v + i + 1)(i + 2))` below 1/2 (the terms fall at least
        // geometrically from here) and the term below `ε/4` of the sum.
        let next = mul(v + kf + one, kf + k(2.0)).abs();
        if term.abs() <= eps * sum.abs() * k(0.25) && x.abs() <= next * k(0.5) {
            return Some((sum, abs_sum));
        }
    }
    None
}

/// `0F1(; v; x)` for `v > 2` and `x < 0` by the backward recurrence in the order
/// `F_(n-1) = F_n + x / (n (n - 1)) F_(n+1)` (DLMF 10.6.1 for `F_n = Γ(n) t^(1-n) J_(n-1)(2t)`,
/// `x = -t^2`), from the two values `F_V` and `F_(V+1)` of the series at `V = v + m`, `m` the
/// smallest integer with `V >= 0.8 |x|` (where the series loses at most a factor `e^2.5`).
///
/// This is the regime in which `J_(v-1)(2t)` underflows (`v - 1 > 2t`, `t^2 > v`) while the value
/// does not: `F_n` is the dominant solution going down (the other one, `Γ(n) t^(1-n) Y_(n-1)(2t)`,
/// falls by `t^2 / (n (n - 1)) < 1/4` per step), and `n (n - 1) > t^2` keeps every step free of
/// cancellation, so the rounding errors grow at most linearly with the number of steps. The scaled
/// value is returned (`F_v` is below the range of `f64` for `t^2 > 100 v`). `None` beyond
/// [`MAX_STEPS`] steps.
fn recurrence<T: Real>(v: T, x: T) -> Option<Sc<T>> {
    let steps = (k::<T>(0.8) * x.abs()).approx_f64() - v.approx_f64();
    if v.approx_f64() <= 2.0 || steps.is_nan() || steps > MAX_STEPS {
        return None;
    }
    let m = steps.max(0.0).ceil();
    let start = v + k::<T>(m);
    let (f_hi, abs_hi) = series(start, x)?;
    let (f_lo, abs_lo) = series(start + T::one(), x)?;
    if abs_hi > k::<T>(CANCELLATION_LIMIT) * f_hi.abs()
        || abs_lo > k::<T>(CANCELLATION_LIMIT) * f_lo.abs()
    {
        return None;
    }
    // `f1 = F_n`, `f0 = F_(n+1)`, from `n = V` down to `n = v + 1`.
    let (mut f0, mut f1) = (f_lo, f_hi);
    let mut e = 0i64;
    let mut n = start;
    for _ in 0..(m as u64) {
        let next = add(f1, mul(div(x, mul(n, n - T::one())), f0));
        f0 = f1;
        f1 = next;
        n = n - T::one();
        rescale(&mut f0, &mut f1, &mut e);
    }
    Some(Sc { m: f1, e }.norm())
}

/// The Bessel relation for `x < 0` (finite) and a `v` that is not a pole, see the module header.
pub(crate) fn bessel_relation<T: Real>(v: T, x: T) -> T {
    let one = T::one();
    let t = sqrt(-x);
    let j = jv(v - one, t + t);
    if j.is_nan() {
        return j;
    }
    let j_abs = j.abs();
    if j_abs <= k(1e-290) {
        // `J` underflows: the value is still representable where `t^2 > v` (see `recurrence`).
        return match recurrence(v, x) {
            Some(r) => r.value(),
            None => T::nan(),
        };
    }
    if !j_abs.is_finite() {
        return T::nan();
    }
    // `|Γ(v)| t^(1-v)` as `e^l`, formed in the logarithm (neither factor alone is in range for
    // `v > 171.6` or `v < -170.6`), and the sign of `Γ(v)`.
    let l = add(lgamma(v), mul(one - v, ln(t)));
    exp_sc(l).scale(j * gammasgn(v)).value()
}

/// The series where it can be used and accepted (see the module header), for `x < 0`: used for
/// `|x| <= 2 (|v| + 1)` (its terms fall like `2^k / k!`) and, for `v < 0`, where the terms of one
/// sign (`x < 0`, `v + k < 0`) dominate, `4 |x| <= (|v| + 1)^2`; accepted where its cancellation
/// `C` (the sum of the absolute values of the terms over the sum) is at most 4, or at most
/// [`CANCELLATION_LIMIT`] and no larger than the Bessel relation's loss (below), or `|v| <= 1`.
///
/// The series loses about `6.5 C` units of `ε` (the rounding of the term recurrence), the Bessel
/// relation about `0.3 Λ` with `Λ = |ln|Γ(v)|| + |(v - 1) ln t|` (the rounding of the two logarithms
/// of its prefactor): the series is taken where it loses less. A small `|v|` (the pole's `1 + x/v`)
/// cancels exactly where the Bessel relation has no better absolute accuracy, so `|v| <= 1` is
/// accepted whatever the cancellation.
pub(crate) fn series_value<T: Real>(v: T, x: T) -> Option<T> {
    let (xa, va) = (x.abs().approx_f64(), v.abs().approx_f64());
    let attempt = xa <= 2.0 * (va + 1.0) || (v < T::zero() && 4.0 * xa <= (va + 1.0) * (va + 1.0));
    if !attempt {
        return None;
    }
    let (sum, abs_sum) = series(v, x)?;
    let c = (abs_sum / sum.abs()).approx_f64();
    if va <= 1.0 || c <= 4.0 {
        return Some(sum);
    }
    if c > CANCELLATION_LIMIT {
        return None;
    }
    let lambda = (lgamma(v).abs() + (mul(v - T::one(), ln(sqrt(-x)))).abs()).approx_f64();
    (6.5 * c <= 0.3 * lambda + 8.0).then_some(sum)
}

/// `0F1(; v; x)` for real `x`; NaN for `x > 0` (needs the real-order `I_v`, issue #13).
pub(crate) fn hyp0f1<T: Real>(v: T, x: T) -> T {
    if v.is_nan() || x.is_nan() || is_pole(v) {
        return T::nan();
    }
    if x == T::zero() {
        return T::one();
    }
    if x > T::zero() {
        // BLOCKED(#13): needs real-order I_v
        return T::nan();
    }
    if x.is_infinite() {
        return T::nan();
    }
    if v.is_infinite() {
        return T::one();
    }
    series_value(v, x).unwrap_or_else(|| bessel_relation(v, x))
}
