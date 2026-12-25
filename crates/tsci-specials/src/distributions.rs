//! Binomial, negative-binomial, F and gamma distribution functions, and the
//! gamma shape inverse `gdtrib` (`xsf/cdflib.rs`, `generic/gdtrib.rs`).
//!
//! Domain and endpoint conventions follow scipy/xsf
//! include/xsf/cephes/{bdtr.h,nbdtr.h,fdtr.h,gdtr.h} at
//! 31177fd9a458539cf05c04d215341245d0245e53 (Cephes, Stephen L. Moshier,
//! 1984, 1987, 1995; SciPy developers 2024). See LICENSE-BSD-3-Clause-cephes.
//!
//! Evaluation composes the crate's incomplete beta and gamma functions
//! (DLMF 8.17.5, 8.17.6 and 8.2.4) and always passes the caller's
//! probability, or the complement it denotes, to the kernel directly, so no
//! `1 - p` is rounded. Integer counts are combined in `i128` before the one
//! conversion to the scalar type. Below `2^-800` the transformed argument of
//! `fdtr`/`gdtr` is replaced by its logarithm and the leading term of
//! DLMF 8.17.22 / 8.7.1, independently of xsf; for `fdtr` this needs
//! `(a + b) w / 2 < 2^-200`, decided in logarithms, and above it a shape
//! `b/2 > 2^599` gives the gamma limit `P(a/2, b w / 2)`.

use crate::generic::elementary::{expm1, log1p};
use crate::generic::incomplete_gamma::exp;
use crate::generic::{add, div, ln, mul};
use crate::real::{k, Real, Strategy};

/// The integer `n` as a normalized `hi + lo` pair, rounded once to `T`.
fn count<T: Real>(n: i128) -> T {
    let hi = n as f64;
    T::from_dd(hi, (n - hi as i128) as f64)
}

/// An integral, finite `x` with `|x| < 2^100` as an exact integer.
fn integer<T: Real>(x: T) -> i128 {
    let hi = x.approx_f64();
    let lo = (x - T::from_dd(hi, 0.0)).approx_f64();
    hi as i128 + lo as i128
}

/// Successes `floor(k)` as an integer in `[0, n]`, or why there is none.
enum Successes {
    Nan,
    Below,
    All,
    Some(i128),
}

fn successes<T: Real>(count_k: T, n: i64) -> Successes {
    let fk = count_k.floor();
    if fk < T::zero() {
        return Successes::Below;
    }
    // `fk > n` also covers an infinite count; `2^100` bounds `fk` before
    // the conversion, and every `i64` is below it.
    if fk > k(2.0_f64.powi(100)) || integer(fk) > i128::from(n) {
        return Successes::Nan;
    }
    let j = integer(fk);
    if j == i128::from(n) {
        Successes::All
    } else {
        Successes::Some(j)
    }
}

fn binomial<T: Real>(k: T, n: i64, p: T, upper: bool) -> T {
    if k.is_nan() || p.is_nan() || p < T::zero() || p > T::one() {
        return T::nan();
    }
    match successes(k, n) {
        Successes::Nan => T::nan(),
        Successes::Below if upper => T::one(),
        Successes::Below => T::nan(),
        Successes::All => {
            if upper {
                T::zero()
            } else {
                T::one()
            }
        }
        // P(X <= j) = I_{1-p}(n-j, j+1) = 1 - I_p(j+1, n-j).
        Successes::Some(j) => {
            let (a, b) = (count(j + 1), count(i128::from(n) - j));
            if upper {
                crate::betainc(a, b, p)
            } else {
                crate::betaincc(a, b, p)
            }
        }
    }
}

/// Binomial cumulative probability `P(X <= floor(k))` for `n` trials with
/// success probability `p`.
///
/// For `0 <= floor(k) <= n` and `0 <= p <= 1`; other inputs and NaNs return
/// NaN, and `floor(k) = n` returns one, as in SciPy. Evaluates
/// `1 - I_p(floor(k) + 1, n - floor(k))` through [`crate::betaincc`] at `p`
/// itself, so small success probabilities keep their digits; the shape
/// parameters are formed exactly from the `i64` count. Accuracy and
/// convergence are those of the incomplete beta function. Unlike SciPy's
/// legacy floating-point `n`, the number of trials is an integer. In `f64`
/// a count `n - floor(k)` above `2^53` is rounded to the nearest `f64`; in the
/// centre of the distribution this adds a relative error of order
/// `sqrt(n) ε`, while the tails and `Df64` keep the exact shape.
///
/// # Examples
/// ```
/// // P(X <= 1) for 3 trials with p = 1/2 is 4/8.
/// assert!((tsci_specials::bdtr(1.0_f64, 3, 0.5) - 0.5).abs() < 1e-15);
/// ```
pub fn bdtr<T: Real>(k: T, n: i64, p: T) -> T {
    binomial(k, n, p, false)
}

/// Binomial survival probability `P(X > floor(k))` for `n` trials.
///
/// Evaluates `I_p(floor(k) + 1, n - floor(k))` through [`crate::betainc`].
/// A negative count returns one and `floor(k) = n` returns zero; `floor(k) > n`,
/// `p` outside `[0, 1]` and NaNs return NaN, as in SciPy. Accuracy is that of
/// the incomplete beta function.
///
/// # Examples
/// ```
/// assert!((tsci_specials::bdtrc(1.0_f64, 3, 0.5) - 0.5).abs() < 1e-15);
/// assert_eq!(tsci_specials::bdtrc(-1.0_f64, 3, 0.5), 1.0);
/// ```
pub fn bdtrc<T: Real>(k: T, n: i64, p: T) -> T {
    binomial(k, n, p, true)
}

/// Success probability `p` with `bdtr(k, n, p) = y`.
///
/// For `0 <= floor(k) < n` and `0 <= y <= 1`; other inputs and NaNs return
/// NaN. Solves `1 - I_p(floor(k) + 1, n - floor(k)) = y` with
/// [`crate::betainccinv`] at `y` itself, so no complement of `y` is rounded.
/// `y = 0` gives one and `y = 1` gives zero. Accuracy and convergence are
/// those of the incomplete beta inverse.
///
/// # Examples
/// ```
/// let p = tsci_specials::bdtri(1.0_f64, 3, 0.5);
/// assert!((p - 0.5).abs() < 1e-14);
/// ```
pub fn bdtri<T: Real>(k: T, n: i64, y: T) -> T {
    if k.is_nan() || y.is_nan() || y < T::zero() || y > T::one() {
        return T::nan();
    }
    match successes(k, n) {
        Successes::Some(j) => crate::betainccinv(count(j + 1), count(i128::from(n) - j), y),
        _ => T::nan(),
    }
}

fn negative_binomial<T: Real>(k: i64, n: i64, p: T) -> Option<(T, T)> {
    if k < 0 || n <= 0 || p.is_nan() || p < T::zero() || p > T::one() {
        return None;
    }
    Some((count(i128::from(n)), count(i128::from(k) + 1)))
}

/// Negative binomial cumulative probability: at most `k` failures before the
/// `n`th success, with success probability `p`.
///
/// Evaluates `I_p(n, k + 1)` through [`crate::betainc`].
/// For `k >= 0`, `n >= 1` and `0 <= p <= 1`; other inputs and NaNs return
/// NaN, as in SciPy (where `n = 0` is NaN). Accuracy is that of the
/// incomplete beta function, except that in `f64` a count `n` or `k + 1`
/// above `2^53` is rounded to the nearest `f64`; in the centre of the
/// distribution this adds a relative error of order `sqrt(n + k) ε`, while
/// the tails and `Df64` keep the exact shapes. The same holds for
/// [`nbdtrc`] and [`nbdtri`].
///
/// # Examples
/// ```
/// // No failure before the first success: p.
/// assert!((tsci_specials::nbdtr(0, 1, 0.25_f64) - 0.25).abs() < 1e-15);
/// ```
pub fn nbdtr<T: Real>(k: i64, n: i64, p: T) -> T {
    negative_binomial(k, n, p).map_or(T::nan(), |(a, b)| crate::betainc(a, b, p))
}

/// Negative binomial survival probability: more than `k` failures before the
/// `n`th success.
///
/// Evaluates `1 - I_p(n, k + 1)` through [`crate::betaincc`] at `p` itself.
/// Domains match [`nbdtr`].
///
/// # Examples
/// ```
/// assert!((tsci_specials::nbdtrc(0, 1, 0.25_f64) - 0.75).abs() < 1e-15);
/// ```
pub fn nbdtrc<T: Real>(k: i64, n: i64, p: T) -> T {
    negative_binomial(k, n, p).map_or(T::nan(), |(a, b)| crate::betaincc(a, b, p))
}

/// Success probability `p` with `nbdtr(k, n, p) = y`.
///
/// Solves `I_p(n, k + 1) = y` with [`crate::betaincinv`]. Domains match
/// [`nbdtr`], with `y` in `[0, 1]`; `y = 0` gives zero and `y = 1` gives one.
///
/// # Examples
/// ```
/// assert!((tsci_specials::nbdtri(0, 1, 0.25_f64) - 0.25).abs() < 1e-15);
/// ```
pub fn nbdtri<T: Real>(k: i64, n: i64, y: T) -> T {
    negative_binomial(k, n, y).map_or(T::nan(), |(a, b)| crate::betaincinv(a, b, y))
}

/// Below this, `fdtr`/`gdtr` use the logarithm of the transformed argument.
fn tiny<T: Real>() -> T {
    k(2.0_f64.powi(-800))
}

fn half<T: Real>(x: T) -> T {
    mul(x, k(0.5))
}

/// `ln I_z(p, q)` from `ln z` for `z < 2^-800`, `(p + q) z < 2^-200`:
/// `p ln z - ln(p B(p, q))`, with relative error in `I_z` below `(p + q) z`.
/// `ln(p B(p, q))` is formed in one piece so that it keeps its `O(p)` size
/// at tiny `p`, where `1 - I_z = -expm1(..)` is itself `O(p)`.
fn small_beta_log<T: Real>(ln_z: T, p: T, q: T) -> T {
    mul(p, ln_z) - crate::generic::incomplete_beta::log_beta_a(p, q)
}

/// `I_z(p, q)` if `!complement`, else `1 - I_z(p, q)`, from [`small_beta_log`].
fn small_beta<T: Real>(ln_z: T, p: T, q: T, complement: bool) -> T {
    let log_lower = small_beta_log(ln_z, p, q);
    if complement {
        -expm1(log_lower)
    } else {
        exp(log_lower)
    }
}

/// `I_z(p, q)` (or `1 - I_z(p, q)` if `complement`) for `0 < z < 2^-800`
/// from `ln z` and `y = q z`, both formed without rounding `z` itself, which
/// may be subnormal or zero; `None` leaves the case to the incomplete beta.
///
/// The branch is chosen on the true magnitude of `(p + q) z` in logarithms:
/// - below `2^-200`, the leading term [`small_beta`];
/// - otherwise `p + q > 2^600`. For `p <= 2^200`, so `q > 2^599`, the
///   integrand `t^(p-1) (1 - t)^(q-1)` on `t <= z` is `t^(p-1) e^(-q t)` to
///   relative `O(q z^2 + z)` (and the complement's mass, at
///   `t = O((p + q z) / q)`, likewise) and `Gamma(p + q) / (Gamma(q) q^p) = 1 + O(p^2 / q)`,
///   so `I_z(p, q) = P(p, q z)` to relative `2^-198` (the limit of
///   DLMF 8.18.1 as `q -> inf`);
/// - for `p > 2^200`, `z` lies below the mean `p / (p + q) >= 2^-824` by far
///   more than the spread of the distribution, so the tail is far below the
///   smallest subnormal whenever `z` is itself subnormal and its rounding is
///   harmless.
fn small_argument<T: Real>(ln_z: T, p: T, q: T, y: T, complement: bool) -> Option<T> {
    if ln(add(p, q)) + ln_z < k(-200.0 * core::f64::consts::LN_2) {
        Some(small_beta(ln_z, p, q, complement))
    } else if p <= k(2.0_f64.powi(200)) {
        Some(if complement {
            crate::gammaincc(p, y)
        } else {
            crate::gammainc(p, y)
        })
    } else {
        None
    }
}

fn f_distribution<T: Real>(a: T, b: T, x: T, upper: bool) -> T {
    if a.is_nan() || b.is_nan() || x.is_nan() {
        return T::nan();
    }
    if a <= T::zero() || b <= T::zero() || x < T::zero() || a.is_infinite() || b.is_infinite() {
        return T::nan();
    }
    if x.is_infinite() {
        return if upper { T::zero() } else { T::one() };
    }
    f_tail(a, b, x, T::zero(), upper)
}

/// `I_w(a/2 + shift, b/2)` (its complement if `upper`) with `w = ax/(b + ax)`, for finite
/// `a > 0`, `b > 0`, `x >= 0` and `shift >= 0`: the F distribution (`shift = 0`) and the terms of
/// its non-central version.
pub(crate) fn f_tail<T: Real>(a: T, b: T, x: T, shift: T, upper: bool) -> T {
    let (ha, hb) = (half(a), half(b));
    // The first shape; `w` does not depend on the shift.
    let pa = if shift == T::zero() {
        ha
    } else {
        add(ha, shift)
    };
    let ax = mul(a, x);
    // The two tails are I_w(a/2, b/2) and I_{1-w}(b/2, a/2), w = ax/(b + ax).
    let (w, cw) = if ax.is_infinite() {
        // r = b/(ax) remains finite here; normalize both tails without ax.
        let r = div(div(b, x), a);
        let s = add(T::one(), r);
        (div(T::one(), s), div(r, s))
    } else {
        let s = add(b, ax);
        if s.is_infinite() {
            // b + ax overflows although both terms are finite; halve them.
            let (hb, hax) = (half(b), half(ax));
            let hs = add(hb, hax);
            (div(hax, hs), div(hb, hs))
        } else {
            (div(ax, s), div(b, s))
        }
    };
    if x > T::zero() && w < tiny() {
        // ln w = ln a + ln x - ln b - ln(1 + ax/b), with ax/b < 2^-799, and
        // (b/2) w = (ax/2) / (1 + ax/b) = ax/2 to relative 2^-799.
        let ln_w = ln(a) + ln(x) - ln(b) - log1p(div(ax, b));
        if let Some(v) = small_argument(ln_w, pa, hb, half(ax), upper) {
            return v;
        }
    }
    if x > T::zero() && cw < tiny() {
        // Likewise (a/2) cw = (b/2) / (x (1 + b/(ax))) = b/(2x) to 2^-799.
        let ln_cw = ln(b) - ln(a) - ln(x) - log1p(div(div(b, a), x));
        // pa (1 - w), with 1 - w = b/(ax) to 2^-799.
        // With a shift this is used only for `pa` above 2^600, where `ha` is as large; `b/a`
        // itself may underflow there.
        let y = if shift == T::zero() {
            div(half(b), x)
        } else {
            mul(div(half(b), x), div(pa, ha))
        };
        if let Some(v) = small_argument(ln_cw, hb, pa, y, !upper) {
            return v;
        }
    }
    if w <= k(0.5) {
        if upper {
            crate::betaincc(pa, hb, w)
        } else {
            crate::betainc(pa, hb, w)
        }
    } else if upper {
        crate::betainc(hb, pa, cw)
    } else {
        crate::betaincc(hb, pa, cw)
    }
}

/// F-distribution cumulative probability with `a` numerator and `b`
/// denominator degrees of freedom, `I_w(a/2, b/2)` with `w = ax/(b + ax)`.
///
/// For finite `a > 0`, `b > 0` and `x >= 0`; other inputs and NaNs return
/// NaN. `x = inf` returns one (SciPy returns NaN there). The smaller of
/// `w` and `1 - w` is formed directly from `a`, `b` and `x` and passed to
/// [`crate::betainc`] or [`crate::betaincc`]; below `2^-800` its logarithm
/// (or, at a shape above `2^600`, the gamma limit) is used instead, so a `w`
/// that underflows keeps its tail. The rounding of `w` makes the error
/// proportional to the condition number `x f(x) / F(x)`; the tests state that
/// bound.
///
/// # Examples
/// ```
/// // F(2, 2) has CDF x / (1 + x).
/// assert!((tsci_specials::fdtr(2.0_f64, 2.0, 3.0) - 0.75).abs() < 1e-15);
/// ```
pub fn fdtr<T: Real>(a: T, b: T, x: T) -> T {
    f_distribution(a, b, x, false)
}

/// F-distribution survival probability, `I_{1-w}(b/2, a/2)`.
///
/// The complementary version of [`fdtr`], with the same domain; `x = inf`
/// returns zero.
///
/// # Examples
/// ```
/// assert!((tsci_specials::fdtrc(2.0_f64, 2.0, 3.0) - 0.25).abs() < 1e-15);
/// ```
pub fn fdtrc<T: Real>(a: T, b: T, x: T) -> T {
    f_distribution(a, b, x, true)
}

/// Quantile `x` with `fdtr(a, b, x) = y`.
///
/// For finite `a > 0`, `b > 0` and `0 < y <= 1`; `y = 1` returns infinity, and
/// `y = 0` is outside the legacy domain and returns NaN, as in SciPy. Solves
/// for the smaller of `w` and `1 - w` (the side is chosen by comparing `y`
/// with `I_{1/2}(a/2, b/2)`) with [`crate::betaincinv`] or
/// [`crate::betainccinv`], then forms `x = b w / (a (1 - w))`. Accuracy and
/// convergence are those of the incomplete beta inverse.
///
/// # Examples
/// ```
/// assert!((tsci_specials::fdtri(2.0_f64, 2.0, 0.75) - 3.0).abs() < 1e-13);
/// ```
pub fn fdtri<T: Real>(a: T, b: T, y: T) -> T {
    if a.is_nan() || b.is_nan() || y.is_nan() {
        return T::nan();
    }
    if a <= T::zero() || b <= T::zero() || a.is_infinite() || b.is_infinite() {
        return T::nan();
    }
    if y <= T::zero() || y > T::one() {
        return T::nan();
    }
    if y == T::one() {
        return T::infinity();
    }
    let (ha, hb) = (half(a), half(b));
    let ratio = div(b, a);
    if y <= crate::betainc(ha, hb, k(0.5)) {
        let w = crate::betaincinv(ha, hb, y);
        div(mul(ratio, w), T::one() - w)
    } else {
        // I_u(b/2, a/2) = 1 - y for u = 1 - w.
        let u = crate::betainccinv(hb, ha, y);
        div(mul(ratio, T::one() - u), u)
    }
}

fn gamma_distribution<T: Real>(a: T, b: T, x: T, upper: bool) -> T {
    if a.is_nan() || b.is_nan() || x.is_nan() {
        return T::nan();
    }
    if x < T::zero() {
        return T::nan();
    }
    let y = mul(a, x);
    let normal = a > T::zero() && x > T::zero() && a.is_finite() && x.is_finite();
    if normal && b > T::zero() && b.is_finite() && y < tiny() {
        // P(b, y) = y^b / Gamma(b + 1) (1 + O(y)) (DLMF 8.7.1), from ln a + ln x.
        // Q = 1 - P through expm1: for tiny b, P rounds to one while
        // Q ~ b |ln y| is representable; the O(y) term stays relative.
        let log_lower = mul(b, ln(a) + ln(x)) - crate::generic::lgam1p::lgam1p(b);
        return if upper {
            -expm1(log_lower)
        } else {
            exp(log_lower)
        };
    }
    if upper {
        crate::gammaincc(b, y)
    } else {
        crate::gammainc(b, y)
    }
}

/// Gamma-distribution cumulative probability with rate `a` and shape `b`,
/// `P(b, a x)`.
///
/// `x < 0` and NaNs return NaN; other conventions, including a negative rate
/// (NaN) and a zero shape (one for `a x > 0`), are those of
/// [`crate::gammainc`] at `a x`, as in SciPy. When `a x` is below `2^-800` the
/// leading term is evaluated from `ln a + ln x`, so an underflowing product
/// keeps its tail. The rounding of `a x` makes the error proportional to the
/// condition number `y p(y) / P(b, y)`; the tests state that bound.
///
/// # Examples
/// ```
/// // Shape one is the exponential distribution.
/// let x: f64 = 0.7;
/// assert!((tsci_specials::gdtr(2.0, 1.0, x) - (1.0 - (-1.4_f64).exp())).abs() < 1e-15);
/// ```
pub fn gdtr<T: Real>(a: T, b: T, x: T) -> T {
    gamma_distribution(a, b, x, false)
}

/// Gamma-distribution survival probability, `Q(b, a x)`.
///
/// The complementary version of [`gdtr`], evaluated directly through
/// [`crate::gammaincc`], with the same domain.
///
/// # Examples
/// ```
/// assert!((tsci_specials::gdtrc(2.0_f64, 1.0, 0.7) - (-1.4_f64).exp()).abs() < 1e-15);
/// ```
pub fn gdtrc<T: Real>(a: T, b: T, x: T) -> T {
    gamma_distribution(a, b, x, true)
}

/// Shape `b` with `gdtr(a, b, x) = p`, that is `P(b, a x) = p`.
///
/// For finite `a > 0`, finite `x >= 0` and `0 <= p <= 1`; other inputs and
/// NaNs return NaN. At the edges, as in SciPy: `x = 0` gives zero (NaN if
/// also `p = 0`), and for `x > 0` `p = 0` gives infinity and `p = 1` zero. A
/// shape beyond the range of the scalar gives infinity.
///
/// The smaller of `P` and `Q = 1 - P` is solved for (`p <= 1 - p` selects
/// `P`), so no digits are lost to the complement beyond those of `p` itself.
/// With `t` that smaller probability, `y = a x`, `K = t / |b dt/db|` and
/// `S = y^b e^-y / Gamma(b) / |b dt/db|`, the tests bound the relative error
/// in `b`, plus four minimum-subnormal units, by
///
/// * `f64`: `K (2e-13 + 16 ε |ln t|) + 16 ε S + 8 ε`, `ε = 2^-52`;
/// * `Df64`: `K (2e-29 + 32 ε |ln t|) + 32 ε S + 64 ε`, `ε = 2^-106`.
///
/// `K` is of order one or below. The `f64` path is xsf's `gdtrib`
/// (bracketing and Chandrupatla's method), except that `a x` is not allowed to
/// underflow: xsf and SciPy 1.16.3 return 0 for `gdtrib(1e-200, 0.5, 1e-200)`,
/// whose value is about `7.5e-4`; and a subnormal `p` is solved with scaled
/// probabilities (at `p = 5e-324` xsf and SciPy are off by up to several
/// percent). The `Df64` path solves the same equation in
/// double-double arithmetic.
///
/// # Examples
/// ```
/// // Shape one is the exponential distribution.
/// let p = 1.0 - (-2.0_f64).exp();
/// assert!((tsci_specials::gdtrib(1.0_f64, p, 2.0) - 1.0).abs() < 1e-14);
/// ```
pub fn gdtrib<T: Real>(a: T, p: T, x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k(crate::xsf::cdflib::gdtrib(
            a.approx_f64(),
            p.approx_f64(),
            x.approx_f64(),
        )),
        Strategy::Adaptive => crate::generic::gdtrib::gdtrib(a, p, x),
    }
}
