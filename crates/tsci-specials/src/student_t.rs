//! Student's t distribution: `stdtr`, `stdtrit` and `stdtridf` (SciPy 1.16.3's names and argument
//! order; there CDFLIB `cdft`, see `special/cdflib.c`, commit `b9105ccc`).
//!
//! Written independently, not translated from CDFLIB: the t distribution function is the
//! regularized incomplete beta function (DLMF 8.17.1 with Abramowitz & Stegun 26.7.1),
//! `P(T <= -|t|) = I_x(v/2, 1/2)/2` with `x = v/(v + t^2)`, evaluated through
//! [`crate::betainc`] and its inverses. Where `x` is below `2^-60` (or underflows) the leading term
//! of the defining series, `I_x(a, b) = x^a/(a B(a, b)) (1 + O(x))` (DLMF 8.17.7), is evaluated in
//! logarithms; the degrees of freedom of `stdtridf` are found by a bracketed root search on
//! `ln(df)`.

use crate::{betainc, betaincc, betainccinv, betaincinv, lbeta, ndtr, ndtri};

/// Below this `x` the leading term of DLMF 8.17.7 is used (relative correction below `2^-60`).
const SMALL_X: f64 = 8.673617379884035e-19; // 2^-60

/// `ln(a B(a, 1/2))`, as `ln(a + 1/2) + ln B(a + 1, 1/2)` (no cancellation for small `a`).
fn ln_a_beta_half(a: f64) -> f64 {
    (a + 0.5).ln() + lbeta(a + 1.0, 0.5)
}

/// `P(T <= -a)` for `a > 0` and finite `v > 0`: the lower tail, evaluated directly.
fn lower_tail(v: f64, a: f64) -> f64 {
    let half_v = 0.5 * v;
    if a <= v / a {
        // t^2 <= v: z = t^2/(v + t^2) <= 1/2 is the small argument.
        let s = (a / v) * a;
        let z = s / (1.0 + s);
        return 0.5 * betaincc(0.5, half_v, z);
    }
    // t^2 > v: x = v/(v + t^2) < 1/2.
    let q = (v / a) / a;
    let ln_x = if q < SMALL_X {
        // q can be subnormal or zero while x^(v/2) is not negligible (v tiny).
        v.ln() - 2.0 * a.ln()
    } else {
        let x = q / (1.0 + q);
        if x >= SMALL_X {
            return 0.5 * betainc(half_v, 0.5, x);
        }
        q.ln() - q.ln_1p()
    };
    0.5 * (half_v * ln_x - ln_a_beta_half(half_v)).exp()
}

/// Student's t distribution function with `df` degrees of freedom, `P(T <= t)`.
///
/// For `df > 0`: `I_x(df/2, 1/2)/2` with `x = df/(df + t^2)` for `t < 0` and its complement for
/// `t > 0` (DLMF 8.17.1, A&S 26.7.1). The lower tail is evaluated directly, so it keeps its
/// relative accuracy far into the tail. `df = +∞` gives [`ndtr`]. Returns NaN for `df <= 0` or a
/// NaN argument. `t = ±∞` gives 0 or 1, and `t = ±0` gives 1/2.
///
/// `f64` only (there is no double-double version). Tested against mpmath: relative error
/// `1e-12 + 64 ε |ln p|` of the smaller tail `p`, `ε = 2^-52`, plus 4 minimum-subnormal units.
/// The work is that of one [`crate::betainc`].
///
/// # Examples
///
/// ```
/// use tsci_specials::stdtr;
///
/// // One degree of freedom: the Cauchy distribution, 1/2 + atan(t)/π.
/// assert!((stdtr(1.0, 1.0) - 0.75).abs() < 1e-15);
/// assert!((stdtr(10.0, -2.0) - 0.03669401738537018).abs() < 1e-16);
/// ```
pub fn stdtr(df: f64, t: f64) -> f64 {
    if df.is_nan() || t.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if t == 0.0 {
        return 0.5;
    }
    if t.is_infinite() {
        return if t > 0.0 { 1.0 } else { 0.0 };
    }
    if df.is_infinite() {
        return ndtr(t);
    }
    let tail = lower_tail(df, t.abs());
    if t < 0.0 {
        tail
    } else {
        1.0 - tail
    }
}

/// The `t <= 0` with `P(T <= t) = p` for `0 < p <= 1/2` and finite `v > 0`.
fn lower_quantile(v: f64, p: f64) -> f64 {
    let a = 0.5 * v;
    let two_p = 2.0 * p;
    // Leading term of DLMF 8.17.7 inverted: ln x = (ln(2p) + ln(a B(a, 1/2)))/a.
    let ln_x0 = (two_p.ln() + ln_a_beta_half(a)) / a;
    if ln_x0 < SMALL_X.ln() {
        // t = -sqrt(v/x) = -sqrt(v (1 - x)/x); x below 2^-60 makes 1 - x round to 1.
        return -(0.5 * (v.ln() - ln_x0)).exp();
    }
    let x = betaincinv(a, 0.5, two_p);
    if x <= 0.5 {
        let z = 1.0 - x;
        return -(v.sqrt() * (z.sqrt() / x.sqrt()));
    }
    // x > 1/2: z = 1 - x is the small argument, with I_z(1/2, v/2) = 1 - 2p. That probability
    // is exact for p >= 1/4; below, the upper-tail inverse keeps 2p (1 - 2p can round to 1).
    let z = if p >= 0.25 {
        betaincinv(0.5, a, 1.0 - two_p)
    } else {
        betainccinv(0.5, a, two_p)
    };
    -(v.sqrt() * (z / (1.0 - z)).sqrt())
}

/// The inverse of [`stdtr`] in `t`: the `t` with `stdtr(df, t) = p`, for `df > 0` and
/// `0 <= p <= 1`.
///
/// Returns `-∞` at `p = 0`, `+∞` at `p = 1` and `0` at `p = 1/2`; NaN for `df <= 0`, `p`
/// outside `[0, 1]` or a NaN argument. `df = +∞` gives [`ndtri`]. The lower half is
/// `-sqrt(df (1 - x)/x)` with `x = betaincinv(df/2, 1/2, 2p)` (the small one of `x` and `1 - x`
/// is the inverse's result, the other its complement); the upper half is `-stdtrit(df, 1 - p)`,
/// where `1 - p` is exact.
///
/// `f64` only. Tested against mpmath: relative error `1e-12 (1 + κ)`, where
/// `κ = |p/(t f(t))|` (`f` the density, `p` the smaller tail) is the condition number of the
/// quantile, plus 4 minimum-subnormal units. SciPy 1.16.3 returns NaN at `p = 0` and `p = 1`.
/// The work is at most two [`crate::betaincinv`].
///
/// # Examples
///
/// ```
/// use tsci_specials::{stdtr, stdtrit};
///
/// // The two-sided 95% critical value with 10 degrees of freedom.
/// assert!((stdtrit(10.0, 0.975) - 2.2281388519862744).abs() < 1e-14);
/// let t = stdtrit(3.0, 0.01);
/// assert!((stdtr(3.0, t) / 0.01 - 1.0).abs() < 1e-14);
/// ```
pub fn stdtrit(df: f64, p: f64) -> f64 {
    if df.is_nan() || p.is_nan() || df <= 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p == 0.5 {
        return 0.0;
    }
    if df.is_infinite() {
        return ndtri(p);
    }
    if p < 0.5 {
        lower_quantile(df, p)
    } else {
        -lower_quantile(df, 1.0 - p)
    }
}

/// The inverse of [`stdtr`] in the degrees of freedom: the `df > 0` with `stdtr(df, t) = p`.
///
/// `stdtr(df, t)` moves monotonically from 1/2 (`df → 0`) to `ndtr(t)` (`df → ∞`), so a
/// solution exists for `p` strictly between them: for `t < 0`, `ndtr(t) < p < 1/2`, and for
/// `t > 0`, `1/2 < p < ndtr(t)`. At the ends `p = 1/2` gives `0` and `p = ndtr(t)` (as rounded in
/// `f64`) gives `+∞`. Every other `p`, `t = 0`, `t = ±∞` (where `stdtr` does not depend on
/// `df`) and a NaN argument give NaN. SciPy 1.16.3 returns CDFLIB's search bounds there
/// (`1e10`, `-1e100`, or `5` at `t = 0`).
///
/// The root is bracketed on `ln(df)` and refined by the Illinois variant of regula falsi on
/// `ln stdtr(df, -|t|) - ln(p)` (the smaller tail, so the residual keeps its relative accuracy):
/// at most 200 evaluations of [`stdtr`]. `f64` only. Tested against mpmath: backward error
/// `|stdtr(df, t) - p| <= 1e-12 p` of the smaller tail, and forward error
/// `1e-12 (1 + κ)` with `κ = |p/(df ∂p/∂df)|` the condition number.
///
/// # Examples
///
/// ```
/// use tsci_specials::{stdtr, stdtridf};
///
/// let df = stdtridf(0.1, -2.0);
/// assert!((df - 1.767346445815018).abs() < 1e-12);
/// assert!((stdtr(df, -2.0) / 0.1 - 1.0).abs() < 1e-13);
/// ```
pub fn stdtridf(p: f64, t: f64) -> f64 {
    if p.is_nan() || t.is_nan() || !(0.0..=1.0).contains(&p) || t == 0.0 || t.is_infinite() {
        return f64::NAN;
    }
    // Symmetry: P(T <= t) = 1 - P(T <= -t); for t > 0, 1 - p is exact where a solution exists.
    let (p, a) = if t < 0.0 {
        (p, -t)
    } else {
        if p < 0.5 {
            return f64::NAN;
        }
        (1.0 - p, t)
    };
    let limit = ndtr(-a);
    if p == 0.5 {
        return 0.0;
    }
    if p > 0.5 || p < limit {
        return f64::NAN;
    }
    if p == limit {
        return f64::INFINITY;
    }
    df_root(p, a)
}

/// The `df` with `lower_tail(df, a) = p`, for `ndtr(-a) < p < 1/2`.
fn df_root(p: f64, a: f64) -> f64 {
    let ln_p = p.ln();
    // g(u) = ln P(T <= -a; e^u) - ln p decreases from ln(1/(2p)) > 0 (u → -∞) to
    // ln(ndtr(-a)/p) < 0 (u → ∞).
    let g = |u: f64| lower_tail(u.exp(), a).ln() - ln_p;
    let (mut lo, mut hi) = (0.0_f64, 0.0_f64);
    let (mut g_lo, mut g_hi) = (g(lo), g(lo));
    let mut evals = 1;
    if g_lo > 0.0 {
        let mut step = 1.0;
        loop {
            hi = lo + step;
            g_hi = g(hi);
            evals += 1;
            if g_hi <= 0.0 {
                break;
            }
            lo = hi;
            g_lo = g_hi;
            step *= 2.0;
            if hi > 709.0 {
                // stdtr(df, t) is ndtr(t) to working precision beyond df = 1e308.
                return f64::INFINITY;
            }
        }
    } else {
        let mut step = 1.0;
        loop {
            lo = hi - step;
            g_lo = g(lo);
            evals += 1;
            if g_lo > 0.0 {
                break;
            }
            hi = lo;
            g_hi = g_lo;
            step *= 2.0;
            if lo < -745.0 {
                // stdtr(df, t) is 1/2 to working precision below df = 5e-324.
                return 0.0;
            }
        }
    }
    if g_hi == 0.0 {
        return hi.exp();
    }
    // Illinois: regula falsi that halves the retained end's residual when it is kept twice.
    let mut best = if g_lo.abs() < g_hi.abs() {
        (lo, g_lo.abs())
    } else {
        (hi, g_hi.abs())
    };
    let mut side = 0;
    while evals < 200 {
        let u = (lo * g_hi - hi * g_lo) / (g_hi - g_lo);
        let u = if u > lo && u < hi { u } else { 0.5 * (lo + hi) };
        if hi.exp() - lo.exp() <= 2.0 * f64::EPSILON * hi.exp() || u == lo || u == hi {
            break;
        }
        let gu = g(u);
        evals += 1;
        if gu == 0.0 {
            return u.exp();
        }
        if gu.abs() < best.1 {
            best = (u, gu.abs());
        }
        if gu > 0.0 {
            lo = u;
            g_lo = gu;
            if side == 1 {
                g_hi *= 0.5;
            }
            side = 1;
        } else {
            hi = u;
            g_hi = gu;
            if side == -1 {
                g_lo *= 0.5;
            }
            side = -1;
        }
    }
    best.0.exp()
}
