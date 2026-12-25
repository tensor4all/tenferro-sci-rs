//! Inverses in one parameter of the central distributions: `pdtrik`, `bdtrik`,
//! `bdtrin`, `nbdtrik`, `nbdtrin`, `btdtria`, `btdtrib`, `gdtria`, `gdtrix`,
//! `chdtriv` and `fdtridfd` (SciPy 1.16.3's names and argument order), `f64` only.
//!
//! Written independently from the DLMF, not translated from CDFLIB (which SciPy
//! 1.16.3, commit `b9105ccc`, calls for all of them).
//!
//! Every function solves for the smaller of the two tails, `t = min(p, 1 - p)`
//! (`1 - p` is exact for `p >= 1/2`), and no complement of an argument is formed
//! here: the incomplete beta and gamma functions take `x` itself and compute
//! either tail directly.
//!
//! * `gdtria`, `gdtrix`: the quantile of the incomplete gamma function
//!   ([`crate::gammaincinv`], [`crate::gammainccinv`]) divided by the given rate
//!   or point; below `e^-40` from DLMF 8.7.1 in logarithms.
//! * `chdtriv`: `P(v/2, x/2) = p`, which is `2 gdtrib(1/2, p, x)`.
//! * `pdtrik`: `pdtr(k, m) = Q(k + 1, m)` (DLMF 8.4.10, extended in `k`), with
//!   the bracketing of `gdtrib`.
//! * `bdtrik`, `nbdtrik`: `bdtr(k, n, p) = 1 - I_p(k + 1, n - k)` and
//!   `nbdtr(k, n, p) = I_p(n, k + 1)` (DLMF 8.17.5), extended in `k`.
//! * `bdtrin`, `nbdtrin`: the same two identities, solved for `n - k` and `n`.
//! * `btdtria`, `btdtrib`: `I_x(a, b) = p` in one shape.
//! * `fdtridfd`: `fdtr(dfn, dfd, x) = p` in `dfd`, with the search for the smallest
//!   root in the degrees of freedom of the non-central inverses.
//!
//! The roots are bracketed by steps of a factor of 8 (at most 360 evaluations,
//! from the smallest subnormal to the largest number) and refined with
//! Chandrupatla's method (at most 200).

use crate::generic::incomplete_beta::{log_ratio, ratio};
use crate::noncentral_inverses::{smallest_df, SCAN_BOTTOM};
use crate::xsf::cdflib::{find_root_chandrupatla, gamma_shape};

/// Below this a tail holds too few bits, and its logarithm is compared.
const DEEP: f64 = 1e-280;

/// Below this a count `k` is zero: the shape `k + 1` does not change.
const SMALLEST_COUNT: f64 = 1e-17;

/// Smallest positive subnormal.
const TINY: f64 = 5e-324;

/// `value`, but not below `floor`; NaN stays NaN, which `f64::max` would
/// replace by `floor`.
fn floored(value: f64, floor: f64) -> f64 {
    if value < floor {
        floor
    } else {
        value
    }
}

/// `(upper, t)`: whether the smaller tail is `1 - p`, and its value.
pub(crate) fn smaller_tail(p: f64) -> (bool, f64) {
    if p > 0.5 {
        (true, 1.0 - p)
    } else {
        (false, p)
    }
}

/// `ln(F / t)` for `F = I_x(a, b)`, or `1 - I_x(a, b)` if `upper`, `t > 0`.
fn residual(a: f64, b: f64, x: f64, upper: bool, t: f64) -> f64 {
    let value = if t < DEEP && x > 0.0 && x < 1.0 && a > 0.0 && b > 0.0 {
        return floored(log_ratio(a, b, x, upper) - t.ln(), -1e4);
    } else {
        ratio(a, b, x, upper)
    };
    ln_over(value, t)
}

/// `ln(value / t)` for a probability `value` and `t > 0`: `-1e4` at zero, NaN
/// for NaN.
pub(crate) fn ln_over(value: f64, t: f64) -> f64 {
    if value.is_nan() {
        value
    } else if value == 0.0 {
        -1e4
    } else if (value - t).abs() < 0.5 * t {
        ((value - t) / t).ln_1p()
    } else {
        value.ln() - t.ln()
    }
}

/// The zero of an increasing `g` in `[lo, hi]`, searched from `start`: `lo` if
/// `g(lo) >= 0`, `inf` if `g(hi) < 0`, NaN if `g` is NaN.
pub(crate) fn increasing_root(
    g: impl Fn(f64) -> f64,
    lo: f64,
    hi: f64,
    start: f64,
    atol: f64,
) -> f64 {
    let mut x = start;
    let mut value = g(x);
    let up = value < 0.0;
    // 360 factors of 8 span every positive f64.
    for _ in 0..400 {
        if value.is_nan() {
            return f64::NAN;
        }
        if value == 0.0 {
            return x;
        }
        let next = if up {
            (x * 8.0).min(hi)
        } else {
            (x / 8.0).max(lo)
        };
        if next == x {
            return if up { f64::INFINITY } else { lo };
        }
        let other = g(next);
        if other.is_nan() {
            return f64::NAN;
        }
        if (other < 0.0) != up {
            let (a, b, fa, fb) = if up {
                (x, next, value, other)
            } else {
                (next, x, other, value)
            };
            return find_root_chandrupatla(&g, a, b, fa, fb, f64::EPSILON, atol, 200)
                .unwrap_or(f64::NAN);
        }
        x = next;
        value = other;
    }
    f64::NAN
}

/// A shape: the zero of `g` over all positive numbers, `0` below them.
fn shape_root(g: impl Fn(f64) -> f64) -> f64 {
    let root = increasing_root(&g, TINY, f64::MAX, 1.0, 2.0 * TINY);
    if root == TINY && g(TINY) > 0.0 {
        0.0
    } else {
        root
    }
}

/// Number of occurrences `k` with `pdtr(k, m) = p`, that is `Q(k + 1, m) = p`.
///
/// `k` is continuous here. For `0 <= p <= 1` and finite `m >= 0`; other inputs
/// and NaNs return NaN. `p <= e^-m = pdtr(0, m)` returns zero, as in SciPy,
/// and `p = 1` with `m > 0` returns infinity (SciPy: NaN). The result is the
/// shape of an incomplete gamma function minus one, so its error is relative to
/// `k + 1`: near `k = 0` it is absolute. With `b = k + 1`, `t = min(p, 1 - p)`,
/// `K = t / |dQ(b, m)/db|` and `S = m^b e^-m / Gamma(b) / |dQ(b, m)/db|`, the
/// tests bound the absolute error, plus four minimum-subnormal units, by
/// `K (2e-13 + 16 ε abs(ln t)) + 16 ε (S + k + 1)`, `ε = 2^-52`.
///
/// # Examples
/// ```
/// let p = tsci_specials::pdtr(3.0_f64, 2.0);
/// assert!((tsci_specials::pdtrik(p, 2.0) - 3.0).abs() < 1e-12);
/// ```
pub fn pdtrik(p: f64, m: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) || !(m >= 0.0 && m.is_finite()) {
        return f64::NAN;
    }
    if p == 1.0 && m > 0.0 {
        return f64::INFINITY;
    }
    if p <= (-m).exp() {
        return 0.0;
    }
    // Q(b, m) = p: the tail of `gamma_shape` that is Q is the smaller one for p <= 1/2.
    let (complement, t) = smaller_tail(p);
    floored(gamma_shape(1.0, m, t, !complement) - 1.0, 0.0)
}

/// Number of successes `k` with `bdtr(k, n, p) = y`.
///
/// `k` and `n` are continuous here: `bdtr(k, n, p) = 1 - I_p(k + 1, n - k)` for
/// `0 <= k < n`. For `0 <= y <= 1`, `0 <= p <= 1` and finite `n > 0`; other
/// inputs and NaNs return NaN. `y <= (1 - p)^n = bdtr(0, n, p)` returns zero
/// and `y = 1` returns `n`, as in SciPy; `p = 0` returns zero for `y < 1`
/// (SciPy: NaN), and `p = 1` returns `n` for `y > 0` and NaN for `y = 0`, where
/// every `k < n` is a solution. The error is relative to `k + 1`, and with
/// `D = |d bdtr/dk|`, `t = min(y, 1 - y)` and `S = sum |theta d bdtr/d theta| / D`
/// over `p`, `k + 1` and `n - k` (`p` counted as `min(p, 1 - p)`), the tests bound
/// the absolute error, plus four minimum-subnormal units, by
/// `(t / D) (4e-13 + 64 ε abs(ln t)) + 16 ε (S + k + 1)`, `ε = 2^-52`.
///
/// # Examples
/// ```
/// let y = tsci_specials::bdtr(3.0_f64, 10, 0.5);
/// assert!((tsci_specials::bdtrik(y, 10.0, 0.5) - 3.0).abs() < 1e-12);
/// ```
pub fn bdtrik(y: f64, n: f64, p: f64) -> f64 {
    if !(0.0..=1.0).contains(&y) || !(0.0..=1.0).contains(&p) || !(n > 0.0 && n.is_finite()) {
        return f64::NAN;
    }
    if p == 1.0 && y == 0.0 {
        return f64::NAN;
    }
    if y == 1.0 || p == 1.0 {
        return n;
    }
    if y == 0.0 || p == 0.0 {
        return 0.0;
    }
    let (complement, t) = smaller_tail(y);
    // Increasing in k; bdtr is the upper tail of I_p(k + 1, n - k).
    let g = |k: f64, rest: f64| {
        let r = residual(k + 1.0, rest, p, !complement, t);
        if complement {
            -r
        } else {
            r
        }
    };
    let at_zero = g(0.0, n);
    if at_zero.is_nan() {
        return f64::NAN;
    }
    if at_zero >= 0.0 {
        return 0.0;
    }
    let half = 0.5 * n;
    let at_half = g(half, n - half);
    if at_half.is_nan() {
        return f64::NAN;
    }
    if at_half >= 0.0 {
        let lo = SMALLEST_COUNT.min(half);
        let k = increasing_root(|k| g(k, n - k), lo, half, half.min(1.0), 0.0);
        if k <= lo {
            0.0
        } else {
            k
        }
    } else {
        // The root is above n/2: solve for d = n - k, which is then the small shape.
        let lo = (SMALLEST_COUNT * n).max(TINY);
        // Above n = 1e17, `lo` is past one.
        let start = half.min(1.0).max(lo);
        let d = increasing_root(|d| -g(n - d, d), lo, half, start, 2.0 * TINY);
        // `d = half` has the sign of a root, so an infinite `d` is a failure.
        if !d.is_finite() {
            f64::NAN
        } else if d <= lo {
            n
        } else {
            n - d
        }
    }
}

/// Number of failures `k` with `nbdtr(k, n, p) = y`.
///
/// `k` and `n` are continuous here: `nbdtr(k, n, p) = I_p(n, k + 1)`. For
/// `0 <= y <= 1`, `0 <= p <= 1` and finite `n > 0`; other inputs and NaNs return
/// NaN. `y <= p^n = nbdtr(0, n, p)` returns zero. `y = 1` returns infinity for
/// `p < 1` and zero for `p = 1`; `p = 0` returns infinity for `y > 0` and NaN
/// for `y = 0`. SciPy 1.16.3 returns its search bound `1e100` or zero in several
/// of these cases; see `docs/upstream-issues.md`. The error is relative to
/// `k + 1`; the tests bound it as for [`bdtrik`], with `S` over `p`, `n` and
/// `k + 1`.
///
/// # Examples
/// ```
/// let y = tsci_specials::nbdtr(3, 5, 0.5_f64);
/// assert!((tsci_specials::nbdtrik(y, 5.0, 0.5) - 3.0).abs() < 1e-12);
/// ```
pub fn nbdtrik(y: f64, n: f64, p: f64) -> f64 {
    if !(0.0..=1.0).contains(&y) || !(0.0..=1.0).contains(&p) || !(n > 0.0 && n.is_finite()) {
        return f64::NAN;
    }
    if y == 1.0 {
        return if p == 1.0 { 0.0 } else { f64::INFINITY };
    }
    if p == 0.0 {
        return if y == 0.0 { f64::NAN } else { f64::INFINITY };
    }
    if y == 0.0 || p == 1.0 {
        return 0.0;
    }
    let (complement, t) = smaller_tail(y);
    let g = |k: f64| {
        let r = residual(n, k + 1.0, p, complement, t);
        if complement {
            -r
        } else {
            r
        }
    };
    let at_zero = g(0.0);
    if at_zero.is_nan() {
        return f64::NAN;
    }
    if at_zero >= 0.0 {
        return 0.0;
    }
    let k = increasing_root(g, SMALLEST_COUNT, f64::MAX, 1.0, 0.0);
    if k <= SMALLEST_COUNT {
        0.0
    } else {
        k
    }
}

/// Number of trials `n` with `bdtr(k, n, p) = y`.
///
/// `k` and `n` are continuous here, as in [`bdtrik`]: `bdtr(k, n, p) = 1 - I_p(k + 1, n - k)`
/// for `n >= k`, which falls from one at `n = k` to zero as `n` grows, so there is exactly one
/// root. [`bdtr`](crate::bdtr) takes an integer `n` and floors `k`; it gives `y` back only at
/// integers. For finite `k >= 0`, `0 <= y <= 1` and `0 <= p <= 1`; other inputs and NaNs give
/// NaN. For `0 < p < 1`, `y = 1` gives `k` and `y = 0` infinity. At `p = 0` the function is one
/// for every `n`, so every `y` gives NaN (`y = 1`: every `n` solves; `y < 1`: none does). At
/// `p = 1` it is one at `n = k` and zero above: `y = 1` gives `k`, every other `y` NaN. A root
/// above the largest `f64` is returned as infinity.
///
/// Accuracy, tested against mpmath: with `t = min(y, 1 - y)` and `ε = 2^-52`, the result `θ`
/// satisfies `|F(θ) - y| <= t (4e-13 + 64 ε |ln t|) + 8 ε R + 64 · 2^-1074`,
/// `R = min(p, 1 - p) |∂F/∂p| + (k + 1) |∂F/∂k|` at fixed `n - k`, widened by `4 ε θ` and
/// 4 minimum-subnormal units.
///
/// Differences from SciPy 1.16.3 (CDFLIB `cdfbin`): it searches `n` in `[1e-100, 1e100]`, stops
/// at a relative `1e-10`, and returns a number, often a bound, without a solution and at the
/// ends; see `docs/upstream-issues.md`. In particular `bdtrin(1, 0, 1)` is 5 there, its
/// starting point, and NaN here; for `bdtrin(3, 1, 0.5)` it gives 2.5, below `k`.
///
/// There is no limit on the result; to add one: `if n > 1e4 { f64::NAN } else { n }` or
/// `n.min(1e4)` (`min` also turns NaN, no solution, into the limit).
///
/// # Examples
/// ```
/// let y = tsci_specials::bdtr(3.0_f64, 10, 0.5);
/// assert!((tsci_specials::bdtrin(3.0, y, 0.5) - 10.0).abs() < 1e-11);
/// ```
pub fn bdtrin(k: f64, y: f64, p: f64) -> f64 {
    if !(k >= 0.0 && k.is_finite()) || !(0.0..=1.0).contains(&y) || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 || (p == 1.0 && y != 1.0) {
        return f64::NAN;
    }
    if y == 1.0 {
        return k;
    }
    if y == 0.0 {
        return f64::INFINITY;
    }
    let (upper, t) = smaller_tail(y);
    // Solved for d = n - k. bdtr is the upper tail of I_p(k + 1, d), which grows with d.
    k + shape_root(|d| {
        let r = residual(k + 1.0, d, p, !upper, t);
        if upper {
            r
        } else {
            -r
        }
    })
}

/// Number of successes `n` with `nbdtr(k, n, p) = y`.
///
/// `k` and `n` are continuous here, as in [`nbdtrik`]: `nbdtr(k, n, p) = I_p(n, k + 1)`, which
/// falls from one towards `n = 0` to zero as `n` grows, so there is exactly one root; it is
/// [`btdtria`]`(y, k + 1, p)`. [`nbdtr`](crate::nbdtr) takes integers and gives `y` back only
/// there. For finite `k >= 0`, `0 < p < 1` and `0 <= y <= 1`; other inputs and NaNs give NaN.
/// `y = 1` gives zero (the limit) and `y = 0` infinity. `p = 0` and `p = 1` give NaN: the
/// function is then zero, respectively one, for every `n > 0`. A root above the largest `f64`
/// is returned as infinity, one below the smallest subnormal as zero.
///
/// Accuracy, tested against mpmath: as for [`bdtrin`], with `R` over `p` and `k + 1` at fixed
/// `n`.
///
/// Differences from SciPy 1.16.3 (CDFLIB `cdfnbn`): it searches `n` in `[0, 1e100]`, stops at a
/// relative `1e-10`, rejects `y = 1`, and returns a number, often a bound, without a solution;
/// see `docs/upstream-issues.md`. In particular `nbdtrin(1, 0, 0)` is 5 there, its starting
/// point, and NaN here.
///
/// There is no limit on the result; to add one: `if n > 1e4 { f64::NAN } else { n }` or
/// `n.min(1e4)` (`min` also turns NaN, no solution, into the limit).
///
/// # Examples
/// ```
/// let y = tsci_specials::nbdtr(3, 5, 0.5_f64);
/// assert!((tsci_specials::nbdtrin(3.0, y, 0.5) - 5.0).abs() < 1e-11);
/// ```
pub fn nbdtrin(k: f64, y: f64, p: f64) -> f64 {
    if !(k >= 0.0 && k.is_finite()) || !(p > 0.0 && p < 1.0) {
        return f64::NAN;
    }
    btdtria(y, k + 1.0, p)
}

/// Denominator degrees of freedom `dfd` with `fdtr(dfn, dfd, x) = p`; the smallest one where
/// there are two.
///
/// For finite `dfn > 0` and `x > 0` and `0 <= p <= 1`; other inputs and NaNs give NaN, as does
/// `x = 0`, where the function is zero for every `dfd`. `p = 0` gives zero. As `dfd` grows from
/// zero to infinity, [`fdtr`](crate::fdtr) goes from zero to `chdtr(dfn, dfn x)`, which is below
/// one, so `p = 1` gives NaN, as does any `p` that is not reached; `p` equal to the limit at
/// infinity gives infinity unless a finite `dfd` solves.
///
/// For `dfn <= 2` the function increases with `dfd`. For `dfn > 2` and `x < 1 - 2/dfn` it rises
/// above its limit, to a maximum at a `dfd` of the order of `x` or larger, and comes down again,
/// so that a `p` between the two has two roots, and the smaller one is returned. Only one maximum
/// has been observed; there is no proof. For `dfn > 2` the degrees of freedom are therefore
/// scanned upwards, from `min(2^-30, x 2^-20)`, in steps of the factor `2^(1/4)` with a search
/// for extrema, as for [`ncfdtridfd`](crate::ncfdtridfd). Near `x = 1 - 2/dfn` the maximum moves
/// to large `dfd` and exceeds the limit by less than the accuracy of `fdtr`: a `p` in that sliver
/// can give NaN.
///
/// Accuracy, tested against mpmath: with `t = min(p, 1 - p)` and `ε = 2^-52`, the result `θ`
/// satisfies `|F(θ) - p| <= t (4e-13 + 64 ε |ln t|) + 16 ε |x ∂F/∂x| + 64 · 2^-1074`, widened by
/// `4 ε θ` and 4 minimum-subnormal units; where `F` is flat in `θ` the error in `θ` is
/// correspondingly large.
///
/// This is `ncfdtridfd(dfn, p, 0, x)` with the central forward function and a scan that reaches
/// down to the maximum: [`ncfdtridfd`](crate::ncfdtridfd) starts its scan at `2^-30` and misses
/// the roots below it for `x` below about `1e-9`.
///
/// Differences from SciPy 1.16.3 (CDFLIB `cdff`): it searches `dfd` in `[1e-100, 1e100]`,
/// assumes monotonicity, stops at a relative `1e-10`, and returns a bound without a solution.
/// `fdtridfd(1, 0, 0)` is 5 there, its starting point, and NaN here.
///
/// There is no limit on the result; to add one: `if dfd > 1e4 { f64::NAN } else { dfd }` or
/// `dfd.min(1e4)` (`min` also turns NaN, no solution, into the limit).
///
/// # Examples
/// ```
/// use tsci_specials::{fdtr, fdtridfd};
///
/// let p = fdtr(2.0, 5.0, 3.0);
/// assert!((fdtridfd(2.0, p, 3.0) - 5.0).abs() < 1e-11);
/// // Two degrees of freedom give this value; the smaller one is returned.
/// let p = fdtr(10.0, 5.0, 0.1);
/// let dfd = fdtridfd(10.0, p, 0.1);
/// assert!(dfd < 0.125 && (fdtr(10.0, dfd, 0.1) - p).abs() < 1e-14);
/// ```
pub fn fdtridfd(dfn: f64, p: f64, x: f64) -> f64 {
    let positive = |v: f64| v > 0.0 && v.is_finite();
    if !(0.0..=1.0).contains(&p) || !positive(dfn) || !positive(x) {
        return f64::NAN;
    }
    if p == 0.0 {
        return 0.0;
    }
    if p == 1.0 {
        return f64::NAN;
    }
    let y = dfn * x;
    // The maximum is at `dfd >= x` or so; 2^-1070 keeps the points below the first positive.
    let bottom = (x.log2().floor() - 20.0).clamp(-1070.0, SCAN_BOTTOM);
    smallest_df(
        p,
        |dfd| (crate::fdtr(dfn, dfd, x), crate::fdtrc(dfn, dfd, x)),
        (0.0, 1.0),
        limit_at_infinity(dfn, x),
        (dfn <= 2.0).then_some(true),
        bottom,
        dfn.max(y),
    )
}

/// The tails of `chdtr(dfn, dfn x)`, the limit of `fdtr(dfn, dfd, x)` at infinite `dfd`.
fn limit_at_infinity(dfn: f64, x: f64) -> (f64, f64) {
    let y = dfn * x;
    if y >= f64::MIN_POSITIVE {
        return (crate::chdtr(dfn, y), crate::chdtrc(dfn, y));
    }
    // The product holds too few bits, or none, while a tiny `dfn` still gives a limit near one:
    // P(a, z) = z^a / Gamma(a + 1) (1 + O(z)), a = dfn/2, z = dfn x/2.
    let a = 0.5 * dfn;
    let ln_p = a * (dfn.ln() + x.ln() - std::f64::consts::LN_2) - crate::lgam1p(a);
    (ln_p.exp(), -ln_p.exp_m1())
}

/// Shape `a` with `betainc(a, b, x) = p`.
///
/// For `0 <= p <= 1`, finite `b > 0` and `0 <= x <= 1`; other inputs and NaNs
/// return NaN. `I_x(a, b)` falls from one to zero as `a` grows, so `p = 0` or
/// `x = 1` gives infinity and `p = 1` or `x = 0` gives zero; `(p, x) = (0, 0)`
/// and `(1, 1)` hold for every `a` and give NaN. With `D = |dI/da|`,
/// `t = min(p, 1 - p)` and `S = (min(x, 1 - x) dI/dx + b |dI/db|) / D`, the tests
/// bound the absolute error, plus four minimum-subnormal units, by
/// `(t / D) (4e-13 + 64 ε abs(ln t)) + 16 ε (S + a)`, `ε = 2^-52`; a subnormal
/// `t` adds its four units, `4 * 2^-1074 / t`, inside the parentheses.
///
/// # Examples
/// ```
/// // I_x(a, 1) = x^a.
/// assert!((tsci_specials::btdtria(0.125, 1.0, 0.5) - 3.0).abs() < 1e-14);
/// ```
pub fn btdtria(p: f64, b: f64, x: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) || !(0.0..=1.0).contains(&x) || !(b > 0.0 && b.is_finite()) {
        return f64::NAN;
    }
    if (p == 0.0 && x == 0.0) || (p == 1.0 && x == 1.0) {
        return f64::NAN;
    }
    if p == 0.0 || x == 1.0 {
        return f64::INFINITY;
    }
    if p == 1.0 || x == 0.0 {
        return 0.0;
    }
    let (upper, t) = smaller_tail(p);
    shape_root(|a| {
        let r = residual(a, b, x, upper, t);
        if upper {
            r
        } else {
            -r
        }
    })
}

/// Shape `b` with `betainc(a, b, x) = p`.
///
/// For `0 <= p <= 1`, finite `a > 0` and `0 <= x <= 1`; other inputs and NaNs
/// return NaN. `I_x(a, b)` grows from zero to one with `b`, so `p = 0` or
/// `x = 1` gives zero and `p = 1` or `x = 0` gives infinity; `(p, x) = (0, 0)`
/// and `(1, 1)` give NaN. The tests bound the error as for [`btdtria`], with
/// `D = |dI/db|` and `a |dI/da|` in `S`.
///
/// # Examples
/// ```
/// // I_x(1, b) = 1 - (1 - x)^b.
/// assert!((tsci_specials::btdtrib(1.0, 0.875, 0.5) - 3.0).abs() < 1e-14);
/// ```
pub fn btdtrib(a: f64, p: f64, x: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) || !(0.0..=1.0).contains(&x) || !(a > 0.0 && a.is_finite()) {
        return f64::NAN;
    }
    if (p == 0.0 && x == 0.0) || (p == 1.0 && x == 1.0) {
        return f64::NAN;
    }
    if p == 0.0 || x == 1.0 {
        return 0.0;
    }
    if p == 1.0 || x == 0.0 {
        return f64::INFINITY;
    }
    let (upper, t) = smaller_tail(p);
    shape_root(|b| {
        let r = residual(a, b, x, upper, t);
        if upper {
            -r
        } else {
            r
        }
    })
}

/// `y / divisor` with `P(shape, y) = p`, for finite `shape > 0` and
/// `divisor >= 0`.
fn quantile_over(p: f64, shape: f64, divisor: f64) -> f64 {
    if p == 0.0 {
        return 0.0 / divisor;
    }
    if p == 1.0 {
        return f64::INFINITY / divisor;
    }
    let (upper, t) = smaller_tail(p);
    if shape < 2.0 {
        // DLMF 8.7.1: P(b, y) = y^b / Gamma(b + 1) (1 + O(y)). Below e^-40 the
        // neglected term is under one rounding error, and `y` itself may
        // underflow while its quotient is large.
        let ln_p = if upper { (-t).ln_1p() } else { p.ln() };
        let ln_y = (ln_p + crate::lgam1p(shape)) / shape;
        if ln_y < -40.0 {
            return (ln_y - divisor.ln()).exp();
        }
    }
    let y = if upper {
        crate::gammainccinv(shape, t)
    } else {
        crate::gammaincinv(shape, p)
    };
    y / divisor
}

/// Rate `a` with `gdtr(a, b, x) = p`, that is `P(b, a x) = p`.
///
/// For `0 <= p <= 1`, finite `b > 0` and `x >= 0`; other inputs and NaNs return
/// NaN. `p = 0` gives zero and `p = 1` infinity; `x = 0` gives infinity and
/// `x = inf` zero for `p` inside `(0, 1)`; `(p, x) = (0, 0)` and `(1, inf)` give
/// NaN. SciPy 1.16.3 returns NaN at `p = 1`. Evaluates
/// `gammaincinv(b, p) / x`, or `gammainccinv(b, 1 - p) / x` above one half.
/// With `y = a x`, `t = min(p, 1 - p)` and `K = t / (y^b e^-y / Gamma(b))`, the
/// tests bound the relative error, plus four minimum-subnormal units, by
/// `K (2e-13 + 16 ε abs(ln t)) + 32 ε`, `ε = 2^-52`.
///
/// # Examples
/// ```
/// // Shape one is the exponential distribution.
/// let p = 1.0 - (-2.0_f64).exp();
/// assert!((tsci_specials::gdtria(p, 1.0, 4.0) - 0.5).abs() < 1e-14);
/// ```
pub fn gdtria(p: f64, b: f64, x: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) || !(b > 0.0 && b.is_finite()) || x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    quantile_over(p, b, x)
}

/// Point `x` with `gdtr(a, b, x) = p`, that is `P(b, a x) = p`: the gamma
/// quantile with rate `a` and shape `b`.
///
/// For `a > 0`, finite `b > 0` and `0 <= p <= 1`; other inputs and NaNs return
/// NaN. `p = 0` gives zero and `p = 1` infinity (SciPy: NaN); an infinite rate
/// gives zero, as in SciPy. Accuracy is that of [`gdtria`].
///
/// # Examples
/// ```
/// let p = 1.0 - (-2.0_f64).exp();
/// assert!((tsci_specials::gdtrix(0.5, 1.0, p) - 4.0).abs() < 1e-13);
/// ```
pub fn gdtrix(a: f64, b: f64, p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) || !(b > 0.0 && b.is_finite()) || a.is_nan() || a <= 0.0 {
        return f64::NAN;
    }
    quantile_over(p, b, a)
}

/// Degrees of freedom `v` with `chdtr(v, x) = p`, that is `P(v/2, x/2) = p`.
///
/// `x` is the point and `p` the lower tail, as in SciPy. It is
/// `2 gdtrib(1/2, p, x)`, with [`crate::gdtrib`]'s conventions and bound:
/// NaN for `p` outside `[0, 1]`, negative or infinite `x`, and NaNs; `x = 0`
/// gives zero (NaN if also `p = 0`); for `x > 0`, `p = 0` gives infinity and
/// `p = 1` zero.
///
/// # Examples
/// ```
/// let p = tsci_specials::chdtr(3.0_f64, 2.0);
/// assert!((tsci_specials::chdtriv(p, 2.0) - 3.0).abs() < 1e-13);
/// ```
pub fn chdtriv(p: f64, x: f64) -> f64 {
    2.0 * crate::gdtrib(0.5, p, x)
}

#[cfg(test)]
mod tests {
    use super::floored;

    #[test]
    fn floored_keeps_nan() {
        assert!(floored(f64::NAN, -1e4).is_nan());
        assert!(floored(f64::NAN, 0.0).is_nan());
        assert_eq!(floored(f64::NEG_INFINITY, -1e4), -1e4);
        assert_eq!(floored(-0.5, 0.0), 0.0);
        assert_eq!(floored(2.0, 0.0), 2.0);
        assert_eq!(floored(f64::INFINITY, 0.0), f64::INFINITY);
    }
}
