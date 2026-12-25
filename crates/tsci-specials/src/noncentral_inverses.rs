//! Inverses of the non-central distribution functions: `chndtrix`, `chndtridf`, `chndtrinc`,
//! `nctdtrit`, `nctdtridf`, `nctdtrinc`, `ncfdtri`, `ncfdtridfd`, `ncfdtridfn` and
//! `ncfdtrinc` (SciPy 1.16.3's names and argument order), `f64` only.
//!
//! Written independently, not translated from CDFLIB or Boost (which SciPy 1.16.3, commit
//! `b9105ccc`, calls for them). Each function solves `F(theta) = p` for one argument `theta`
//! of [`chndtr`](crate::chndtr), [`nctdtr`] or [`ncfdtr`](crate::ncfdtr).
//!
//! # Method
//!
//! The equation is solved on the smaller tail `t = min(p, 1 - p)` (`1 - p` is exact for
//! `p >= 1/2`), which the forward functions compute directly, with the residual `ln(F/t)` and
//! the root finder of the parameter inverses (bracketing by factors of 8, then
//! Chandrupatla's method). A root that may have either sign (`t`, and `nc` of the t
//! distribution) is solved in its magnitude, on the side that the value at zero gives.
//!
//! # Several roots in the degrees of freedom
//!
//! The t and F distribution functions are not monotone in their degrees of freedom: for
//! `nctdtridf`, `ncfdtridfd` and `ncfdtridfn` an equation can have several roots (up to four
//! have been observed; there is no proof that there are no more). The **smallest** one is
//! returned. Except where the function is known to be monotone (`t > 0, nc <= 2` and
//! `t < 0, nc >= -2` for `nctdtridf`; `dfn <= 2, nc <= 2` for `ncfdtridfd`), the degrees of
//! freedom are scanned upwards in steps of the factor `2^(1/4)`. A sign change of `F - p`
//! between two points brackets a root, and three points whose middle one is closest to zero
//! without reaching it start a golden-section search for an extremum between them, which finds
//! pairs of roots inside one step.
//!
//! The scanned range follows the arguments. It starts at `2^-30`, or `2^20` below the smallest
//! `df` at which the arguments put a feature, if that is lower (not below `2^-1070`):
//! `(t/max(1, |nc|))^2` for `nctdtridf`, `min(1, dfn, dfn f/max(dfn, nc))` for `ncfdtridfd`,
//! `min(1, dfd)/max(1, f)` for `ncfdtridfn`. It ends at `2^20 s^2`, clamped to
//! `[2^30, 2^100]`, or at `2^20 s` up to `2^1020` if that is larger, where `s` is the largest of
//! the arguments that shape the function. Below and above the scanned range the function is
//! taken to be monotone. At moderate arguments a full scan is 242 to 522 forward evaluations,
//! and a call without a solution takes up to about 200 ms; at extreme arguments the scan has up
//! to about 8400 points, which are cheap there (under 10 ms in all). A root inside the range
//! costs less.
//!
//! The scan is not exhaustive: **roots that are close to each other can be passed over**, when
//! the function has two extrema within about one step, and then a larger root, or NaN, is
//! returned. Every returned value solves the equation to the accuracy below.
//!
//! # Conventions
//!
//! * No solution: NaN. Every value solves: NaN. The exception is `chndtrix` at `df = 0`, where the
//!   distribution has a point mass at zero and the quantile is returned: zero for `p` up to the
//!   mass.
//! * `p = 0` or `p = 1`: the limit of the unknown at which `F` tends to `p`, and NaN if `p`
//!   is not reached even as a limit. The same holds where `p` is the value of `F` at an end of
//!   the unknown's range (`nc = 0`, `df -> 0`, `df -> inf`). Where no root is found for
//!   `0 < p < 1` and the value of `F` at such an end agrees with `p` within the bound below,
//!   plus `2 ε` above one half, that end (zero or infinity) is returned. Above one half `p`
//!   within `2 ε` of the computed `F` there also counts.
//! * NaN arguments and arguments outside the domain of the forward function: NaN. So are
//!   infinite arguments, except the degrees of freedom of the t distribution, where the
//!   limit is the normal distribution.
//! * A root beyond the largest `f64` is returned as infinity, one below the smallest
//!   subnormal as zero.
//! * There are no search limits and no limit parameter. A caller who wants one adds it, for
//!   example `if nc > 1e4 { f64::NAN } else { nc }` or `nc.min(1e4)` (note that `min` turns
//!   NaN into the limit).
//!
//! Some of the parameter inverses of the central distributions differ from this: they return
//! zero, as SciPy does, in a few cases without a solution ([`pdtrik`](crate::pdtrik) for
//! `p < e^-m`, [`bdtrik`](crate::bdtrik) for `y < (1 - p)^n` and for `p = 0` with
//! `0 < y < 1`, [`nbdtrik`](crate::nbdtrik) for `y < p^n`, [`chdtriv`](crate::chdtriv) for
//! `x = 0` with `p > 0`).
//!
//! # Accuracy
//!
//! With `E = t (c0 + c1 ε |ln t|) + 8 ε |x ∂F/∂x| + 64 · 2^-1074`, `ε = 2^-52`, where `x` is
//! the rounded argument of the forward function (both `t` and `nc` for the t distribution) and
//! `(c0, c1)` is `(5e-13, 64)` for the chi-square, `(8e-13, 128)` for the F and
//! `(2e-13, 64)` for the t distribution, the result `theta` satisfies `|F(theta) - p| <= E`,
//! widened by `4 ε |theta|` and 4 minimum-subnormal units. To first order the relative error
//! is `E / |theta ∂F/∂theta|`. It is large where `F` is flat, for instance next to an extremum
//! in the degrees of freedom. Tested against mpmath.

use crate::noncentral::{chndtr_tails, ncfdtr_tails};
use crate::parameter_inverses::{increasing_root, ln_over, smaller_tail};
use crate::xsf::cdflib::find_root_chandrupatla;
use crate::{
    chdtr, chdtrc, chdtriv, gammainccinv, gammaincinv, lgam1p, nctdtr, ndtr, ndtri, stdtrit,
};

/// Smallest positive subnormal.
const TINY: f64 = 5e-324;

/// The lower end of the scan of the degrees of freedom, `log2`.
pub(crate) const SCAN_BOTTOM: f64 = -30.0;

/// The lowest start of a scan, `log2`: the points below it are still distinct.
const SCAN_FLOOR: f64 = -1070.0;

/// Below this a product or quotient of two arguments holds too few bits, or none.
const SHORT_PRODUCT: f64 = 1e-290;

/// Steps of the scan in a factor of two.
const SCAN_STEPS: f64 = 4.0;

/// The smaller tail of the wanted probability.
#[derive(Clone, Copy)]
struct Target {
    upper: bool,
    t: f64,
}

impl Target {
    /// For `0 < p < 1`.
    fn new(p: f64) -> Self {
        let (upper, t) = smaller_tail(p);
        Target { upper, t }
    }

    /// `ln(F/t)` in the smaller tail, signed so that it increases with `F`: zero where
    /// `F = p`. `tails` is `(F, 1 - F)`.
    fn gap(self, tails: (f64, f64)) -> f64 {
        if self.upper {
            -ln_over(tails.1, self.t)
        } else {
            ln_over(tails.0, self.t)
        }
    }
}

/// The zero of an increasing `g` over the positive numbers: `0` below them, infinity above.
fn positive_root(g: impl Fn(f64) -> f64) -> f64 {
    let root = increasing_root(&g, TINY, f64::MAX, 1.0, 2.0 * TINY);
    if root == TINY && g(TINY) > 0.0 {
        0.0
    } else {
        root
    }
}

/// The zero of an increasing `g` over all numbers, from its value at zero.
fn signed_root(g: impl Fn(f64) -> f64) -> f64 {
    let at_zero = g(0.0);
    if at_zero.is_nan() {
        f64::NAN
    } else if at_zero == 0.0 {
        0.0
    } else if at_zero < 0.0 {
        positive_root(g)
    } else {
        -positive_root(|m| -g(-m))
    }
}

/// `(ndtr(z), ndtr(-z))`.
fn normal_tails(z: f64) -> (f64, f64) {
    (ndtr(z), ndtr(-z))
}

/// `(c0, c1)` of the documented bounds, for the chi-square, F and t distributions.
const CHNDTR_BOUND: (f64, f64) = (5e-13, 64.0);
const NCFDTR_BOUND: (f64, f64) = (8e-13, 128.0);
const NCTDTR_BOUND: (f64, f64) = (2e-13, 64.0);

/// `root`, unless it is NaN and `p`, `0 < p < 1`, is the value of `F` at an end of the unknown's
/// range within the bound: then that end. `ends` are the unknown and the tails `(F, 1 - F)`
/// there, the first that agrees being taken. Above one half `p` may carry the rounding of the
/// forward function, `2 ε`: in the upper tail, or against `F` itself, whose directly computed
/// value need not be one minus the upper tail to the last bit.
fn or_end(root: f64, p: f64, bound: (f64, f64), ends: &[(f64, (f64, f64))]) -> f64 {
    if !root.is_nan() {
        return root;
    }
    let (upper, t) = smaller_tail(p);
    let rounding = if upper { 2.0 * f64::EPSILON } else { 0.0 };
    let tolerance = t * (bound.0 + bound.1 * f64::EPSILON * t.ln().abs()) + 64.0 * TINY + rounding;
    ends.iter()
        .find(|(_, tails)| {
            let tail = if upper { tails.1 } else { tails.0 };
            (tail - t).abs() <= tolerance || (upper && (tails.0 - p).abs() <= rounding)
        })
        .map_or(f64::NAN, |end| end.0)
}

/// The start of a scan, `log2`, for a distribution function whose features in the degrees of
/// freedom are at `2^core` or above.
fn scan_start(core: f64) -> f64 {
    (core.floor() - 20.0).clamp(SCAN_FLOOR, SCAN_BOTTOM)
}

/// The tails of the limit of `ncfdtr(dfn, dfd, nc, f)` at infinite `dfd`, which is
/// `chndtr(dfn f, dfn, nc)`, also where `dfn f` is outside the range of `f64`.
fn limit_at_infinite_dfd(dfn: f64, nc: f64, f: f64) -> (f64, f64) {
    let x = dfn * f;
    if x.is_infinite() {
        // The normal limit, in units of dfn: the mean is 1 + r and the variance
        // (2 + 4r)/dfn, r = nc/dfn.
        let r = nc / dfn;
        return normal_tails((f - 1.0 - r) * (0.25 * dfn / (r + 0.5)).sqrt());
    }
    if x >= SHORT_PRODUCT {
        return chndtr_tails(x, dfn, nc);
    }
    // The first term of the mixture, exp(-nc/2) y^a / Gamma(a + 1) (1 + O(y)) with a = dfn/2
    // and y = x/2, in logarithms of the two factors.
    let ln_y = dfn.ln() + f.ln() - core::f64::consts::LN_2;
    let ln_p = dfn * (0.5 * ln_y) - lgam1p(0.5 * dfn) - 0.5 * nc;
    (ln_p.exp(), -ln_p.exp_m1())
}

/// The tails of the limit of `ncfdtr(dfn, dfd, nc, f)` at infinite `dfn`, which is
/// `chdtrc(dfd, dfd / f)`, also where `dfd / f` is below the range of `f64`.
fn limit_at_infinite_dfn(dfd: f64, f: f64) -> (f64, f64) {
    let x = dfd / f;
    if x >= SHORT_PRODUCT {
        return (chdtrc(dfd, x), chdtr(dfd, x));
    }
    // The lower tail at x is y^a / Gamma(a + 1), a = dfd/2 and y = x/2.
    let ln_y = dfd.ln() - f.ln() - core::f64::consts::LN_2;
    let ln_q = dfd * (0.5 * ln_y) - lgam1p(0.5 * dfd);
    (-ln_q.exp_m1(), ln_q.exp())
}

/// The smallest `u > 0` with `F(u) = p`, `0 < p < 1`, where `u` is a number of degrees of
/// freedom, `tails(u) = (F, 1 - F)`, and `zero` and `infinity` are the tails of the limits.
/// `monotone` is the direction of `F` where it is known. `bottom <= SCAN_BOTTOM` is the start of
/// the scan, `log2`, and `scale` sets its end.
pub(crate) fn smallest_df(
    p: f64,
    tails: impl Fn(f64) -> (f64, f64),
    zero: (f64, f64),
    infinity: (f64, f64),
    monotone: Option<bool>,
    bottom: f64,
    scale: f64,
) -> f64 {
    let target = Target::new(p);
    let (start, end) = (target.gap(zero), target.gap(infinity));
    if start.is_nan() || end.is_nan() {
        return f64::NAN;
    }
    if start == 0.0 {
        return 0.0;
    }
    // h is negative towards u = 0; its first zero is wanted.
    let sign = if start < 0.0 { 1.0 } else { -1.0 };
    let h = |u: f64| sign * target.gap(tails(u));
    let end = if end == 0.0 { 0.0 } else { sign * end };
    if let Some(increasing) = monotone {
        return if end == 0.0 {
            f64::INFINITY
        } else if end < 0.0 || increasing != (sign > 0.0) {
            f64::NAN
        } else {
            positive_root(h)
        };
    }
    // Twice the exponent of the scale up to 2^100, the exponent itself beyond.
    let octaves = scale.max(1.0).log2();
    let top = (20.0 + 2.0 * octaves)
        .clamp(30.0, 100.0)
        .max((20.0 + octaves).min(1020.0));
    match scan(&h, bottom, top) {
        Scan::Root(u) => u,
        Scan::None(last) => {
            if end > 0.0 {
                increasing_root(h, last, f64::MAX, last, 2.0 * TINY)
            } else if end == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        }
    }
}

enum Scan {
    /// The smallest root, or NaN from the function.
    Root(f64),
    /// No root up to this point.
    None(f64),
}

/// The first zero of `h`, negative towards zero, from `2^bottom` to `2^top`; see the module docs.
fn scan(h: &impl Fn(f64) -> f64, bottom: f64, top: f64) -> Scan {
    let point = |k: i32| (bottom + f64::from(k) / SCAN_STEPS).exp2();
    let steps = ((top - bottom) * SCAN_STEPS).ceil() as i32;
    let bottom = point(0);
    let at_bottom = h(bottom);
    if at_bottom.is_nan() {
        return Scan::Root(f64::NAN);
    }
    if at_bottom >= 0.0 {
        let root = increasing_root(h, TINY, bottom, bottom, 2.0 * TINY);
        return Scan::Root(if root == TINY && h(TINY) >= 0.0 {
            0.0
        } else {
            root
        });
    }
    let refine = |a: f64, fa: f64, b: f64, fb: f64| {
        Scan::Root(
            find_root_chandrupatla(h, a, b, fa, fb, f64::EPSILON, 2.0 * TINY, 200)
                .unwrap_or(f64::NAN),
        )
    };
    let mut before = (point(-1), h(point(-1)));
    let mut previous = (bottom, at_bottom);
    for k in 1..=steps {
        let u = point(k);
        let value = h(u);
        if value.is_nan() {
            return Scan::Root(f64::NAN);
        }
        // A maximum of h near the middle point that may reach zero: its height above the
        // middle sample is of the order of the differences to the neighbours.
        let rise = (previous.1 - before.1).max(previous.1 - value);
        if previous.1 >= before.1 && previous.1 >= value && -previous.1 < 2.0 * rise {
            match maximum(h, before.0, u) {
                Some((peak, at_peak)) if at_peak >= 0.0 => {
                    return refine(before.0, before.1, peak, at_peak);
                }
                Some(_) => {}
                None => return Scan::Root(f64::NAN),
            }
        }
        if value >= 0.0 {
            return refine(previous.0, previous.1, u, value);
        }
        before = previous;
        previous = (u, value);
    }
    Scan::None(previous.0)
}

/// Golden-section search in `ln u` for the maximum of `h` in `[a, b]`: the first point where
/// `h >= 0`, else the largest value found. `None` for a NaN.
fn maximum(h: &impl Fn(f64) -> f64, a: f64, b: f64) -> Option<(f64, f64)> {
    const RATIO: f64 = 0.618_033_988_749_894_8;
    let eval = |x: f64| {
        let u = x.exp();
        (u, h(u))
    };
    let (mut lo, mut hi) = (a.ln(), b.ln());
    let mut left = hi - RATIO * (hi - lo);
    let mut right = lo + RATIO * (hi - lo);
    let (mut at_left, mut at_right) = (eval(left), eval(right));
    // The width falls from below 0.35 to below 1e-8.
    for _ in 0..36 {
        for point in [at_left, at_right] {
            if point.1.is_nan() {
                return None;
            }
            if point.1 >= 0.0 {
                return Some(point);
            }
        }
        if at_left.1 >= at_right.1 {
            hi = right;
            right = left;
            at_right = at_left;
            left = hi - RATIO * (hi - lo);
            at_left = eval(left);
        } else {
            lo = left;
            left = right;
            at_left = at_right;
            right = lo + RATIO * (hi - lo);
            at_right = eval(right);
        }
    }
    Some(if at_left.1 >= at_right.1 {
        at_left
    } else {
        at_right
    })
}

/// `x` is a probability.
fn probability(x: f64) -> bool {
    (0.0..=1.0).contains(&x)
}

/// Finite and not negative.
fn non_negative(x: f64) -> bool {
    x >= 0.0 && x.is_finite()
}

/// Finite and positive.
fn positive(x: f64) -> bool {
    x > 0.0 && x.is_finite()
}

/// The `x` with `chndtr(x, df, nc) = p`: the quantile of the non-central chi-square
/// distribution.
///
/// For `0 <= p <= 1` and finite `df, nc >= 0`; other inputs and NaNs give NaN. `p = 0` gives zero
/// and `p = 1` infinity, except as follows.
///
/// At `df = 0` the distribution has the mass `exp(-nc/2)` at zero, so the quantile (the smallest
/// `x` whose cumulative probability reaches `p`) is zero for `p` up to the mass; at `nc = 0` the
/// mass is one, and every `p`, one included, gives zero. [`chndtr`](crate::chndtr) returns
/// `chndtr(0, 0, nc) = 0` there, in this crate as in SciPy, so putting the result back does not
/// give `p`.
///
/// `nc = 0` is twice [`gammaincinv`](crate::gammaincinv).
/// Accuracy, tested against mpmath: with `t = min(p, 1 - p)` and `ε = 2^-52`, the result
/// `θ` satisfies `|F(θ) - p| <= t (5e-13 + 64 ε |ln t|) + 8 ε |x ∂F/∂x| + 64 · 2^-1074`
/// (`x` the point), widened by `4 ε |θ|` and 4 minimum-subnormal units; where `F` is flat in
/// `θ` the error in `θ` is correspondingly large.
///
/// Differences from SciPy 1.16.3 (CDFLIB): it clamps `nc` to `1e9`, returns zero or NaN for
/// several deep tails, and accepts `p` only up to `1 - 1e-16`.
///
/// There is no limit on `x` or `nc`; to add one: `if x > 1e100 { f64::NAN } else { x }`.
///
/// At the ends SciPy gives NaN for `p = 1` (here infinity, or zero at `df = nc = 0`), and at
/// `df = 0` below the mass it returns a tiny positive number (`5.7e-51` for `chndtrix(0.3, 0, 2)`;
/// here zero).
///
/// A root above the largest `f64` is returned as infinity, one below the smallest subnormal as
/// zero.
///
/// # Examples
/// ```
/// use tsci_specials::{chndtr, chndtrix};
///
/// let p = chndtr(3.0, 2.0, 1.0);
/// assert!((chndtrix(p, 2.0, 1.0) - 3.0).abs() < 1e-13);
/// ```
pub fn chndtrix(p: f64, df: f64, nc: f64) -> f64 {
    if !probability(p) || !non_negative(df) || !non_negative(nc) {
        return f64::NAN;
    }
    if p == 0.0 {
        return 0.0;
    }
    // At `df = 0` the quantile is zero up to the mass at zero, compared on the smaller tail.
    // `p = 1` is above it for `nc > 0`, however small.
    if df == 0.0 {
        let up_to_mass = if p <= 0.5 {
            p <= (-0.5 * nc).exp()
        } else {
            nc == 0.0 || (p < 1.0 && 1.0 - p >= -(-0.5 * nc).exp_m1())
        };
        if up_to_mass {
            return 0.0;
        }
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    // Half of such a df is not representable; the quantile is below the smallest number.
    if nc == 0.0 && df < 2.0 * f64::MIN_POSITIVE {
        return 0.0;
    }
    let target = Target::new(p);
    if nc == 0.0 {
        return 2.0
            * if target.upper {
                gammainccinv(0.5 * df, target.t)
            } else {
                gammaincinv(0.5 * df, p)
            };
    }
    positive_root(|x| target.gap(chndtr_tails(x, df, nc)))
}

/// The degrees of freedom `df` with `chndtr(x, df, nc) = p`. `x` is the point, `p` the lower
/// tail.
///
/// For `0 <= p <= 1`, finite `x > 0` and finite `nc >= 0`; other inputs and NaNs give NaN, as does
/// `x = 0`, where the function is zero for every `df`. `chndtr` falls from `chndtr(x, 0, nc)` to
/// zero as `df` grows: `p = 0` gives infinity, `p` equal to the value at `df = 0` gives zero, and a
/// larger `p` has no solution (NaN). `nc = 0` is [`chdtriv`](crate::chdtriv). Accuracy, tested
/// against mpmath: with `t = min(p, 1 - p)` and `ε = 2^-52`, the result `θ` satisfies
/// `|F(θ) - p| <= t (5e-13 + 64 ε |ln t|) + 8 ε |x ∂F/∂x| + 64 · 2^-1074` (`x` the point), widened
/// by `4 ε |θ|` and 4 minimum-subnormal units; where `F` is flat in `θ` the error in `θ` is
/// correspondingly large.
///
/// Where no root is found and `p` agrees with the value of `F` at an end of the unknown's range
/// within the bound above, plus `2 ε` above one half, that end (zero or infinity) is returned.
/// So the value that the forward function returns at an end gives that end, or a root.
///
/// Differences from SciPy 1.16.3 (CDFLIB): it searches `df` in `[1e-300, 1e300]` and returns
/// the bound where there is no solution, returns `5` where every `df` solves
/// (`chndtridf(0, 0, 1)`), clamps `nc` to `1e9`, and is wrong for some deep tails.
///
/// Without a solution the result is NaN, whereas the central `pdtrik`, `bdtrik`, `nbdtrik`
/// and `chdtriv` return zero in a few such cases, as SciPy does.
///
/// There is no limit on the result; to add one: `if df > 1e10 { f64::NAN } else { df }` or
/// `df.min(1e10)` (`min` also turns NaN, no solution, into the limit).
///
/// At the ends SciPy gives about `395` for `chndtridf(3, 0, 1)` (here infinity) and `1e-300`
/// for `chndtridf(3, 1, 1)` (here NaN).
///
/// A root above the largest `f64` is returned as infinity, one below the smallest subnormal as
/// zero.
///
/// # Examples
/// ```
/// use tsci_specials::{chndtr, chndtridf};
///
/// let p = chndtr(3.0, 2.0, 1.0);
/// assert!((chndtridf(3.0, p, 1.0) - 2.0).abs() < 1e-13);
/// assert!(chndtridf(3.0, 0.99, 1.0).is_nan());
/// ```
pub fn chndtridf(x: f64, p: f64, nc: f64) -> f64 {
    if !probability(p) || !positive(x) || !non_negative(nc) {
        return f64::NAN;
    }
    if nc == 0.0 {
        return chdtriv(p, x);
    }
    if p == 0.0 {
        return f64::INFINITY;
    }
    if p == 1.0 {
        return f64::NAN;
    }
    let target = Target::new(p);
    let zero = chndtr_tails(x, 0.0, nc);
    let gap = target.gap(zero);
    if gap == 0.0 {
        return 0.0;
    }
    let root = if gap > 0.0 {
        positive_root(|df| -target.gap(chndtr_tails(x, df, nc)))
    } else {
        f64::NAN
    };
    or_end(root, p, CHNDTR_BOUND, &[(0.0, zero)])
}

/// The non-centrality `nc` with `chndtr(x, df, nc) = p`.
///
/// For `0 <= p <= 1`, finite `x > 0` and finite `df >= 0`; other inputs and NaNs give NaN, as does
/// `x = 0`, where the function is zero for every `nc`. `chndtr` falls from `chdtr(df, x)` to zero
/// as `nc` grows: `p = 0` gives infinity, `p = chdtr(df, x)` gives zero, and a larger `p` has no
/// solution (NaN). `p = 1` is NaN unless `df = 0` (then zero). Above `nc` near `1e30` the function
/// jumps from one to zero between neighbouring numbers, and the result is the number at the jump.
/// Accuracy, tested against mpmath: with `t = min(p, 1 - p)` and `ε = 2^-52`, the result `θ`
/// satisfies `|F(θ) - p| <= t (5e-13 + 64 ε |ln t|) + 8 ε |x ∂F/∂x| + 64 · 2^-1074` (`x` the
/// point), widened by `4 ε |θ|` and 4 minimum-subnormal units; where `F` is flat in `θ` the error
/// in `θ` is correspondingly large.
///
/// Where no root is found and `p` agrees with the value of `F` at an end of the unknown's range
/// within the bound above, plus `2 ε` above one half, that end (zero or infinity) is returned.
/// So the value that the forward function returns at an end gives that end, or a root.
///
/// Differences from SciPy 1.16.3 (CDFLIB): it searches `nc` in `[0, 1e9]` and returns the bound
/// where there is no solution or the root is beyond it, returns `5` for `chndtrinc(0, 1, 0)` (every
/// `nc` solves), and is wrong for some deep tails. To limit `nc` as SciPy does, use
/// `if nc > 1e9 { f64::NAN } else { nc }` or `nc.min(1e9)` (`min` also turns NaN, no solution, into
/// the limit).
///
/// Without a solution the result is NaN, whereas the central `pdtrik`, `bdtrik`, `nbdtrik`
/// and `chdtriv` return zero in a few such cases, as SciPy does.
///
/// At the ends SciPy gives about `395` for `chndtrinc(3, 2, 0)` (here infinity) and `0` for
/// `chndtrinc(3, 2, 1)` (here NaN).
///
/// A root above the largest `f64` is returned as infinity, one below the smallest subnormal as
/// zero.
///
/// # Examples
/// ```
/// use tsci_specials::{chndtr, chndtrinc};
///
/// let p = chndtr(3.0, 2.0, 1.0);
/// assert!((chndtrinc(3.0, 2.0, p) - 1.0).abs() < 1e-13);
/// let nc = chndtrinc(3.0, 2.0, 1e-300);
/// assert!(if nc > 1e3 { f64::NAN } else { nc }.is_nan());
/// ```
pub fn chndtrinc(x: f64, df: f64, p: f64) -> f64 {
    if !probability(p) || !positive(x) || !non_negative(df) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::INFINITY;
    }
    if p == 1.0 {
        return if df == 0.0 { 0.0 } else { f64::NAN };
    }
    let target = Target::new(p);
    let zero = chndtr_tails(x, df, 0.0);
    let gap = target.gap(zero);
    if gap == 0.0 {
        return 0.0;
    }
    let root = if gap > 0.0 {
        positive_root(|nc| -target.gap(chndtr_tails(x, df, nc)))
    } else {
        f64::NAN
    };
    or_end(root, p, CHNDTR_BOUND, &[(0.0, zero)])
}

/// `(P(T <= t), P(T > t))`; only the requested one is computed, the other is a placeholder.
fn t_tails(df: f64, nc: f64, t: f64, upper: bool) -> (f64, f64) {
    if upper {
        (f64::NAN, nctdtr(df, -nc, -t))
    } else {
        (nctdtr(df, nc, t), f64::NAN)
    }
}

/// The `t` with `nctdtr(df, nc, t) = p`: the quantile of the non-central t distribution.
///
/// For `0 <= p <= 1`, `df > 0` (infinite: the normal distribution) and finite `nc`; other inputs
/// and NaNs give NaN. `p = 0` gives `-inf` and `p = 1` gives `+inf`. A quantile beyond the largest
/// `f64` (small `df`) is infinite, one below the smallest subnormal is zero. `nc = 0` is
/// [`stdtrit`](crate::stdtrit). Accuracy, tested against mpmath: with `t = min(p, 1 - p)` and
/// `ε = 2^-52`, the result `θ` satisfies
/// `|F(θ) - p| <= t (2e-13 + 64 ε |ln t|) + 8 ε |x ∂F/∂x| + 64 · 2^-1074` (the last term summed
/// over `t` and `nc`), widened by `4 ε |θ|` and 4 minimum-subnormal units; where `F` is flat in `θ`
/// the error in `θ` is correspondingly large.
///
/// Differences from SciPy 1.16.3 (Boost): it returns NaN or an overflow value for some large
/// `nc` or `t`.
///
/// There is no limit on the result; to add one: `if t.abs() > 1e100 { f64::NAN } else { t }`.
///
/// At the ends SciPy gives `+inf` for `nctdtrit(3, 1, 0)` (here `-inf`).
///
/// # Examples
/// ```
/// use tsci_specials::{nctdtr, nctdtrit};
///
/// let p = nctdtr(5.0, 1.0, 2.0);
/// assert!((nctdtrit(5.0, 1.0, p) - 2.0).abs() < 1e-13);
/// ```
pub fn nctdtrit(df: f64, nc: f64, p: f64) -> f64 {
    if !probability(p) || df.is_nan() || df <= 0.0 || !nc.is_finite() {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if df.is_infinite() {
        return nc + ndtri(p);
    }
    if nc == 0.0 {
        return stdtrit(df, p);
    }
    let target = Target::new(p);
    signed_root(|t| target.gap(t_tails(df, nc, t, target.upper)))
}

/// The non-centrality `nc` with `nctdtr(df, nc, t) = p`.
///
/// For `0 <= p <= 1`, `df > 0` (infinite: the normal distribution) and finite `t`; other inputs and
/// NaNs give NaN. `p = 0` gives `+inf` and `p = 1` gives `-inf`. Accuracy, tested against mpmath:
/// with `t = min(p, 1 - p)` and `ε = 2^-52`, the result `θ` satisfies
/// `|F(θ) - p| <= t (2e-13 + 64 ε |ln t|) + 8 ε |x ∂F/∂x| + 64 · 2^-1074` (the middle term summed
/// over `t` and `nc`), widened by `4 ε |θ|` and 4 minimum-subnormal units; where `F` is flat in `θ`
/// the error in `θ` is correspondingly large.
///
/// Differences from SciPy 1.16.3 (CDFLIB): it searches `nc` in `[-1e6, 1e6]` and returns zero
/// or `1e6` outside, clamps `df` to `1e10`, and does not return for some large negative
/// `t`. To limit `nc` as SciPy does, use `if nc.abs() > 1e6 { f64::NAN } else { nc }`.
///
/// At the ends SciPy gives about `82.5` for `nctdtrinc(3, 0, 1)` (here infinity) and NaN
/// for `p = 1` (here `-inf`); at `df = inf` it returns the value at a clamped `df`.
///
/// A root beyond the largest `f64` in magnitude is returned as an infinity of its sign, one below
/// the smallest subnormal as zero.
///
/// # Examples
/// ```
/// use tsci_specials::{nctdtr, nctdtrinc};
///
/// let p = nctdtr(5.0, 1.0, 2.0);
/// assert!((nctdtrinc(5.0, p, 2.0) - 1.0).abs() < 1e-13);
/// ```
pub fn nctdtrinc(df: f64, p: f64, t: f64) -> f64 {
    if !probability(p) || df.is_nan() || df <= 0.0 || !t.is_finite() {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::INFINITY;
    }
    if p == 1.0 {
        return f64::NEG_INFINITY;
    }
    if df.is_infinite() {
        return t - ndtri(p);
    }
    if t == 0.0 {
        return -ndtri(p);
    }
    let target = Target::new(p);
    // nctdtr falls as nc grows.
    signed_root(|nc| -target.gap(t_tails(df, nc, t, target.upper)))
}

/// The degrees of freedom `df` with `nctdtr(df, nc, t) = p`; the smallest one where there are
/// several.
///
/// For `0 <= p <= 1` and finite `nc` and `t`; other inputs and NaNs give NaN. As `df` grows from
/// zero to infinity, `nctdtr` goes from `ndtr(-nc)` to `ndtr(t - nc)`, not always monotonically
/// (see below). `p = ndtr(-nc)` gives zero; `p = ndtr(t - nc)` gives infinity unless a finite `df`
/// solves. `p = 0`, `p = 1` and `t = 0` (where the value is `ndtr(-nc)` for every `df`) give NaN,
/// as does a `p` that is not reached. Accuracy, tested against mpmath: with `t = min(p, 1 - p)` and
/// `ε = 2^-52`, the result `θ` satisfies
/// `|F(θ) - p| <= t (2e-13 + 64 ε |ln t|) + 8 ε |x ∂F/∂x| + 64 · 2^-1074` (the middle term summed
/// over `t` and `nc`), widened by `4 ε |θ|` and 4 minimum-subnormal units; where `F` is flat in `θ`
/// the error in `θ` is correspondingly large.
///
/// Where no root is found and `p` agrees with the value of `F` at an end of the unknown's range
/// within the bound above, plus `2 ε` above one half, that end (zero or infinity) is returned.
/// So the value that the forward function returns at an end gives that end, or a root.
///
/// Differences from SciPy 1.16.3 (CDFLIB): it searches `df` in `[1e-100, 1e10]` and returns
/// `1e-100` or `1e100` (not a number of degrees of freedom) without a solution, gives NaN or a
/// bound for `|nc| > 1e6`, and where there are several roots returns any of them or none.
///
/// **Close roots can be passed over**: the degrees of freedom are scanned in steps of the
/// factor `2^(1/4)` with a search for extrema, and two extrema within about one step can be
/// missed; then a larger root, or NaN, is returned. The scan starts at `2^-30`, or at
/// `2^-20 (t / max(1, |nc|))^2` if that is lower, and runs to at least `2^30`; below and
/// above the scanned range `F` is taken to be monotone.
///
/// Without a solution the result is NaN, whereas the central `pdtrik`, `bdtrik`, `nbdtrik`
/// and `chdtriv` return zero in a few such cases, as SciPy does.
///
/// There is no limit on the result; to add one: `if df > 1e10 { f64::NAN } else { df }` or
/// `df.min(1e10)` (`min` also turns NaN, no solution, into the limit).
///
/// At the ends SciPy gives `-1e100` for `nctdtridf(0, 1, 1)` and for `t = 0` (here NaN).
///
/// A root above the largest `f64` is returned as infinity, one below the smallest subnormal as
/// zero.
///
/// # Examples
/// ```
/// use tsci_specials::{nctdtr, nctdtridf};
///
/// // Three roots, near 0.0885, 0.174 and 0.396: the smallest is returned.
/// let (p, nc, t) = (0.0200548, 2.4364, 0.40521);
/// let df = nctdtridf(p, nc, t);
/// assert!((df - 0.0885).abs() < 1e-3);
/// assert!((nctdtr(df, nc, t) / p - 1.0).abs() < 1e-12);
/// ```
pub fn nctdtridf(p: f64, nc: f64, t: f64) -> f64 {
    if p.is_nan() || p <= 0.0 || p >= 1.0 || !nc.is_finite() || !t.is_finite() || t == 0.0 {
        return f64::NAN;
    }
    let upper = p > 0.5;
    let monotone = if t > 0.0 {
        (nc <= 2.0).then_some(true)
    } else {
        (nc >= -2.0).then_some(false)
    };
    // The features are at df near (t/nc)^2 or above.
    let core = if t == 0.0 {
        0.0
    } else {
        2.0 * (t.abs().log2() - nc.abs().max(1.0).log2())
    };
    let (zero, infinity) = (normal_tails(-nc), normal_tails(t - nc));
    let root = smallest_df(
        p,
        |df| t_tails(df, nc, t, upper),
        zero,
        infinity,
        monotone,
        scan_start(core),
        nc.abs().max(t.abs()),
    );
    or_end(
        root,
        p,
        NCTDTR_BOUND,
        &[(0.0, zero), (f64::INFINITY, infinity)],
    )
}

/// The `f` with `ncfdtr(dfn, dfd, nc, f) = p`: the quantile of the non-central F
/// distribution.
///
/// For `0 <= p <= 1`, finite `dfn, dfd > 0` and finite `nc >= 0`; other inputs and NaNs give
/// NaN. `p = 0` gives zero and `p = 1` infinity. At `nc = 0` this is the quantile of the F
/// distribution, solved on [`fdtr`](crate::fdtr) and [`fdtrc`](crate::fdtrc);
/// [`fdtri`](crate::fdtri) gives NaN there for some arguments.
/// Accuracy, tested against mpmath: with `t = min(p, 1 - p)` and `ε = 2^-52`, the result
/// `θ` satisfies `|F(θ) - p| <= t (8e-13 + 128 ε |ln t|) + 8 ε |x ∂F/∂x| + 64 · 2^-1074`
/// (`x` the point `f`), widened by `4 ε |θ|` and 4 minimum-subnormal units; where `F` is flat in
/// `θ` the error in `θ` is correspondingly large.
///
/// Differences from SciPy 1.16.3 (Boost): it returns NaN, infinity or an inaccurate value for
/// some large parameters and deep tails.
///
/// There is no limit on the result; to add one: `if f > 1e100 { f64::NAN } else { f }` or
/// `f.min(1e100)` (`min` also turns NaN, no solution, into the limit).
///
/// A root above the largest `f64` is returned as infinity, one below the smallest subnormal as
/// zero.
///
/// # Examples
/// ```
/// use tsci_specials::{ncfdtr, ncfdtri};
///
/// let p = ncfdtr(3.0, 7.0, 2.0, 1.5);
/// assert!((ncfdtri(3.0, 7.0, 2.0, p) - 1.5).abs() < 1e-13);
/// ```
pub fn ncfdtri(dfn: f64, dfd: f64, nc: f64, p: f64) -> f64 {
    if !probability(p) || !positive(dfn) || !positive(dfd) || !non_negative(nc) {
        return f64::NAN;
    }
    if p == 0.0 {
        return 0.0;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    let target = Target::new(p);
    positive_root(|f| target.gap(ncfdtr_tails(dfn, dfd, nc, f)))
}

/// The denominator degrees of freedom `dfd` with `ncfdtr(dfn, dfd, nc, f) = p`; the smallest
/// one where there are several.
///
/// For `0 <= p <= 1`, finite `dfn > 0`, `nc >= 0` and `f > 0`; other inputs and NaNs give NaN, as
/// does `f = 0`, where the function is zero for every `dfd`. As `dfd` grows from zero to infinity,
/// `ncfdtr` goes from zero to `chndtr(dfn * f, dfn, nc)`, not always monotonically (see below).
/// `p = 0` gives zero; `p = 1` and a `p` that is not reached give NaN; `p` equal to the limit at
/// infinity gives infinity unless a finite `dfd` solves. Accuracy, tested against mpmath: with
/// `t = min(p, 1 - p)` and `ε = 2^-52`, the result `θ` satisfies
/// `|F(θ) - p| <= t (8e-13 + 128 ε |ln t|) + 8 ε |x ∂F/∂x| + 64 · 2^-1074` (`x` the point `f`),
/// widened by `4 ε |θ|` and 4 minimum-subnormal units; where `F` is flat in `θ` the error in `θ` is
/// correspondingly large.
///
/// Where no root is found and `p` agrees with the value of `F` at an end of the unknown's range
/// within the bound above, plus `2 ε` above one half, that end (zero or infinity) is returned.
/// So the value that the forward function returns at an end gives that end, or a root.
///
/// Differences from SciPy 1.16.3 (CDFLIB): it searches `dfd` in `[1e-100, 1e100]` and returns
/// a bound without a solution, and where there are several roots returns any of them or a
/// bound.
///
/// **Close roots can be passed over**: the degrees of freedom are scanned in steps of the
/// factor `2^(1/4)` with a search for extrema, and two extrema within about one step can be
/// missed; then a larger root, or NaN, is returned. The scan starts at `2^-30`, or at
/// `2^-20 min(1, dfn, dfn f / max(dfn, nc))` if that is lower, and runs to at least `2^30`; below
/// and above the scanned range `F` is taken to be monotone.
///
/// Without a solution the result is NaN, whereas the central `pdtrik`, `bdtrik`, `nbdtrik`
/// and `chdtriv` return zero in a few such cases, as SciPy does.
///
/// There is no limit on the result; to add one: `if dfd > 1e100 { f64::NAN } else { dfd }` or
/// `dfd.min(1e100)` (`min` also turns NaN, no solution, into the limit).
///
/// At the ends SciPy gives `1e-100` for `ncfdtridfd(2, 0, 1, 1.5)` (here zero) and for
/// `f = 0` (here NaN).
///
/// A root above the largest `f64` is returned as infinity, one below the smallest subnormal as
/// zero.
///
/// # Examples
/// ```
/// use tsci_specials::{ncfdtr, ncfdtridfd};
///
/// let p = ncfdtr(2.0, 5.0, 1.0, 3.0);
/// assert!((ncfdtridfd(2.0, p, 1.0, 3.0) - 5.0).abs() < 1e-11);
/// ```
pub fn ncfdtridfd(dfn: f64, p: f64, nc: f64, f: f64) -> f64 {
    if !probability(p) || !positive(dfn) || !non_negative(nc) || !positive(f) {
        return f64::NAN;
    }
    if p == 0.0 {
        return 0.0;
    }
    if p == 1.0 {
        return f64::NAN;
    }
    // The features are at dfd near min(1, dfn, dfn f/(dfn + nc)) or above.
    let core = dfn
        .log2()
        .min(f.log2() + dfn.log2() - dfn.max(nc).log2())
        .min(0.0);
    let (zero, infinity) = ((0.0, 1.0), limit_at_infinite_dfd(dfn, nc, f));
    let root = smallest_df(
        p,
        |dfd| ncfdtr_tails(dfn, dfd, nc, f),
        zero,
        infinity,
        (dfn <= 2.0 && nc <= 2.0).then_some(true),
        scan_start(core),
        nc.max(dfn).max(dfn * f),
    );
    or_end(
        root,
        p,
        NCFDTR_BOUND,
        &[(0.0, zero), (f64::INFINITY, infinity)],
    )
}

/// The numerator degrees of freedom `dfn` with `ncfdtr(dfn, dfd, nc, f) = p`; the smallest one
/// where there are several.
///
/// For `0 <= p <= 1`, finite `dfd > 0`, `nc >= 0` and `f > 0`; other inputs and NaNs give NaN,
/// as does `f = 0`, where the function is zero for every `dfn`. As `dfn` grows from zero to
/// infinity, `ncfdtr` goes from `exp(-nc/2)` to `chdtrc(dfd, dfd / f)`, not always
/// monotonically (see below). `p = exp(-nc/2)`
/// gives zero (so does `p = 1` at `nc = 0`); `p = 0`, `p = 1` at `nc > 0` and a `p` that is not
/// reached give NaN; `p` equal to the limit at infinity gives infinity unless a finite `dfn`
/// solves. Accuracy, tested against mpmath: with `t = min(p, 1 - p)` and `ε = 2^-52`, the result
/// `θ` satisfies `|F(θ) - p| <= t (8e-13 + 128 ε |ln t|) + 8 ε |x ∂F/∂x| + 64 · 2^-1074`
/// (`x` the point `f`), widened by `4 ε |θ|` and 4 minimum-subnormal units; where `F` is flat in
/// `θ` the error in `θ` is correspondingly large.
///
/// Where no root is found and `p` agrees with the value of `F` at an end of the unknown's range
/// within the bound above, plus `2 ε` above one half, that end (zero or infinity) is returned.
/// So the value that the forward function returns at an end gives that end, or a root.
///
/// Differences from SciPy 1.16.3 (CDFLIB): it searches `dfn` in `[1e-100, 1e100]` and returns
/// a bound without a solution, and where there are several roots returns any of them or a
/// bound.
///
/// **Close roots can be passed over**: the degrees of freedom are scanned in steps of the
/// factor `2^(1/4)` with a search for extrema, and two extrema within about one step can be
/// missed; then a larger root, or NaN, is returned. The scan starts at `2^-30`, or at
/// `2^-20 min(1, dfd) / max(1, f)` if that is lower, and runs to at least `2^30`; below and
/// above the scanned range `F` is taken to be monotone.
///
/// Without a solution the result is NaN, whereas the central `pdtrik`, `bdtrik`, `nbdtrik`
/// and `chdtriv` return zero in a few such cases, as SciPy does.
///
/// There is no limit on the result; to add one: `if dfn > 1e100 { f64::NAN } else { dfn }` or
/// `dfn.min(1e100)` (`min` also turns NaN, no solution, into the limit).
///
/// At the ends SciPy gives `1e100` for `ncfdtridfn(0, 3, 1, 1.5)` (here NaN).
///
/// A root above the largest `f64` is returned as infinity, one below the smallest subnormal as
/// zero.
///
/// # Examples
/// ```
/// use tsci_specials::{ncfdtr, ncfdtridfn};
///
/// let p = ncfdtr(2.0, 5.0, 1.0, 3.0);
/// let dfn = ncfdtridfn(p, 5.0, 1.0, 3.0);
/// assert!((ncfdtr(dfn, 5.0, 1.0, 3.0) / p - 1.0).abs() < 1e-12);
/// ```
pub fn ncfdtridfn(p: f64, dfd: f64, nc: f64, f: f64) -> f64 {
    if !probability(p) || !positive(dfd) || !non_negative(nc) || !positive(f) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NAN;
    }
    if p == 1.0 {
        return if nc == 0.0 { 0.0 } else { f64::NAN };
    }
    // The features are at dfn near min(1, dfd) / max(1, f) or above, and up to dfd / f.
    let core = dfd.log2().min(0.0) - f.log2().max(0.0);
    let zero = ((-0.5 * nc).exp(), -(-0.5 * nc).exp_m1());
    let infinity = limit_at_infinite_dfn(dfd, f);
    let root = smallest_df(
        p,
        |dfn| ncfdtr_tails(dfn, dfd, nc, f),
        zero,
        infinity,
        None,
        scan_start(core),
        nc.max(dfd).max(dfd / f),
    );
    or_end(
        root,
        p,
        NCFDTR_BOUND,
        &[(0.0, zero), (f64::INFINITY, infinity)],
    )
}

/// The non-centrality `nc` with `ncfdtr(dfn, dfd, nc, f) = p`.
///
/// For `0 <= p <= 1`, finite `dfn, dfd > 0` and `f > 0`; other inputs and NaNs give NaN, as does
/// `f = 0`, where the function is zero for every `nc`. `ncfdtr` falls from `fdtr(dfn, dfd, f)` to
/// zero as `nc` grows: `p = 0` gives infinity, `p = fdtr(dfn, dfd, f)` gives zero, and a larger `p`
/// (and `p = 1`) has no solution (NaN). Accuracy, tested against mpmath: with `t = min(p, 1 - p)`
/// and `ε = 2^-52`, the result `θ` satisfies
/// `|F(θ) - p| <= t (8e-13 + 128 ε |ln t|) + 8 ε |x ∂F/∂x| + 64 · 2^-1074` (`x` the point `f`),
/// widened by `4 ε |θ|` and 4 minimum-subnormal units; where `F` is flat in `θ` the error in `θ` is
/// correspondingly large.
///
/// Where no root is found and `p` agrees with the value of `F` at an end of the unknown's range
/// within the bound above, plus `2 ε` above one half, that end (zero or infinity) is returned.
/// So the value that the forward function returns at an end gives that end, or a root.
///
/// Differences from SciPy 1.16.3 (CDFLIB): it searches `nc` in `[0, 1e4]` and returns the bound
/// where there is no solution or the root is beyond it, and its forward function stops at a
/// relative term of `1e-4`. To limit `nc` as SciPy does, use `if nc > 1e4 { f64::NAN } else { nc }`
/// or `nc.min(1e4)` (`min` also turns NaN, no solution, into the limit).
///
/// Without a solution the result is NaN, whereas the central `pdtrik`, `bdtrik`, `nbdtrik`
/// and `chdtriv` return zero in a few such cases, as SciPy does.
///
/// At the ends SciPy gives about `9770` for `ncfdtrinc(2, 3, 0, 1.5)` (here infinity) and `5`
/// for `ncfdtrinc(2, 3, 0, 0)` (here NaN).
///
/// A root above the largest `f64` is returned as infinity, one below the smallest subnormal as
/// zero.
///
/// # Examples
/// ```
/// use tsci_specials::{ncfdtr, ncfdtrinc};
///
/// let p = ncfdtr(2.0, 3.0, 1.0, 1.5);
/// assert!((ncfdtrinc(2.0, 3.0, p, 1.5) - 1.0).abs() < 1e-13);
/// let nc = ncfdtrinc(2.0, 3.0, 1e-300, 1.5);
/// assert_eq!(nc.min(1e2), 1e2);
/// ```
pub fn ncfdtrinc(dfn: f64, dfd: f64, p: f64, f: f64) -> f64 {
    if !probability(p) || !positive(dfn) || !positive(dfd) || !positive(f) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::INFINITY;
    }
    if p == 1.0 {
        return f64::NAN;
    }
    let target = Target::new(p);
    let zero = ncfdtr_tails(dfn, dfd, 0.0, f);
    let gap = target.gap(zero);
    if gap == 0.0 {
        return 0.0;
    }
    let root = if gap > 0.0 {
        positive_root(|nc| -target.gap(ncfdtr_tails(dfn, dfd, nc, f)))
    } else {
        f64::NAN
    };
    or_end(root, p, NCFDTR_BOUND, &[(0.0, zero)])
}
