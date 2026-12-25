//! `gdtrib`, the shape of the gamma distribution.
//!
//! Ported from scipy/xsf include/xsf/cdflib.h (`gdtrib`) and
//! include/xsf/tools.h (`detail::bracket_root_for_cdf_inversion`,
//! `detail::find_root_chandrupatla`), commit
//! 92888e60c07b78ee6c6709b1d50a4f6079abf43d. SciPy developers.
//! BSD-3-Clause (LICENSE-BSD-3-Clause-xsf).
//!
//! The two helpers are generic over the scalar so that the double-double path
//! (`generic/gdtrib.rs`) uses them too; in `f64` their arithmetic is xsf's.
//! Departures from xsf: results instead of `sf_error`; the objective is this
//! crate's [`crate::gdtr`]/[`crate::gdtrc`], which equal `igam(b, a x)` and
//! `igamc(b, a x)` down to `a x = 2^-800` and below it work from
//! `ln a + ln x`, so that an underflowing `a x` still has its root (xsf
//! returns 0 there); a subnormal `p` is solved by `generic/gdtrib.rs` in
//! `f64` arithmetic with both probabilities scaled by `2^600`, because a
//! subnormal `P(b, a x)` holds too few bits to locate `b` (xsf is off by up
//! to several percent at `p = 5e-324`); and a NaN from the objective gives NaN.

use crate::generic::{add, mul};
use crate::real::{k, Real};

/// The values that xsf's `gdtrib` returns without a search, else `None`.
pub(crate) fn boundary<T: Real>(a: T, p: T, x: T) -> Option<T> {
    if p.is_nan() || a.is_nan() || x.is_nan() {
        return Some(T::nan());
    }
    if !(p >= T::zero() && p <= T::one()) {
        return Some(T::nan());
    }
    if a <= T::zero() || a.is_infinite() {
        return Some(T::nan());
    }
    if x < T::zero() || x.is_infinite() {
        return Some(T::nan());
    }
    if x == T::zero() {
        // (x, p) = (0, 0) is indeterminate; else b -> 0 as x -> 0.
        return Some(if p == T::zero() { T::nan() } else { T::zero() });
    }
    if p == T::zero() {
        return Some(T::infinity());
    }
    if p == T::one() {
        return Some(T::zero());
    }
    None
}

/// Outcome of [`bracket_root_for_cdf_inversion`] (xsf's status 0 to 3).
pub(crate) enum Bracket<T> {
    /// `(a, b, f(a), f(b))` with `a <= b` and a sign change or a zero.
    Found(T, T, T, T),
    /// The left boundary was reached without a sign change.
    Underflow,
    /// The right boundary was reached without a sign change.
    Overflow,
    /// The iteration cap, or a NaN from the function.
    Failed,
}

/// `xsf::detail::bracket_root_for_cdf_inversion`, for a monotone function.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bracket_root_for_cdf_inversion<T: Real>(
    func: impl Fn(T) -> T,
    x0: T,
    xmin: T,
    xmax: T,
    step0_left: T,
    step0_right: T,
    factor_left: T,
    factor_right: T,
    increasing: bool,
    maxiter: u32,
) -> Bracket<T> {
    let y0 = func(x0);
    if y0.is_nan() {
        return Bracket::Failed;
    }
    if y0 == T::zero() {
        return Bracket::Found(x0, x0, y0, y0);
    }
    let search_left = !((increasing && y0 < T::zero()) || (!increasing && y0 > T::zero()));
    let (mut frontier, boundary, factor) = if search_left {
        (x0 + step0_left, xmin, factor_left)
    } else {
        (x0 + step0_right, xmax, factor_right)
    };
    let (mut interior, mut y_interior) = (x0, y0);
    let mut reached_boundary = false;
    for _ in 0..maxiter {
        let y_frontier = func(frontier);
        if y_frontier.is_nan() {
            return Bracket::Failed;
        }
        if y_frontier.is_sign_negative() != y_interior.is_sign_negative() || y_frontier == T::zero()
        {
            return if search_left {
                Bracket::Found(frontier, interior, y_frontier, y_interior)
            } else {
                Bracket::Found(interior, frontier, y_interior, y_frontier)
            };
        }
        if reached_boundary {
            return if search_left {
                Bracket::Underflow
            } else {
                Bracket::Overflow
            };
        }
        let step = mul(frontier - interior, factor);
        interior = frontier;
        y_interior = y_frontier;
        frontier = add(frontier, step);
        if (search_left && frontier <= boundary) || (!search_left && frontier >= boundary) {
            frontier = boundary;
            reached_boundary = true;
        }
    }
    Bracket::Failed
}

/// `xsf::detail::find_root_chandrupatla`; `None` where xsf reports a failure.
#[allow(clippy::too_many_arguments)]
pub(crate) fn find_root_chandrupatla<T: Real>(
    func: impl Fn(T) -> T,
    mut x1: T,
    mut x2: T,
    mut f1: T,
    mut f2: T,
    rtol: T,
    atol: T,
    maxiter: u32,
) -> Option<T> {
    if f1 == T::zero() {
        return Some(x1);
    }
    if f2 == T::zero() {
        return Some(x2);
    }
    let half = k::<T>(0.5);
    let mut t = half;
    for _ in 0..maxiter {
        let x = x1 + t * (x2 - x1);
        let f = func(x);
        if f.is_nan() {
            return None;
        }
        let (x3, f3);
        if f.is_sign_negative() == f1.is_sign_negative() {
            x3 = x1;
            f3 = f1;
        } else {
            x3 = x2;
            f3 = f2;
            x2 = x1;
            f2 = f1;
        }
        x1 = x;
        f1 = f;
        let (xm, fm) = if f2.abs() < f1.abs() {
            (x2, f2)
        } else {
            (x1, f1)
        };
        let tol = k::<T>(2.0) * rtol * xm.abs() + half * atol;
        let tl = tol / (x2 - x1).abs();
        if tl > half || fm == T::zero() {
            return Some(xm);
        }
        let xi = (x1 - x2) / (x3 - x2);
        let phi = (f1 - f2) / (f3 - f2);
        let fl = T::one() - (T::one() - xi).sqrt();
        let fh = xi.sqrt();
        t = if fl < phi && phi < fh {
            (f1 / (f2 - f1)) * (f3 / (f2 - f3))
                + (f1 / (f3 - f1)) * (f2 / (f3 - f2)) * ((x3 - x1) / (x2 - x1))
        } else {
            half
        };
        // `fmin(fmax(t, tl), 1 - tl)`, which drops a NaN `t`.
        t = if t > tl { t } else { tl };
        let upper = T::one() - tl;
        t = if t < upper { t } else { upper };
    }
    None
}

/// `xsf::gdtrib`: the shape `b` with `P(b, a x) = p`.
pub(crate) fn gdtrib(a: f64, p: f64, x: f64) -> f64 {
    if let Some(value) = boundary(a, p, x) {
        return value;
    }
    let q = 1.0 - p;
    if p <= q {
        gamma_shape(a, x, p, false)
    } else {
        gamma_shape(a, x, q, true)
    }
}

/// The shape `b` with `P(b, a x) = t`, or `Q(b, a x) = t` if `upper`, for
/// `a > 0`, `x > 0` and `0 < t <= 1/2`: `gdtrib`'s search, also used by
/// `pdtrik`.
pub(crate) fn gamma_shape(a: f64, x: f64, t: f64, upper: bool) -> f64 {
    if t < f64::MIN_POSITIVE {
        return crate::generic::gdtrib::shape(a, x, t, upper);
    }
    let func = |b: f64| {
        if upper {
            t - crate::gdtrc(a, b, x)
        } else {
            crate::gdtr(a, b, x) - t
        }
    };
    // xsf's constants: start at 1, step by -7/8 or +7, then scale the bracket
    // by 1/8 or 8; 342 = ceil(log_8(f64::MAX)) covers every normal number.
    match bracket_root_for_cdf_inversion(
        func,
        1.0,
        f64::MIN_POSITIVE,
        f64::MAX,
        -0.875,
        7.0,
        0.125,
        8.0,
        false,
        342,
    ) {
        Bracket::Found(xl, xr, fl, fr) => {
            find_root_chandrupatla(func, xl, xr, fl, fr, f64::EPSILON, 1e-100, 100)
                .unwrap_or(f64::NAN)
        }
        Bracket::Underflow => 0.0,
        Bracket::Overflow => f64::INFINITY,
        Bracket::Failed => f64::NAN,
    }
}
