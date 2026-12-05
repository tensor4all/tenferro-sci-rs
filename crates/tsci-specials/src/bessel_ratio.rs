//! Real-order modified Bessel ratios. Domains follow scipy/xsf iv_ratio.h,
//! 31177fd9a458539cf05c04d215341245d0245e53 (BSD-3-Clause-xsf).
//! Independently evaluated Perron fraction: Gautschi and Slavik (1978),
//! Math. Comp. 32(143), 865-875. Backward evaluation and algebraic divided
//! differences replace xsf's forward Kahan series / double_double path;
//! no Cephes/qd arithmetic is translated or used.
use crate::generic::elementary::expm1;
use crate::generic::{div, mul};
use crate::real::{k, Real};

fn half_order<T: Real>(x: T) -> (T, T) {
    if x > k(400.) {
        return (T::one(), T::zero());
    }
    let e = (-x).exp();
    // Multiply by two before the final product so a half-subnormal exp(-2x)
    // does not erase the still-representable complement.
    let complement = div(mul(k::<T>(2.) * e, e), T::one() + mul(e, e));
    let ratio = if x < k(0.5) {
        let t = expm1(-k::<T>(2.) * x);
        div(-t, k::<T>(2.) + t)
    } else {
        T::one() - complement
    };
    (ratio, complement)
}

/// The scaled tail f in R = xc/(xc+f). The scale keeps all coefficients
/// bounded even when both input arguments are at the largest finite value.
fn tail<T: Real>(v: T, xc: T, scale: T, n: usize) -> T {
    let vc = v * scale;
    let mut t = T::zero();
    for j in (1..=n).rev() {
        let jf = k::<T>(j as f64) * scale;
        let a = -(k::<T>(2.) * vc + k::<T>(2.) * jf - scale) * xc;
        let b = k::<T>(2.) * (vc + xc) + jf;
        t = div(a, b + t);
    }
    k::<T>(2.) * vc + t
}

/// (f(1/2), [f(v)-f(1/2)]/(v-1/2)), without subtracting nearly
/// equal function values. For a/b, the divided difference is
/// (a_slope-(a_base/b_base)*b_slope)/b(v). Products here are affine
/// in v, so all input differences are exact algebraic coefficients.
fn tail_difference<T: Real>(delta: T, xc: T, scale: T, n: usize) -> (T, T) {
    let mut base = T::zero();
    let mut slope = T::zero();
    for j in (1..=n).rev() {
        let jf = k::<T>(j as f64) * scale;
        let a = -k::<T>(2.) * jf * xc;
        let da = -k::<T>(2.) * scale * xc;
        let b = scale + k::<T>(2.) * xc + jf + base;
        let db = k::<T>(2.) * scale + slope;
        let q = div(a, b);
        slope = div(da - q * db, b + delta * db);
        base = q;
    }
    (scale + base, k::<T>(2.) * scale + slope)
}

fn evaluate<T: Real>(v: T, x: T) -> (T, T) {
    if v.is_nan()
        || x.is_nan()
        || v < k(0.5)
        || x < T::zero()
        || (v.is_infinite() && x.is_infinite())
    {
        return (T::nan(), T::nan());
    }
    if x == T::zero() {
        return (x, T::one());
    }
    if v.is_infinite() {
        return (T::zero(), T::one());
    }
    if x.is_infinite() {
        return (T::one(), T::zero());
    }
    if v == k(0.5) {
        return half_order(x);
    }
    let magnitude = v.approx_f64().max(x.approx_f64());
    let exponent = ((magnitude.to_bits() >> 52) & 0x7ff) as i32;
    let scale = k::<T>(2_f64.powi(1024 - exponent));
    let xc = x * scale;
    let delta = v - k(0.5);
    let divided = v < T::one();
    let mut previous = T::nan();
    for n in [16, 32, 64, 128, 256, 512, 1024, 2048, 4096] {
        let (f, metric) = if divided {
            let (base, slope) = tail_difference(delta, xc, scale, n);
            let denom = xc + base;
            // dC = f_slope * R_base/(xc+f(v)); compute R_base directly,
            // since 1-C_base would lose tiny ratios.
            let dc = div(slope * div(xc, denom), denom + delta * slope);
            (delta * dc, dc)
        } else {
            let f = tail(v, xc, scale, n);
            (f, f)
        };
        if (metric - previous).abs() <= k::<T>(8.) * T::epsilon() * metric.abs() {
            if divided {
                let (r, c) = half_order(x);
                return (r - f, c + f);
            }
            return (div(xc, xc + f), div(f, xc + f));
        }
        previous = metric;
    }
    (T::nan(), T::nan())
}

/// Modified Bessel ratio `I_v(x) / I_(v-1)(x)` for `v >= 1/2`, `x >= 0`.
///
/// Evaluates the ratio without forming either Bessel function. At order 1/2
/// it is tanh(x). Invalid arguments and two infinities give NaN; an infinite
/// order gives zero, an infinite argument gives one. Signed zero in x is
/// preserved. f64 and Df64 compute in their own arithmetic.
///
/// Tested relative budgets are `2e-14` for f64 and `2e-29` for Df64, plus
/// four minimum-subnormal units for storage precision. Backward continued
/// fractions compare doubled depths up to 4096; nonconvergence returns NaN.
///
/// # Examples
/// ```
/// assert!((tsci_specials::iv_ratio(0.5_f64, 1.) - 1_f64.tanh()).abs() < 1e-15);
/// assert!((tsci_specials::iv_ratio(2.34_f64, 5.0826666666666656) - 0.6755252698800679).abs() < 1e-15);
/// ```
pub fn iv_ratio<T: Real>(v: T, x: T) -> T {
    evaluate(v, x).0
}

/// Direct complement `1 - I_v(x) / I_(v-1)(x)` for `v >= 1/2`, `x >= 0`.
///
/// Preserves small positive tails when [`iv_ratio`] rounds to one. The scaled
/// continued-fraction tail and half-order divided difference are evaluated
/// directly; no subtraction from the public ratio is used. Domain and infinity
/// conventions follow [`iv_ratio`], with zero argument giving one.
///
/// Tested relative budgets are `2e-14` for f64 and `2e-29` for Df64, plus
/// four minimum-subnormal units. The same 4096-depth convergence cap applies.
///
/// # Examples
/// ```
/// let c = tsci_specials::iv_ratio_c(0.75_f64, 1e40);
/// assert!((c / 2.5e-41 - 1.).abs() < 1e-14);
/// assert_eq!(tsci_specials::iv_ratio(0.75_f64, 1e40), 1.);
/// ```
pub fn iv_ratio_c<T: Real>(v: T, x: T) -> T {
    evaluate(v, x).1
}
