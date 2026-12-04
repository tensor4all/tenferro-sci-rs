//! Spence's function (the dilogarithm) for real `x >= 0`, precision-adaptive (#10).
//!
//! Written independently from the NIST Digital Library of Mathematical
//! Functions (DLMF 25.12), not translated from xsf. `spence(x) = Li₂(1 - x)`.
//! On `[1/2, 2]`, with `u = -ln x` (`|u| <= ln 2`):
//!
//! `Li₂(1 - x) = u - u²/4 + Σ_{k>=1} B_{2k} u^(2k+1)/(2k+1)!`
//!
//! (the Bernoulli-number series of the dilogarithm in `-ln(1 - z)`, absolutely
//! convergent for `|u| < 2π`; with `|u| <= 0.7` the terms fall by 1/80), truncated
//! at `Float::epsilon()`. It has no cancellation, and `spence(1) = 0` exactly.
//! Outside `[1/2, 2]`: the reflection `Li₂(z) + Li₂(1 - z) = π²/6 - ln z ln(1 - z)`
//! (DLMF 25.12.5) for `x < 1/2` and the inversion
//! `Li₂(1 - x) + Li₂(1 - 1/x) = -½ ln² x` (DLMF 25.12.6) for `x > 2`.

use super::elementary::log1p;
use super::tables::EULER_MACLAURIN;
use super::{div, ln, mul};
use crate::real::{c, k, Real};

/// `Li₂(1 - x)` for `x` in `[1/2, 2]`.
fn core<T: Real>(x: T) -> T {
    if x == T::one() {
        return T::zero();
    }
    let u = -log1p(x - T::one());
    let eps = T::epsilon();
    let u2 = u * u;
    let mut y = u - u2 / k::<T>(4.0);
    let mut pw = u * u2; // u^(2k+1)
    for (j, &b) in EULER_MACLAURIN.iter().enumerate() {
        let kk = (j + 1) as f64;
        let term = c::<T>(b) * pw / k::<T>(2.0 * kk + 1.0);
        y = y + term;
        if term.abs() <= eps * y.abs() {
            break;
        }
        pw = pw * u2;
    }
    y
}

/// `spence(x)`: `π²/6` at 0, 0 at 1, `-∞` at `+∞` (the limit; xsf's `f64` kernel returns
/// NaN there), NaN for `x < 0` and NaN.
pub(crate) fn spence<T: Real>(x: T) -> T {
    if x.is_nan() || x < T::zero() {
        return T::nan();
    }
    if x.is_infinite() {
        return T::neg_infinity();
    }
    let pi2_6 = T::PI() * T::PI() / k::<T>(6.0);
    if x == T::zero() {
        return pi2_6;
    }
    let xf = x.approx_f64();
    if xf > 2.0 {
        let l = ln(x);
        return -reflect(div(T::one(), x), pi2_6) - mul(l, l) / k::<T>(2.0);
    }
    if xf < 0.5 {
        return reflect(x, pi2_6);
    }
    core(x)
}

/// `Li₂(1 - x) = π²/6 - ln x ln(1 - x) - Li₂(x)` for `0 < x < 1/2`.
fn reflect<T: Real>(x: T, pi2_6: T) -> T {
    pi2_6 - mul(ln(x), log1p(-x)) - core(T::one() - x)
}
