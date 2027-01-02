//! SciPy's Mathieu functions: the wrappers of xsf's `cpu/mathieu_legacy.h`
//! (scipy/xsf at `31177fd9a458539cf05c04d215341245d0245e53`, BSD-3-Clause,
//! `LICENSE-BSD-3-Clause-xsf`) over `xsf::mathieu`.
//!
//! Deviation from upstream: Zhang and Jin's kernels lose every digit, without a
//! sign of it, in parts of their range (`docs/upstream-issues.md`). Each result
//! is therefore compared with the second evaluation of `mathieu_fourier`. The
//! value of xsf is returned where the two agree within the tolerances below, and
//! the second one otherwise. NaN results of xsf (orders outside the domain, and
//! more than 251 coefficients) stay NaN.

use crate::mathieu_fourier as fourier;
use crate::xsf::mathieu as kernel;
use crate::xsf::mathieu::{Kind, Radial};
use crate::{k64, Real};

/// Largest order; the work grows with the order.
const MAX_ORDER: f64 = 100_000.0;

/// Agreement asked of a characteristic value, relative to `max(1, m^2, |q|)`.
const VALUE_TOLERANCE: f64 = 1e-13;

/// Agreement asked of `ce_m`, `se_m` (absolute) and their derivatives (times `max(1, m)`).
const ANGULAR_TOLERANCE: f64 = 1e-8;

/// Agreement asked of the modified functions, relative to the size in [`modified`].
const RADIAL_TOLERANCE: f64 = 1e-6;

const NAN2: (f64, f64) = (f64::NAN, f64::NAN);

/// `xsf` if it is within a finite `tolerance` of `check`, else `check`.
fn confirmed(xsf: f64, check: f64, tolerance: f64) -> f64 {
    if check.is_finite() && tolerance.is_finite() && (xsf - check).abs() <= tolerance {
        xsf
    } else {
        check
    }
}

/// The order as an integer, if it is one in `min..=MAX_ORDER`.
fn order(m: f64, min: f64) -> Option<i32> {
    (m >= min && m <= MAX_ORDER && m == m.floor()).then_some(m as i32)
}

/// Characteristic value of `ce_m` (`even`) or `se_m`.
fn characteristic(even: bool, m: f64, q: f64) -> f64 {
    let Some(n) = order(m, if even { 0.0 } else { 1.0 }) else {
        return f64::NAN;
    };
    if !q.is_finite() {
        return f64::NAN;
    }
    // DLMF 28.2.26: a_n(-q) = b_n(q) for odd n, and a_n, b_n are even in q for even n.
    let kd = if even != (q < 0.0 && n % 2 != 0) {
        Kind::ce(n)
    } else {
        Kind::se(n)
    };
    let q = q.abs();
    let size = q.max(m * m).max(1.0);
    confirmed(
        kernel::cva2(kd, n, q),
        fourier::characteristic_value(kd, n, q),
        VALUE_TOLERANCE * size,
    )
}

/// `ce_m` or `se_m` and its derivative for `q >= 0` at `x` degrees or, if `reflect`, at
/// `90 - x` degrees.
fn angular(kd: Kind, m: i32, q: f64, x: f64, reflect: bool) -> (f64, f64) {
    if kernel::too_many_coefficients(m, q) || !x.is_finite() {
        return NAN2;
    }
    // `90 - x` loses the 90 degrees for large `|x|`. xsf computes it all the same; the second
    // evaluation takes out the whole turns first, which is exact.
    let turn = x % 360.0;
    let (at, turn) = if reflect {
        (90.0 - x, 90.0 - turn)
    } else {
        (x, turn)
    };
    let (f, d) = kernel::mtu0(kd, m, q, at);
    let (cf, cd) = fourier::angular(kd, m, q, turn);
    let slope = f64::from(m.max(1));
    (
        confirmed(f, cf, ANGULAR_TOLERANCE),
        confirmed(d, cd, ANGULAR_TOLERANCE * slope),
    )
}

/// `ce_m(x, q)` (`cem`).
fn cem(m: f64, q: f64, x: f64) -> (f64, f64) {
    let Some(n) = order(m, 0.0) else {
        return NAN2;
    };
    if !q.is_finite() {
        return NAN2;
    }
    if q >= 0.0 {
        return angular(Kind::ce(n), n, q, x, false);
    }
    // DLMF 28.2.34 and 28.2.35.
    let kd = if n % 2 == 0 { Kind::ce(n) } else { Kind::se(n) };
    let (f, d) = angular(kd, n, -q, x, true);
    let sgn = if (n / 2) % 2 == 0 { 1.0 } else { -1.0 };
    (sgn * f, -sgn * d)
}

/// `se_m(x, q)`, zero for `m = 0` (`sem`).
fn sem(m: f64, q: f64, x: f64) -> (f64, f64) {
    let Some(n) = order(m, 0.0) else {
        return NAN2;
    };
    if n == 0 {
        return (0.0, 0.0);
    }
    if !q.is_finite() {
        return NAN2;
    }
    if q >= 0.0 {
        return angular(Kind::se(n), n, q, x, false);
    }
    // DLMF 28.2.36 and 28.2.37.
    let half = if (n / 2) % 2 == 0 { 1.0 } else { -1.0 };
    let (kd, sgn) = if n % 2 == 0 {
        (Kind::se(n), -half)
    } else {
        (Kind::ce(n), half)
    };
    let (f, d) = angular(kd, n, -q, x, true);
    (sgn * f, -sgn * d)
}

/// `Mc_m` (`even`) or `Ms_m` of kind `kc` (`mcm1`, `mcm2`, `msm1`, `msm2`).
fn modified(even: bool, kc: Radial, m: f64, q: f64, x: f64) -> (f64, f64) {
    let Some(n) = order(m, if even { 0.0 } else { 1.0 }) else {
        return NAN2;
    };
    if !(q >= 0.0 && q.is_finite()) || kernel::too_many_coefficients(n, q) {
        return NAN2;
    }
    let kd = if even { Kind::ce(n) } else { Kind::se(n) };
    let (f, d) = kernel::mtu12(kd, kc, n, q, x);
    if q == 0.0 {
        return (f, d);
    }
    let (cf, cd) = fourier::radial(kd, kc, n, q, x);
    // The function and its derivative do not vanish together. The derivative is
    // larger by a factor of up to the Bessel arguments sqrt(q) exp(+-x).
    let (u1, u2) = fourier::bessel_arguments(q, x);
    let wave = 1.0 + u1 + u2;
    // The tolerance comes first: the sizes can be close to the largest f64.
    let (size, slope) = (RADIAL_TOLERANCE * cf.abs(), RADIAL_TOLERANCE * cd.abs());
    (
        confirmed(f, cf, size + slope / wave),
        confirmed(d, cd, slope + size * wave),
    )
}

fn pair<T: Real>((value, derivative): (f64, f64)) -> (T, T) {
    (k64(value), k64(derivative))
}

/// Characteristic value `a_m(q)` of the even Mathieu function `ce_m(x, q)`, as
/// `scipy.special.mathieu_a(m, q)` (DLMF 28.2(v)).
///
/// `q` may be negative. NaN if `m` is not an integer in `0..=100_000`, if `q` is not finite,
/// and for `|q| > 1e10` with `2 m + 1 > 0.1 sqrt(|q|)`.
///
/// # Accuracy
///
/// The error is at most `1e-13 max(1, m^2, |q|)`. SciPy returns the characteristic value of
/// another order, or no characteristic value at all, at scattered points (`m = 12, q = 56.234`)
/// and for many orders at `|q|` above about 3000; here such a value is replaced by that of
/// [`mathieu::mathieu_a`](crate::mathieu::mathieu_a), which takes `m` as an integer.
///
/// `Df64` (feature `xprec`) uses the **`f64` fallback**: the arguments are rounded to `f64`
/// and the result has `f64`-level accuracy.
///
/// # Examples
///
/// ```
/// use tsci_specials::mathieu_a;
///
/// assert_eq!(mathieu_a(3.0_f64, 0.0), 9.0);
/// // a_0(q) = -q^2 / 2 + 7 q^4 / 128 - ... (DLMF 28.6.1)
/// assert!((mathieu_a(0.0_f64, 0.01) + 4.9999453125e-5).abs() < 1e-13);
/// ```
pub fn mathieu_a<T: Real>(m: T, q: T) -> T {
    k64(characteristic(true, m.approx_f64(), q.approx_f64()))
}

/// Characteristic value `b_m(q)` of the odd Mathieu function `se_m(x, q)`, as
/// `scipy.special.mathieu_b(m, q)` (DLMF 28.2(v)).
///
/// As [`mathieu_a`], with the same accuracy, for an integer `m` in `1..=100_000`.
///
/// `Df64` (feature `xprec`) uses the **`f64` fallback**: the arguments are rounded to `f64`
/// and the result has `f64`-level accuracy.
///
/// # Examples
///
/// ```
/// use tsci_specials::{mathieu_a, mathieu_b};
///
/// assert_eq!(mathieu_b(3.0_f64, 0.0), 9.0);
/// // b_m(q) = a_m(-q) for odd m (DLMF 28.2.26).
/// assert_eq!(mathieu_b(3.0_f64, 2.5), mathieu_a(3.0, -2.5));
/// ```
pub fn mathieu_b<T: Real>(m: T, q: T) -> T {
    k64(characteristic(false, m.approx_f64(), q.approx_f64()))
}

/// Even Mathieu function `ce_m(x, q)` and its derivative, as
/// `scipy.special.mathieu_cem(m, q, x)`.
///
/// **`x` is in degrees**, and the derivative is with respect to the angle in radians, as in
/// SciPy. The mean square over a period is 1/2 and `ce_m(0, q) > 0` (DLMF 28.2(vi)).
///
/// `q` may be negative. `(NaN, NaN)` if `m` is not a non-negative integer, if an argument is
/// not finite, and where SciPy's table of 251 coefficients is too short: for `m` above about
/// 480, or `|q|` above about 2000, less for large `m`. [`mathieu::mathieu_ce`](crate::mathieu::mathieu_ce)
/// (`x` in radians) has no such limit.
///
/// # Accuracy
///
/// The absolute error is at most `1e-8`, and `1e-8 max(1, m)` for the derivative. Most results
/// are good to `1e-13`; the larger errors come from SciPy's rounded factor from degrees to
/// radians (for `|x|` of many turns) and its expansions for small `q`. SciPy's own value is
/// returned where a second evaluation confirms it within that bound, and the second evaluation
/// elsewhere: SciPy is wrong by the size of the function, for example, for `m = 12, q = 56.234`
/// and `m = 150, q = 1`.
///
/// The results depend on the platform's `sin` and `cos` in the last digits. On Linux (glibc,
/// x86-64) the xsref tables of this function and [`mathieu_sem`] are reproduced bit for bit. On
/// macOS 9 of their 17,250 values (8 of them derivatives) differ by more than `4 ε = 8.9e-16`
/// relative, `ε = 2^-52`; the largest difference seen is `3.25e-15`. They come from
/// `sin` and `cos` results that differ by one ulp between Apple's libm (measured on an Apple M5
/// Max, macOS 26.7.2) and glibc 2.39: with Apple's result in one call, or in two for the largest
/// difference, the kernel gives the same 9 differences on Linux.
///
/// `Df64` (feature `xprec`) uses the **`f64` fallback**: the arguments are rounded to `f64`
/// and the result has `f64`-level accuracy.
///
/// # Examples
///
/// ```
/// use tsci_specials::mathieu_cem;
///
/// // ce_2(x, 0) = cos 2x, at 30 degrees.
/// let (ce, derivative) = mathieu_cem(2.0_f64, 0.0, 30.0);
/// assert!((ce - 0.5).abs() < 1e-14);
/// assert!((derivative + 3.0_f64.sqrt()).abs() < 1e-14);
/// ```
pub fn mathieu_cem<T: Real>(m: T, q: T, x: T) -> (T, T) {
    pair(cem(m.approx_f64(), q.approx_f64(), x.approx_f64()))
}

/// Odd Mathieu function `se_m(x, q)` and its derivative, as
/// `scipy.special.mathieu_sem(m, q, x)`.
///
/// As [`mathieu_cem`], with `x` in degrees and the same accuracy, limits and dependence on the
/// platform's libm (on macOS 5 of the 9 xsref values named there are of `se_m`, with a largest
/// difference of `2.52e-15`). The sign is that of `se_m'(0, q) > 0`. `se_0` is `(0, 0)`, as in
/// SciPy.
///
/// `Df64` (feature `xprec`) uses the **`f64` fallback**: the arguments are rounded to `f64`
/// and the result has `f64`-level accuracy.
///
/// # Examples
///
/// ```
/// use tsci_specials::mathieu_sem;
///
/// // se_2(x, 0) = sin 2x, at 15 degrees.
/// let (se, derivative) = mathieu_sem(2.0_f64, 0.0, 15.0);
/// assert!((se - 0.5).abs() < 1e-14);
/// assert!((derivative - 3.0_f64.sqrt()).abs() < 1e-14);
/// ```
pub fn mathieu_sem<T: Real>(m: T, q: T, x: T) -> (T, T) {
    pair(sem(m.approx_f64(), q.approx_f64(), x.approx_f64()))
}

/// Modified Mathieu function of the first kind `Mc_m^(1)(x, sqrt(q))` and its derivative, as
/// `scipy.special.mathieu_modcem1(m, q, x)` (DLMF 28.20(iv)).
///
/// `x` is the real radial coordinate, not an angle. `(NaN, NaN)` if `m` is not a non-negative
/// integer, if `q < 0`, if an argument is not finite or `sqrt(q) e^|x|` overflows, and where
/// 251 coefficients are too few (see [`mathieu_cem`]). `q = 0` gives SciPy's value, which is
/// NaN for most orders.
///
/// # Accuracy
///
/// Let `w = 1 + sqrt(q) (e^x + e^-x)`. For `w <= 7e5`, the range validated against mpmath, the
/// value `f` has an error of at most `1e-6 (|f| + |f'| / w)` and the derivative `f'` of at most
/// `1e-6 (|f'| + w |f|)`. No bound is stated for larger `w`, where the rounding of
/// `sqrt(q) e^|x|` alone gives about `ε w`. Most results are good to `1e-13`. The larger errors
/// occur where the series of products of Bessel functions cancel (`m` above about `sqrt(q)`,
/// small `|x|`).
///
/// SciPy's own value is returned where a second evaluation (DLMF 28.24 about the largest
/// Fourier coefficient) confirms it within that bound, and the second evaluation elsewhere.
/// SciPy loses every digit without a sign of it for larger orders (`m = 10, q = 0.1`; `m = 20, q = 10`) and, for the second
/// kind, for `x` below about -1.
///
/// `Df64` (feature `xprec`) uses the **`f64` fallback**: the arguments are rounded to `f64`
/// and the result has `f64`-level accuracy.
///
/// # Examples
///
/// ```
/// use tsci_specials::{mathieu_modcem1, mathieu_modcem2};
///
/// // The Wronskian of the two kinds is 2 / pi (DLMF 28.20.21).
/// let (f, df) = mathieu_modcem1(2.0_f64, 1.5, 0.75);
/// let (g, dg) = mathieu_modcem2(2.0_f64, 1.5, 0.75);
/// assert!((f * dg - df * g - 2.0 / core::f64::consts::PI).abs() < 1e-13);
/// ```
pub fn mathieu_modcem1<T: Real>(m: T, q: T, x: T) -> (T, T) {
    let (m, q, x) = (m.approx_f64(), q.approx_f64(), x.approx_f64());
    pair(modified(true, Radial::First, m, q, x))
}

/// Modified Mathieu function of the second kind `Mc_m^(2)(x, sqrt(q))` and its derivative, as
/// `scipy.special.mathieu_modcem2(m, q, x)` (DLMF 28.20(iv)).
///
/// Arguments, limits and accuracy are those of [`mathieu_modcem1`]. An overflow gives an
/// infinity of the right sign.
///
/// For `x` below about -1 SciPy is wrong by many orders of magnitude (`4e104` for `-9.8e4` at
/// `m = 10, q = 10, x = -10`); here the function is reflected to `x > 0`.
///
/// `Df64` (feature `xprec`) uses the **`f64` fallback**: the arguments are rounded to `f64`
/// and the result has `f64`-level accuracy.
///
/// # Examples
///
/// ```
/// use tsci_specials::mathieu_modcem2;
///
/// let (f, _) = mathieu_modcem2(10.0_f64, 10.0, -10.0);
/// assert!((f / -98313.64125537529 - 1.0).abs() < 1e-10);
/// ```
pub fn mathieu_modcem2<T: Real>(m: T, q: T, x: T) -> (T, T) {
    let (m, q, x) = (m.approx_f64(), q.approx_f64(), x.approx_f64());
    pair(modified(true, Radial::Second, m, q, x))
}

/// Modified Mathieu function of the first kind `Ms_m^(1)(x, sqrt(q))` and its derivative, as
/// `scipy.special.mathieu_modsem1(m, q, x)` (DLMF 28.20(iv)).
///
/// Arguments, limits and accuracy are those of [`mathieu_modcem1`], for `m >= 1`.
///
/// `Df64` (feature `xprec`) uses the **`f64` fallback**: the arguments are rounded to `f64`
/// and the result has `f64`-level accuracy.
///
/// # Examples
///
/// ```
/// use tsci_specials::mathieu_modsem1;
///
/// // Odd in x.
/// let (f, df) = mathieu_modsem1(1.0_f64, 2.0, 0.5);
/// let (g, dg) = mathieu_modsem1(1.0_f64, 2.0, -0.5);
/// assert!((f + g).abs() < 1e-14 && (df - dg).abs() < 1e-14);
/// ```
pub fn mathieu_modsem1<T: Real>(m: T, q: T, x: T) -> (T, T) {
    let (m, q, x) = (m.approx_f64(), q.approx_f64(), x.approx_f64());
    pair(modified(false, Radial::First, m, q, x))
}

/// Modified Mathieu function of the second kind `Ms_m^(2)(x, sqrt(q))` and its derivative, as
/// `scipy.special.mathieu_modsem2(m, q, x)` (DLMF 28.20(iv)).
///
/// As [`mathieu_modcem2`], for `m >= 1`.
///
/// `Df64` (feature `xprec`) uses the **`f64` fallback**: the arguments are rounded to `f64`
/// and the result has `f64`-level accuracy.
///
/// # Examples
///
/// ```
/// use tsci_specials::{mathieu_modsem1, mathieu_modsem2};
///
/// let (f, df) = mathieu_modsem1(3.0_f64, 4.0, 0.25);
/// let (g, dg) = mathieu_modsem2(3.0_f64, 4.0, 0.25);
/// assert!((f * dg - df * g - 2.0 / core::f64::consts::PI).abs() < 1e-13);
/// ```
pub fn mathieu_modsem2<T: Real>(m: T, q: T, x: T) -> (T, T) {
    let (m, q, x) = (m.approx_f64(), q.approx_f64(), x.approx_f64());
    pair(modified(false, Radial::Second, m, q, x))
}
