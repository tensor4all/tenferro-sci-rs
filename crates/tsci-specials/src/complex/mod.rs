//! Special functions of a complex argument `z: num_complex::Complex<T>`.
//!
//! # API and naming rule
//!
//! Complex-argument special functions live in this module under their
//! **SciPy names** (for example `gamma`, `loggamma`, `rgamma`, `digamma`,
//! matching `scipy.special.<name>`), taking and returning
//! [`num_complex::Complex<T>`] for `T: Real` (`f64` always, and `xprec::Df64`
//! when the `xprec` feature is enabled):
//!
//! ```text
//! tsci_specials::complex::<name>(z: Complex<T>) -> Complex<T>
//! ```
//!
//! * The real-valued API at the crate root (such as [`crate::gamma`],
//!   [`crate::lgamma`], [`crate::rgamma`], [`crate::digamma`]) is unchanged.
//!   In particular, `complex::loggamma` follows `scipy.special.loggamma`
//!   (principal complex `ln Γ(z)`), whereas [`crate::lgamma`] computes real
//!   `ln |Γ(x)|`.
//! * Functions do **not** carry a `_complex` suffix.
//! * There is **no** trait overloading across real and complex arguments.
//!
//! Every future complex family added to `tsci-specials` (error functions,
//! exponential integrals, Bessel and Airy functions, hypergeometric functions,
//! and miscellaneous complex specials) follows this same module layout and
//! SciPy-name convention.
//!
//! # Evaluation strategies
//!
//! As at the crate root, each function dispatches on `<T as Real>::STRATEGY`:
//!
//! * **`f64`** (`Strategy::F64Kernels`) runs kernels ported closely from
//!   SciPy's [xsf](https://github.com/scipy/xsf) and validated against xsref's
//!   complex (`cd-cd`) tables at the `gcc-linux-x86_64` tolerance column.
//! * **`Df64`** (`Strategy::Adaptive`, behind the opt-in `xprec` feature) runs
//!   independent precision-adaptive algorithms written from the DLMF (or a
//!   documented `f64` fallback where double-double accuracy is out of reach;
//!   all gamma-family and erf-family functions here use genuine adaptive
//!   double-double algorithms; the Bessel, Hankel and Airy functions use the
//!   documented `f64` fallback, see their module documentation).
//!
//! # Bessel, Hankel and Airy functions
//!
//! Complex Bessel, Hankel and Airy functions (`scipy.special.jv`, `yv`, `iv`,
//! `kv`, `hankel1`, `hankel2`, their exponentially scaled `…e` variants, and
//! `airy`, `airye`) of a real order `v` and a complex argument `z`.
//!
//! **`f64`** runs the port of xsf's `cpu/bessel.h` and `cpu/airy.h` complex
//! wrappers (`crate::xsf::bessel_complex`) over the AMOS port
//! (`crate::xsf::amos`, TOMS Algorithm 644 through xsf's `cpu/amos/amos.h`),
//! both at scipy/xsf@92888e60c07b78ee6c6709b1d50a4f6079abf43d.
//!
//! **`Df64`** (feature `xprec`) uses the documented `f64` fallback: the order
//! and argument are rounded to `f64` (the low words are dropped), the `f64`
//! path is evaluated, and the result is lifted with a zero low word. Its
//! accuracy is therefore the `f64` accuracy (xsref's `gcc-linux-x86_64`
//! tolerance column), not double-double accuracy.
//!
//! Error reporting follows xsf without its global `sf_error` flag: where AMOS
//! reports an invalid input, overflow (except in the cases xsf maps to a signed
//! infinity), complete loss of significance or non-convergence, the result is
//! `(NaN, NaN)`; underflow and partial loss of significance keep the computed
//! value. NaN in `v` or `z` gives `(NaN, NaN)`.
//! In particular, for `|z|` or `|v|` above `0.5 / tol ≈ 2.25e15` AMOS reports
//! complete loss of significance and the result is `(NaN, NaN)`, as in xsf
//! and SciPy, although the function is finite (or infinite) there.

mod bessel;
mod erf_generic;
mod gamma_generic;
pub(crate) mod helpers;

use num_complex::Complex;

use crate::real::{Real, Strategy};
use crate::xsf::complex_gamma as xsf_cg;
use crate::xsf::faddeeva as xsf_fad;

pub use self::bessel::{
    airy, airye, hankel1, hankel1e, hankel2, hankel2e, iv, ive, jv, jve, kv, kve, yv, yve,
};
use self::helpers::{from_c64, to_c64};

/// Complex gamma function `Γ(z)` (DLMF 5.2.1).
///
/// Meromorphic on `ℂ` with simple poles at `z = 0, -1, -2, …`, where it returns
/// `(NaN, NaN)` without setting any global error flag. Non-finite inputs return
/// `(NaN, NaN)`, matching SciPy's `xsf::gamma`.
///
/// For `f64`, delegates to the `xsf` port (`xsf/gamma.h` + `xsf/loggamma.h`);
/// for `Df64` (feature `xprec`), evaluates the DLMF-based precision-adaptive
/// algorithm (`loggamma` + complex exponential, with real-axis and small-`z`
/// fast paths) to `2e-29 + 4 ε |loggamma(z)|` (`ε = 2^-106`) relative on finite
/// **well-scaled** results (`cexp(loggamma(z))` turns absolute error in
/// `loggamma(z)` into phase/magnitude error scaling with `|loggamma(z)|`).
/// `Df64` results in the subnormal range lose the low word (for example,
/// `gamma(-170.5 + 0.5i) ≈ 1.1e-308` has ~`2.4e-16` relative error); the
/// stated bound covers finite **well-scaled** results only.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::gamma;
///
/// // Γ(5) = 24, Γ(1 + i) ≈ 0.49801566811835604 - 0.15494982830181068 i
/// assert_eq!(gamma(Complex::new(5.0_f64, 0.0)), Complex::new(24.0, 0.0));
/// let g = gamma(Complex::new(1.0_f64, 1.0));
/// assert!((g.re - 0.49801566811835604).abs() < 1e-14);
/// assert!((g.im + 0.15494982830181068).abs() < 1e-14);
/// assert!(gamma(Complex::new(-2.0_f64, 0.0)).re.is_nan());
/// ```
pub fn gamma<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_cg::gamma_complex(to_c64(z))),
        Strategy::Adaptive => gamma_generic::gamma(z),
    }
}

/// Principal branch of the complex log-gamma function `log Γ(z)` (DLMF 5.1.1).
///
/// Analytic on `ℂ \ (-∞, 0]` with branch cut along the negative real axis
/// (continuous from above: for `x < 0` with `y = +0`, `Im(loggamma(x + 0i))`
/// agrees with the upper-half-plane limit, and conjugate symmetry holds for
/// `y = -0`). At non-positive integers (`0, -1, -2, …`) it returns `(NaN, NaN)`.
///
/// Unlike the real crate-root [`crate::lgamma`] (which computes `ln|Γ(x)|`),
/// `complex::loggamma` returns the principal complex logarithm `ln Γ(z)`,
/// matching `scipy.special.loggamma`.
///
/// For `f64`, delegates to the `xsf` port (`xsf/loggamma.h`); for `Df64`
/// (feature `xprec`), evaluates the DLMF / Hare (1997) precision-adaptive
/// algorithm (Maclaurin series in `|z - 1| < 0.40` and `|z - 2| < 0.80`,
/// reflection for `Re(z) < 0.1`, backward recurrence and 30-term Stirling
/// expansion) to `1e-29` relative.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::loggamma;
///
/// assert_eq!(loggamma(Complex::new(1.0_f64, 0.0)), Complex::new(0.0, 0.0));
/// // On the negative real axis (from above): Im(loggamma(-0.5 + 0i)) = -π
/// let lg = loggamma(Complex::new(-0.5_f64, 0.0));
/// assert!((lg.re - 1.2655121234846454).abs() < 1e-14);
/// assert!((lg.im + core::f64::consts::PI).abs() < 1e-14);
/// ```
pub fn loggamma<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_cg::loggamma_complex(to_c64(z))),
        Strategy::Adaptive => gamma_generic::loggamma(z),
    }
}

/// Complex reciprocal gamma function `1 / Γ(z)` (DLMF 5.2.1).
///
/// Entire on `ℂ` with simple zeros at `z = 0, -1, -2, …`, where it returns
/// `(0, 0)`. Non-finite inputs return `(NaN, NaN)`, matching SciPy's
/// `xsf::rgamma`.
///
/// For `f64`, delegates to the `xsf` port (`xsf/loggamma.h`); for `Df64`
/// (feature `xprec`), evaluates the DLMF-based precision-adaptive algorithm
/// (`exp(-loggamma(z))`, with real-axis and small-`z` fast paths) to
/// `2e-29 + 4 ε |loggamma(z)|` (`ε = 2^-106`) relative on finite
/// **well-scaled** results. `Df64` results in the subnormal range lose the low
/// word, so the stated bound covers finite **well-scaled** results only.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::{gamma, rgamma};
///
/// assert_eq!(rgamma(Complex::new(-3.0_f64, 0.0)), Complex::new(0.0, 0.0));
/// let z = Complex::new(1.5_f64, 2.0);
/// let prod = gamma(z) * rgamma(z);
/// assert!((prod.re - 1.0).abs() < 1e-14);
/// assert!(prod.im.abs() < 1e-14);
/// ```
pub fn rgamma<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_cg::rgamma_complex(to_c64(z))),
        Strategy::Adaptive => gamma_generic::rgamma(z),
    }
}

/// Complex digamma function `ψ(z) = Γ'(z) / Γ(z)` (DLMF 5.2.2).
///
/// Meromorphic on `ℂ` with simple poles at `z = 0, -1, -2, …`, where it returns
/// `(NaN, NaN)`. For non-finite inputs, `(+∞, y)` with finite `y` returns
/// `(+∞, 0)` and all other non-finite inputs return `(NaN, NaN)`, matching
/// `xsf::digamma`.
///
/// For `f64`, delegates to the `xsf` port (`xsf/digamma.h`); for `Df64`
/// (feature `xprec`), evaluates the DLMF-based precision-adaptive algorithm
/// (Taylor series about the zeros near `1.4616` and `-0.5041`, reflection
/// `ψ(z) = ψ(1 - z) - π cot(π z)` for `Re(z) < 0`, recurrence and 30-term
/// asymptotic series for `|z| >= 22`) to `1e-29` relative.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::digamma;
///
/// // ψ(1) = -γ, ψ(z + 1) = ψ(z) + 1/z
/// let z = Complex::new(1.0_f64, 1.0);
/// let lhs = digamma(z + Complex::new(1.0, 0.0));
/// let rhs = digamma(z) + Complex::new(1.0, 0.0) / z;
/// assert!((lhs - rhs).norm() < 1e-14);
/// ```
pub fn digamma<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_cg::digamma_complex(to_c64(z))),
        Strategy::Adaptive => gamma_generic::digamma(z),
    }
}

/// Complex error function `erf(z)` (DLMF 7.2.1).
///
/// Entire on `ℂ`, satisfying `erf(-z) = -erf(z)` and
/// `erf(conj(z)) = conj(erf(z))`. Along the imaginary axis,
/// `erf(i y) = i erfi(y)`.
///
/// For `f64`, delegates to the `xsf` port (`xsf/faddeeva.h`, MIT /
/// BSD-3-Clause); for `Df64` (feature `xprec`), evaluates the DLMF-based
/// precision-adaptive algorithm (Maclaurin series for `|z| < 1.5`, exact
/// Hermite Taylor expansion about `i y` near the imaginary axis, and
/// `1 - exp(-z^2) w(i z)` via Poisson summation and Laplace's continued
/// fraction elsewhere) to `2e-29 + 8 ε |z|^2` (`ε = 2^-106`) relative where
/// `exp(-z^2)` is active and `2e-29` in the asymptotic regime (subnormal
/// results lose the low word).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::erf;
///
/// // erf(0) = 0, erf(1 + i) ≈ 1.3161512816979476 + 0.19045346923783468 i
/// assert_eq!(erf(Complex::new(0.0_f64, 0.0)), Complex::new(0.0, 0.0));
/// let v = erf(Complex::new(1.0_f64, 1.0));
/// assert!((v.re - 1.3161512816979476).abs() < 1e-14);
/// assert!((v.im - 0.19045346923783468).abs() < 1e-14);
/// ```
pub fn erf<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_fad::erf_complex(to_c64(z))),
        Strategy::Adaptive => erf_generic::erf(z),
    }
}

/// Complex complementary error function `erfc(z) = 1 - erf(z)` (DLMF 7.2.2).
///
/// Entire on `ℂ`, satisfying `erfc(-z) = 2 - erfc(z)` and
/// `erfc(conj(z)) = conj(erfc(z))`.
///
/// For `f64`, delegates to the `xsf` port (`xsf/faddeeva.h`); for `Df64`
/// (feature `xprec`), evaluates `exp(-z^2) w(i z)` (for `Re(z) >= 0`) and
/// `2 - exp(-z^2) w(-i z)` (for `Re(z) < 0`) with exact power-of-two scaling
/// to `2e-29 + 8 ε |z|^2` (`ε = 2^-106`) relative where `exp(-z^2)` is active
/// and `2e-29` in the asymptotic regime (subnormal results lose the low word).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::{erf, erfc};
///
/// let z = Complex::new(1.0_f64, 0.5);
/// let sum = erf(z) + erfc(z);
/// assert!((sum.re - 1.0).abs() < 1e-14);
/// assert!(sum.im.abs() < 1e-14);
/// ```
pub fn erfc<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_fad::erfc_complex(to_c64(z))),
        Strategy::Adaptive => erf_generic::erfc(z),
    }
}

/// Complex scaled complementary error function `erfcx(z) = exp(z^2) erfc(z)`
/// (DLMF 7.2.3).
///
/// Entire on `ℂ`, related to the Faddeeva function by `erfcx(z) = w(i z)`.
///
/// For `f64`, delegates to the `xsf` port (`xsf/faddeeva.h`); for `Df64`
/// (feature `xprec`), evaluates the DLMF-based precision-adaptive `wofz(i z)`
/// to `2e-29` relative for `Re(z) >= 0` and `2e-29 + 8 ε |z|^2` (`ε = 2^-106`)
/// for `Re(z) < 0` where `exp(z^2)` is active (condition-limited near zeros of
/// `erfc`).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::{erfcx, wofz};
///
/// let z = Complex::new(1.5_f64, -0.75);
/// let a = erfcx(z);
/// let b = wofz(Complex::new(-z.im, z.re));
/// assert!((a - b).norm() < 1e-14);
/// ```
pub fn erfcx<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_fad::erfcx_complex(to_c64(z))),
        Strategy::Adaptive => erf_generic::erfcx(z),
    }
}

/// Complex imaginary error function `erfi(z) = -i erf(i z)` (DLMF 7.2.5).
///
/// Entire on `ℂ`, real on the real axis, satisfying `erfi(-z) = -erfi(z)` and
/// `erfi(conj(z)) = conj(erfi(z))`.
///
/// For `f64`, delegates to the `xsf` port (`xsf/faddeeva.h`); for `Df64`
/// (feature `xprec`), evaluates `-i erf(i z)` via the DLMF-based
/// precision-adaptive `erf` to `2e-29 + 8 ε |z|^2` (`ε = 2^-106`) relative
/// where `exp(z^2)` is active and `2e-29` in the asymptotic regime (subnormal
/// results lose the low word).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::{erf, erfi};
///
/// let z = Complex::new(0.5_f64, 1.0);
/// let iz = Complex::new(-z.im, z.re);
/// let lhs = erfi(z);
/// let rhs = Complex::new(0.0, -1.0) * erf(iz);
/// assert!((lhs - rhs).norm() < 1e-14);
/// ```
pub fn erfi<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_fad::erfi_complex(to_c64(z))),
        Strategy::Adaptive => erf_generic::erfi(z),
    }
}

/// Complex Dawson's integral `F(z) = (√π / 2) exp(-z^2) erfi(z)` (DLMF 7.2.5).
///
/// Entire on `ℂ`, real on the real axis, satisfying `F(-z) = -F(z)` and
/// `F(conj(z)) = conj(F(z))`.
///
/// For `f64`, delegates to the `xsf` port (`xsf/faddeeva.h`); for `Df64`
/// (feature `xprec`), evaluates the DLMF-based precision-adaptive algorithm
/// (Maclaurin series for `|z| < 1.5`, exact ODE Taylor recurrence near the
/// real axis for `|Re(z)| < 9.5`, asymptotic series for `|Re(z)| >= 9.5` and
/// `|Im(z)| <= 1`, and `(√π / 2) i (exp(-z^2) - w(z))` elsewhere) to
/// `2e-29 + 8 ε |z|^2` (`ε = 2^-106`) relative where `exp(-z^2)` is active and
/// `2e-29` in the asymptotic regime.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::dawsn;
///
/// // D(1 + i) ≈ 0.9903730923223614 - 0.6388730515644433 i
/// let v = dawsn(Complex::new(1.0_f64, 1.0));
/// assert!((v.re - 0.9903730923223614).abs() < 1e-14);
/// assert!((v.im + 0.6388730515644433).abs() < 1e-14);
/// ```
pub fn dawsn<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_fad::dawsn_complex(to_c64(z))),
        Strategy::Adaptive => erf_generic::dawsn(z),
    }
}

/// Complex Faddeeva function `w(z) = exp(-z^2) erfc(-i z)` (DLMF 7.2.3).
///
/// Entire on `ℂ`, satisfying `w(-conj(z)) = conj(w(z))` and
/// `w(-z) = 2 exp(-z^2) - w(z)`. On the real axis `Re w(x) = exp(-x^2)` and
/// `Im w(x) = (2 / √π) F(x)`; on the imaginary axis `w(i y) = erfcx(y)`.
///
/// For `f64`, delegates to the `xsf` port (`xsf/faddeeva.h`); for `Df64`
/// (feature `xprec`), evaluates the DLMF-based precision-adaptive algorithm
/// (Laplace's continued fraction for large `|z|` away from the real axis,
/// Poisson summation with exact dyadic step `a = 11/32` in the bounded strip,
/// and DLMF 7.4.3 symmetry for `Im(z) < 0`) to `2e-29` relative for
/// `Im(z) >= 0` and `2e-29 + 8 ε |z|^2` (`ε = 2^-106`) for `Im(z) < 0` where
/// `exp(-z^2)` is active (condition-limited near zeros of `w`).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::wofz;
///
/// // w(0) = 1, w(1 + i) ≈ 0.3047442052569126 + 0.20821893820283164 i
/// assert_eq!(wofz(Complex::new(0.0_f64, 0.0)), Complex::new(1.0, 0.0));
/// let v = wofz(Complex::new(1.0_f64, 1.0));
/// assert!((v.re - 0.3047442052569126).abs() < 1e-14);
/// assert!((v.im - 0.20821893820283164).abs() < 1e-14);
/// ```
pub fn wofz<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_fad::wofz_complex(to_c64(z))),
        Strategy::Adaptive => erf_generic::wofz(z),
    }
}
