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
//! As at the crate root, functions with an adaptive implementation dispatch on
//! `<T as Real>::STRATEGY`. Documented f64-only fallbacks share one kernel:
//!
//! * **`f64`** (`Strategy::F64Kernels`) runs kernels ported closely from
//!   SciPy's [xsf](https://github.com/scipy/xsf) and validated against xsref's
//!   complex (`cd-cd`) tables at the `gcc-linux-x86_64` tolerance column.
//! * **`Df64`** (`Strategy::Adaptive`, behind the opt-in `xprec` feature) runs
//!   independent precision-adaptive algorithms written from the DLMF (or a
//!   documented `f64` fallback where double-double accuracy is out of reach;
//!   the gamma-family and erf-family functions, `sinpi`, `cospi`, `log1p`,
//!   `expm1`, `xlogy`, `xlog1py`, `lambertw` and `kelvin` use genuine adaptive
//!   double-double algorithms; `riemann_zeta`, `modified_fresnel_plus`,
//!   `modified_fresnel_minus`, and the Bessel, Hankel and Airy functions use
//!   the documented `f64` fallback, see below). The exponential integrals and
//!   hypergeometric functions also use the documented `f64` fallback for all
//!   input components and real parameters.
//!
//! # Bessel, Hankel and Airy functions
//!
//! Complex Bessel, Hankel and Airy functions (`scipy.special.jv`, `yv`, `iv`,
//! `kv`, `hankel1`, `hankel2`, their exponentially scaled `…e` variants, and
//! `airy`, `airye`) of a real order `v` and a complex argument `z`, and the
//! derivatives with respect to `z` (`jvp`, `yvp`, `ivp`, `kvp`, `h1vp`,
//! `h2vp`), which are finite sums of the unscaled functions.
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
mod expint_hypergeom;
pub use expint_hypergeom::{exp1, expi, hyp1f1, hyp2f1, shichi, sici};
mod gamma_generic;
pub(crate) mod helpers;
pub(crate) mod misc_generic;

use num_complex::Complex;

use crate::real::{Real, Strategy};
use crate::xsf::complex_gamma as xsf_cg;
use crate::xsf::complex_misc as xsf_misc;
use crate::xsf::faddeeva as xsf_fad;

pub use self::bessel::{
    airy, airye, h1vp, h2vp, hankel1, hankel1e, hankel2, hankel2e, iv, ive, ivp, jv, jve, jvp, kv,
    kve, kvp, yv, yve, yvp,
};
use self::helpers::{cis_finite, from_c64, to_c64};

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
/// For an infinite or NaN component, both types return the special values of
/// SciPy (the `xsf` port), signs of zero included.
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
        Strategy::Adaptive if cis_finite(z) => erf_generic::erf(z),
        // Non-finite input: the xsf special values (those of SciPy) for every `T`.
        _ => from_c64(xsf_fad::erf_complex(to_c64(z))),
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
/// For an infinite or NaN component, both types return the special values of
/// SciPy (the `xsf` port), signs of zero included.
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
        Strategy::Adaptive if cis_finite(z) => erf_generic::erfc(z),
        // Non-finite input: the xsf special values (those of SciPy) for every `T`.
        _ => from_c64(xsf_fad::erfc_complex(to_c64(z))),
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
/// For an infinite or NaN component, both types return the special values of
/// SciPy (the `xsf` port), signs of zero included.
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
        Strategy::Adaptive if cis_finite(z) => erf_generic::erfcx(z),
        // Non-finite input: the xsf special values (those of SciPy) for every `T`.
        _ => from_c64(xsf_fad::erfcx_complex(to_c64(z))),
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
/// For an infinite or NaN component, both types return the special values of
/// SciPy (the `xsf` port), signs of zero included.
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
        Strategy::Adaptive if cis_finite(z) => erf_generic::erfi(z),
        // Non-finite input: the xsf special values (those of SciPy) for every `T`.
        _ => from_c64(xsf_fad::erfi_complex(to_c64(z))),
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
/// The `f64` near-real-axis path evaluates `F'(x)` with a Padé approximation
/// to its asymptotic series for `|x| >= 18`, avoiding cancellation in
/// `1 - 2 x F(x)`.
///
/// For an infinite or NaN component, both types return the special values of
/// SciPy (the `xsf` port), signs of zero included.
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
        Strategy::Adaptive if cis_finite(z) => erf_generic::dawsn(z),
        // Non-finite input: the xsf special values (those of SciPy) for every `T`.
        _ => from_c64(xsf_fad::dawsn_complex(to_c64(z))),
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
/// For an infinite or NaN component, both types return the special values of
/// SciPy (the `xsf` port), signs of zero included.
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
        Strategy::Adaptive if cis_finite(z) => erf_generic::wofz(z),
        // Non-finite input: the xsf special values (those of SciPy) for every `T`.
        _ => from_c64(xsf_fad::wofz_complex(to_c64(z))),
    }
}

/// Complex `sin(π z)` (DLMF 4.28.7 with `z ↦ π z`).
///
/// Entire on `ℂ`; exact zeros at the integers on the real axis (the reduction of
/// `x` modulo 2 is exact), `sinpi(conj(z)) = conj(sinpi(z))`. Where `cosh(π y)`
/// overflows the parts are `±∞` (or a signed zero where `sin(π x)` or `cos(π x)`
/// is zero), as `xsf::sinpi`.
///
/// For `f64`, delegates to the `xsf` port (`xsf/trig.h`); for `Df64` (feature
/// `xprec`), evaluates `sin(π x) cosh(π y) + i cos(π x) sinh(π y)` in
/// double-double with the crate's exactly reduced real `sinpi`/`cospi`, to
/// `2e-29 + 4 ε |π y|` (`ε = 2^-106`) relative (the rounding of `π y` enters
/// `cosh` and `sinh` multiplied by `|π y|`).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::sinpi;
///
/// assert_eq!(sinpi(Complex::new(3.0_f64, 0.0)).re, 0.0);
/// // sin(π (1/2 + i)) = cosh(π)
/// let v = sinpi(Complex::new(0.5_f64, 1.0));
/// assert!((v.re - core::f64::consts::PI.cosh()).abs() < 1e-13);
/// assert!(v.im.abs() < 1e-15);
/// ```
pub fn sinpi<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_cg::sinpi_complex(to_c64(z))),
        Strategy::Adaptive => helpers::csinpi(z),
    }
}

/// Complex `cos(π z)` (DLMF 4.28.8 with `z ↦ π z`).
///
/// Entire on `ℂ`; exact zeros at the half-integers on the real axis,
/// `cospi(conj(z)) = conj(cospi(z))`.
///
/// For `f64`, delegates to the `xsf` port (`xsf/trig.h`); for `Df64` (feature
/// `xprec`), evaluates `cos(π x) cosh(π y) - i sin(π x) sinh(π y)` in
/// double-double to `2e-29 + 4 ε |π y|` (`ε = 2^-106`) relative.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::{cospi, sinpi};
///
/// assert_eq!(cospi(Complex::new(0.5_f64, 0.0)).re, 0.0);
/// // cos²(π z) + sin²(π z) = 1
/// let z = Complex::new(0.3_f64, -0.7);
/// let (c, s) = (cospi(z), sinpi(z));
/// assert!((c * c + s * s - Complex::new(1.0, 0.0)).norm() < 1e-14);
/// ```
pub fn cospi<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_cg::cospi_complex(to_c64(z))),
        Strategy::Adaptive => helpers::ccospi(z),
    }
}

/// Complex `log(1 + z)`, principal branch (DLMF 4.2.3 at `1 + z`).
///
/// Analytic on `ℂ \ (-∞, -1]`; for real `z >= -1` the real `log1p` (imaginary
/// part `+0`). `log1p(-1) = -∞`.
///
/// For `f64`, delegates to the `xsf` port (`xsf/log.h`, with `|1 + z|² - 1` in
/// double-double where it cancels); for `Df64` (feature `xprec`), sums
/// `|1 + z|² - 1 = 2x + x² + y²` exactly from the words of `z` and returns
/// `(1/2) log1p(|1 + z|² - 1) + i ph(1 + z)` (or `ln(1 + z)` directly where
/// `|1 + z| < 1/2` or `|z| >= 4`) to `4e-30` relative, also next to the circle
/// `|1 + z| = 1` where the real part cancels.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::log1p;
///
/// // log(1 + i) = ln(2)/2 + iπ/4
/// let v = log1p(Complex::new(0.0_f64, 1.0));
/// assert!((v.re - 0.5 * core::f64::consts::LN_2).abs() < 1e-16);
/// assert!((v.im - core::f64::consts::FRAC_PI_4).abs() < 1e-16);
/// // accurate for tiny |z|
/// let t = log1p(Complex::new(1e-20_f64, 1e-20));
/// assert!((t.re - 1e-20).abs() < 1e-35 && (t.im - 1e-20).abs() < 1e-35);
/// ```
pub fn log1p<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_misc::log1p_complex(to_c64(z))),
        Strategy::Adaptive => misc_generic::log1p(z),
    }
}

/// Complex `exp(z) - 1` (DLMF 4.2.19).
///
/// Entire on `ℂ`: `Re = expm1(x) cos y + (cos y - 1)` and `Im = e^x sin y`, which
/// keeps the relative accuracy of both parts for small `|z|`. The real part has an
/// inherent cancellation where `e^x cos y = 1` (`x = -ln cos y`), as in xsf.
///
/// For `f64`, delegates to the `xsf` port (`xsf/cpu/exp.h`); for `Df64` (feature
/// `xprec`), evaluates the same formula in double-double to
/// `1e-30 · (|expm1(x) cos y| + |cos y - 1| + |e^x sin y|) / |expm1(z)|`
/// relative (`1e-30` where the real part does not cancel).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::expm1;
///
/// // exp(iπ) - 1 = -2
/// let v = expm1(Complex::new(0.0_f64, core::f64::consts::PI));
/// assert!((v.re + 2.0).abs() < 1e-15 && v.im.abs() < 1e-15);
/// let t = expm1(Complex::new(1e-20_f64, -1e-20));
/// assert!((t.re - 1e-20).abs() < 1e-35 && (t.im + 1e-20).abs() < 1e-35);
/// ```
pub fn expm1<T: Real>(z: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_misc::expm1_complex(to_c64(z))),
        Strategy::Adaptive => misc_generic::expm1(z),
    }
}

/// Complex `x log(y)` with the principal `log` (DLMF 4.2.3), and `0` at `x = 0`
/// for every `y` that is not NaN (`scipy.special.xlogy`).
///
/// For `f64`, delegates to the `xsf` port (`xsf/log.h`); for `Df64` (feature
/// `xprec`), multiplies `x` by a double-double `log(y)` whose real part is
/// computed from an exactly summed `|y|² - 1` next to `|y| = 1`, to `4e-30`
/// relative.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::xlogy;
///
/// let zero = Complex::new(0.0_f64, 0.0);
/// assert_eq!(xlogy(zero, zero), zero);
/// // 2 log(-1) = 2πi
/// let v = xlogy(Complex::new(2.0_f64, 0.0), Complex::new(-1.0, 0.0));
/// assert!(v.re.abs() < 1e-15 && (v.im - 2.0 * core::f64::consts::PI).abs() < 1e-15);
/// ```
pub fn xlogy<T: Real>(x: Complex<T>, y: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_misc::xlogy_complex(to_c64(x), to_c64(y))),
        Strategy::Adaptive => misc_generic::xlogy(x, y),
    }
}

/// Complex `x log(1 + y)` with the principal `log`, and `0` at `x = 0` for every
/// `y` that is not NaN (`scipy.special.xlog1py`).
///
/// For `f64`, delegates to the `xsf` port (`xsf/log.h`); for `Df64` (feature
/// `xprec`), multiplies `x` by [`log1p`]`(y)` to `4e-30` relative.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::{log1p, xlog1py};
///
/// let x = Complex::new(1.5_f64, -0.5);
/// let y = Complex::new(-0.25_f64, 0.75);
/// assert!((xlog1py(x, y) - x * log1p(y)).norm() < 1e-15);
/// ```
pub fn xlog1py<T: Real>(x: Complex<T>, y: Complex<T>) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_misc::xlog1py_complex(to_c64(x), to_c64(y))),
        Strategy::Adaptive => misc_generic::xlog1py(x, y),
    }
}

/// Complex Riemann zeta function `ζ(z)` (DLMF 25.2.1, continued by DLMF 25.4.2).
///
/// Meromorphic with a simple pole at `z = 1`. Real `z` (imaginary part `±0`) gives
/// the real `ζ` with imaginary part `+0`, so `riemann_zeta(1) = (+∞, 0)` as xsf.
/// xsf returns `(NaN, NaN)` where its
/// Euler–Maclaurin error estimate exceeds `0.1` and for `0 <= Re(z) < 2.5`,
/// `|Im(z)| > 1e9`; so does this port.
///
/// For `f64`, delegates to the `xsf` port (`xsf/zeta.h`: Borwein's algorithm,
/// Euler–Maclaurin summation for `|Im(z)| > 34` (`> 50` for `Re(z) >= 7`) and next to
/// `z = 1 + 2πik/ln 2`, where Borwein's algorithm divides by zero, the reflection formula for
/// `Re(z) < 0.5` and a Taylor series for `|z| < 0.5`). For `Df64` (feature `xprec`)
/// this is the **`f64` fallback**: the `f64` value lifted to `Df64` (about `1e-15`
/// relative where the `f64` path is accurate, as checked against xsref's table).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::riemann_zeta;
///
/// // ζ(2) = π²/6, and the first non-trivial zero 1/2 + 14.134725141734693 i
/// let v = riemann_zeta(Complex::new(2.0_f64, 0.0));
/// assert!((v.re - core::f64::consts::PI.powi(2) / 6.0).abs() < 1e-15);
/// let r = riemann_zeta(Complex::new(0.5_f64, 14.134725141734693));
/// assert!(r.norm() < 1e-13);
/// ```
pub fn riemann_zeta<T: Real>(z: Complex<T>) -> Complex<T> {
    // Df64: documented f64 fallback.
    from_c64(xsf_misc::riemann_zeta_complex(to_c64(z)))
}

/// Branch `k` of the complex Lambert W function, the solution of `w e^w = z`
/// (DLMF 4.13.1), as `scipy.special.lambertw(z, k, tol)`.
///
/// `W_k(0) = -∞` for `k != 0` and `W₀(0) = 0`; `W_k(±∞ + iy)` follows xsf
/// (`z + 2πik` and `-z + (2k + 1)πi`). For real `z` on the real branches
/// (`k = 0`, `z > -1/e`; `k = -1`, `-1/e < z < 0`, for `Im z = -0` too, as SciPy) the crate's real
/// [`crate::lambertw`] is used (imaginary part `+0`).
///
/// Next to the branch point `z = -1/e`, `W = -1` (`|2 (e z + 1)| <= 1/4`, on the branches that
/// meet there: `k = 0`, `k = -1` for `Im z >= +0`, `k = 1` for `Im z <= -0`) both types solve
/// for `W + 1` instead of iterating on `w e^w - z`, so the value stays accurate up to the
/// branch point; `tol` is not used there.
///
/// Elsewhere, `tol` is the relative step at which xsf's `f64` Halley iteration stops
/// (`1e-8` in SciPy; the iteration converges cubically, so the value is normally
/// accurate to a few ulp). For `f64`, delegates to the `xsf` port
/// (`xsf/lambertw.h`); for `Df64` (feature `xprec`), refines the `f64` value by
/// Halley's iteration in double-double until the step is below `2^-104` relative,
/// to `1e-30 + 4 ε / |1 + W|` relative (`ε = 2^-106`).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::{expm1, lambertw};
///
/// // W(1) is the omega constant; check w e^w = z on another branch
/// let w0 = lambertw(Complex::new(1.0_f64, 0.0), 0, 1e-8);
/// assert!((w0.re - 0.5671432904097838).abs() < 1e-15 && w0.im == 0.0);
/// let z = Complex::new(-2.0_f64, 3.0);
/// let w = lambertw(z, 2, 1e-8);
/// assert!((w * w.exp() - z).norm() < 1e-13);
/// ```
pub fn lambertw<T: Real>(z: Complex<T>, k: i64, tol: f64) -> Complex<T> {
    match T::STRATEGY {
        Strategy::F64Kernels => from_c64(xsf_misc::lambertw_complex(to_c64(z), k, tol)),
        Strategy::Adaptive => misc_generic::lambertw(z, k, tol),
    }
}

/// Kelvin functions of a real argument as complex numbers,
/// `(ber x + i bei x, ker x + i kei x, ber' x + i bei' x, ker' x + i kei' x)`
/// (DLMF 10.61.1-2), as `scipy.special.kelvin`.
///
/// For `x < 0`: `Be(x) = Be(-x)`, `Be'(x) = -Be'(-x)` and the `K` functions are
/// `(NaN, NaN)`. At `x = 0`, `Ke = (+∞, -π/4)` and `Ke' = (-∞, 0)` as xsf; at
/// `x = +∞`, `Ke = Ke' = 0` (their limit; xsf returns NaN).
///
/// For `f64`, delegates to the `xsf` port (`xsf/cpu/kelvin.h` with the crate's
/// `klvna` port); for `Df64` (feature `xprec`), combines the crate's real `Df64`
/// [`crate::ber`], [`crate::bei`], [`crate::ker`], [`crate::kei`],
/// [`crate::berp`], [`crate::beip`], [`crate::kerp`] and [`crate::keip`] (whose
/// accuracy is documented there).
///
/// # Examples
///
/// ```
/// use tsci_specials::complex::kelvin;
/// use tsci_specials::{bei, ber};
///
/// let (be, ke, bep, kep) = kelvin(2.0_f64);
/// assert_eq!((be.re, be.im), (ber(2.0), bei(2.0)));
/// assert!((ke.re + 0.041664513991509534).abs() < 1e-15);
/// assert!(bep.norm() > 0.0 && kep.norm() > 0.0);
/// assert!(kelvin(-1.0_f64).1.re.is_nan());
/// ```
pub fn kelvin<T: Real>(x: T) -> (Complex<T>, Complex<T>, Complex<T>, Complex<T>) {
    match T::STRATEGY {
        Strategy::F64Kernels => {
            let (a, b, c, d) = xsf_misc::kelvin(x.approx_f64());
            (from_c64(a), from_c64(b), from_c64(c), from_c64(d))
        }
        Strategy::Adaptive => {
            let [a, b, c, d] = misc_generic::kelvin(x);
            (a, b, c, d)
        }
    }
}

/// Modified Fresnel integrals `F₊(x) = ∫_x^∞ e^{it²} dt` and
/// `K₊(x) = e^{-i(x² + π/4)} F₊(x) / √π` (DLMF 7.2.6-7 in xsf's normalization), as
/// `scipy.special.modfresnelp`; returns `(F₊(x), K₊(x))`.
///
/// For `x < 0` the reflection `F₊(-x) = √π e^{iπ/4} - F₊(x)`. xsf (and SciPy
/// 1.16.3) get the imaginary part of `F₊(x)` wrong for `x < 0`; this crate does
/// not (`docs/upstream-issues.md`).
///
/// For `f64`, delegates to the `xsf` port (`xsf/cpu/fresnel.h`, `ffk`), which
/// switches from a power series (`|x| <= 2.5`) to Miller's backward recurrence
/// (`2.5 < |x| < 5.5`) to a 12-term asymptotic expansion (`|x| >= 5.5`).
/// Measured relative error against mpmath is within `2e-13` on `|x| <= 20`,
/// peaking at `1.06e-13` at `x = 5.5` for both `F₊` and `K₊` from the
/// truncation of the 12-term asymptotic series (`1.57e-14` at `x = 2.48` at the
/// top of the power series, `8.28e-15` at `x = 5.41` in the backward
/// recurrence, `5.89e-15` for `F₊(-5.5)` and `5.71e-15` for `K₊(-5.5)`). For
/// larger `|x|`, `K₊(x >= 10)` stays within `8 ε` (`ε = 2^-53`), while
/// `0.5 - c₁` cancellation and `f64` rounding of `x²` in `sin(x²)`/`cos(x²)`
/// add `4 ε (|x| + x²)` for `F₊(x > 0)`, `4 ε |x|` for `F₊(x < 0)`, and
/// `4 ε x²` for `K₊(x < 0)`. For `Df64` (feature `xprec`) this is the **`f64`
/// fallback** (the `f64` value lifted to `Df64`, with the same accuracy).
///
/// # Examples
///
/// ```
/// use tsci_specials::complex::modified_fresnel_plus;
///
/// // F₊(0) = (√π / 2) e^{iπ/4}, K₊(0) = 1/2
/// let (f, k) = modified_fresnel_plus(0.0_f64);
/// let h = 0.5 * (0.5 * core::f64::consts::PI).sqrt();
/// assert!((f.re - h).abs() < 1e-15 && (f.im - h).abs() < 1e-15);
/// assert_eq!((k.re, k.im), (0.5, 0.0));
/// ```
pub fn modified_fresnel_plus<T: Real>(x: T) -> (Complex<T>, Complex<T>) {
    // Df64: documented f64 fallback.
    let (f, k) = xsf_misc::ffk(0, x.approx_f64());
    (from_c64(f), from_c64(k))
}

/// Modified Fresnel integrals `F₋(x) = ∫_x^∞ e^{-it²} dt` and
/// `K₋(x) = e^{i(x² + π/4)} F₋(x) / √π`, as `scipy.special.modfresnelm`;
/// returns `(F₋(x), K₋(x))`, the complex conjugates of [`modified_fresnel_plus`].
///
/// For `f64`, delegates to the `xsf` port (`ffk`, with the `x < 0` reflection
/// corrected as for [`modified_fresnel_plus`]), with the same measured
/// accuracy as [`modified_fresnel_plus`] (`2e-13` on `|x| <= 20`, peaking at
/// `1.06e-13` at `x = 5.5` for both `F₋` and `K₋`); for `Df64` (feature
/// `xprec`) this is the **`f64` fallback** (same values and accuracy).
///
/// # Examples
///
/// ```
/// use tsci_specials::complex::{modified_fresnel_minus, modified_fresnel_plus};
///
/// let (fp, kp) = modified_fresnel_plus(-1.5_f64);
/// let (fm, km) = modified_fresnel_minus(-1.5_f64);
/// assert_eq!((fm, km), (fp.conj(), kp.conj()));
/// ```
pub fn modified_fresnel_minus<T: Real>(x: T) -> (Complex<T>, Complex<T>) {
    // Df64: documented f64 fallback.
    let (f, k) = xsf_misc::ffk(1, x.approx_f64());
    (from_c64(f), from_c64(k))
}
