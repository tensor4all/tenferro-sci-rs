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
//!   all four gamma-family functions here use genuine adaptive double-double
//!   algorithms).

mod gamma_generic;
pub(crate) mod helpers;

use num_complex::Complex;

use crate::real::{Real, Strategy};
use crate::xsf::complex_gamma as xsf_cg;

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
pub fn erf<T: Real>(_z: Complex<T>) -> Complex<T> {
    helpers::cnan()
}

/// Complex complementary error function `erfc(z) = 1 - erf(z)` (DLMF 7.2.2).
pub fn erfc<T: Real>(_z: Complex<T>) -> Complex<T> {
    helpers::cnan()
}

/// Complex scaled complementary error function `erfcx(z) = exp(z^2) erfc(z)` (DLMF 7.2.3).
pub fn erfcx<T: Real>(_z: Complex<T>) -> Complex<T> {
    helpers::cnan()
}

/// Complex imaginary error function `erfi(z) = -i erf(i z)` (DLMF 7.2.5).
pub fn erfi<T: Real>(_z: Complex<T>) -> Complex<T> {
    helpers::cnan()
}

/// Complex Dawson's integral `F(z) = (sqrt(pi)/2) exp(-z^2) erfi(z)` (DLMF 7.2.5).
pub fn dawsn<T: Real>(_z: Complex<T>) -> Complex<T> {
    helpers::cnan()
}

/// Complex Faddeeva function `w(z) = exp(-z^2) erfc(-i z)` (DLMF 7.2.3).
pub fn wofz<T: Real>(_z: Complex<T>) -> Complex<T> {
    helpers::cnan()
}
