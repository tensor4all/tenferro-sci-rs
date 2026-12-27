//! Integrals of the Struve functions of order 0 (SciPy's `itstruve0`,
//! `it2struve0`, `itmodstruve0`). The engine is `generic/struve_integrals.rs`.

use crate::generic::struve_integrals as g;
use crate::Real;

/// The integral `∫_0^x H_0(t) dt` of the Struve function of order 0.
///
/// Even in `x`; grows like `(2/π) ln x`, `+∞` at `x = ±∞`. NaN for NaN.
///
/// **Accuracy** (relative, tested against high-precision references):
/// `16 ε`, `ε = 2^-52` for `f64` and `2^-104` for `Df64`.
///
/// # Examples
///
/// ```
/// use tsci_specials::itstruve0;
///
/// assert!((itstruve0(1.0_f64) - 0.30109042670805547).abs() < 1e-15);
/// assert_eq!(itstruve0(-1.0_f64), itstruve0(1.0));
/// ```
pub fn itstruve0<T: Real>(x: T) -> T {
    g::itstruve0(x)
}

/// The integral `∫_x^∞ H_0(t)/t dt` of the Struve function of order 0.
///
/// `π/2` at 0, 0 at `x = +∞`, and `it2struve0(-x) = π - it2struve0(x)`. NaN
/// for NaN.
///
/// **Accuracy** (tested against high-precision references): `16 ε` absolute,
/// `ε = 2^-52` for `f64` and `2^-104` for `Df64`; for `x > 40` (`f64`) or
/// `x > 80` (`Df64`), where the value is about `2/(π x)`, `16 ε` relative.
///
/// # Examples
///
/// ```
/// use tsci_specials::it2struve0;
///
/// assert_eq!(it2struve0(0.0_f64), core::f64::consts::FRAC_PI_2);
/// assert!((it2struve0(1.0_f64) - 0.9571973506383524).abs() < 1e-15);
/// ```
pub fn it2struve0<T: Real>(x: T) -> T {
    g::it2struve0(x)
}

/// The integral `∫_0^x L_0(t) dt` of the modified Struve function of order 0.
///
/// Even in `x`; grows like `exp(x)/sqrt(2πx)`, `+∞` on overflow (above about
/// `x = 713.98`) and at `x = ±∞`. NaN for NaN.
///
/// **Accuracy** (relative, tested against high-precision references):
/// `16 ε`, `ε = 2^-52` for `f64` and `2^-104` for `Df64`.
///
/// # Examples
///
/// ```
/// use tsci_specials::itmodstruve0;
///
/// assert!((itmodstruve0(1.0_f64) - 0.3364726286440384).abs() < 1e-15);
/// ```
pub fn itmodstruve0<T: Real>(x: T) -> T {
    g::itmodstruve0(x)
}
