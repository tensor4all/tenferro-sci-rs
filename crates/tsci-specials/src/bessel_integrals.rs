//! Integrals of the Bessel functions of order 0 and of the Airy functions (SciPy's `itj0y0`,
//! `it2j0y0`, `iti0k0`, `it2i0k0`, `itairy`). The engine is `generic/bessel_integrals.rs`.

use crate::generic::bessel_integrals as g;
use crate::Real;

/// The integrals `(∫_0^x J_0(t) dt, ∫_0^x Y_0(t) dt)`.
///
/// The first is odd in `x`; the second is NaN for `x < 0`. At `±∞` they are `(±1, 0)` and
/// `(-1, NaN)`. NaN for NaN.
///
/// **Accuracy** (tested against high-precision references): `16 ε`, `ε = 2^-52` for `f64` and
/// `2^-104` for `Df64`, relative; for the second, which oscillates through zero, relative to
/// `max(|value|, sqrt(2/(πx)))` from `x = 1/4` on.
///
/// # Examples
///
/// ```
/// use tsci_specials::itj0y0;
///
/// let (j, y) = itj0y0(1.0_f64);
/// assert!((j - 0.9197304100897602).abs() < 1e-15);
/// assert!((y - -0.6370693766074231).abs() < 1e-15);
/// assert!(itj0y0(-1.0_f64).1.is_nan());
/// ```
pub fn itj0y0<T: Real>(x: T) -> (T, T) {
    g::itj0y0(x)
}

/// The integrals `(∫_0^x (1 - J_0(t))/t dt, ∫_x^∞ Y_0(t)/t dt)`.
///
/// The first is even in `x`; the second is NaN for `x < 0` and `-∞` at 0. At `+∞` they are
/// `(+∞, 0)`. NaN for NaN.
///
/// **Accuracy** (tested against high-precision references): `16 ε`, `ε = 2^-52` for `f64` and
/// `2^-104` for `Df64`, relative; for the second, which oscillates through zero, relative to
/// `max(|value|, min(1, sqrt(2/(πx))/x))` from `x = 1/4` on.
///
/// # Examples
///
/// ```
/// use tsci_specials::it2j0y0;
///
/// let (j, y) = it2j0y0(1.0_f64);
/// assert!((j - 0.12116524699506871).abs() < 1e-16);
/// assert!((y - 0.3952729016992933).abs() < 1e-15);
/// assert_eq!(it2j0y0(0.0_f64), (0.0, f64::NEG_INFINITY));
/// ```
pub fn it2j0y0<T: Real>(x: T) -> (T, T) {
    g::it2j0y0(x)
}

/// The integrals `(∫_0^x I_0(t) dt, ∫_0^x K_0(t) dt)`.
///
/// The first is odd in `x` and overflows to `+∞` above about `x = 713`; the second is NaN for
/// `x < 0` and tends to `π/2`. NaN for NaN.
///
/// **Accuracy** (relative, tested against high-precision references): `16 ε`, `ε = 2^-52` for
/// `f64` and `2^-104` for `Df64`.
///
/// # Examples
///
/// ```
/// use tsci_specials::iti0k0;
///
/// let (i, k) = iti0k0(1.0_f64);
/// assert!((i - 1.08652109702359).abs() < 1e-15);
/// assert!((k - 1.2425098486237782).abs() < 1e-15);
/// assert_eq!(iti0k0(f64::INFINITY), (f64::INFINITY, core::f64::consts::FRAC_PI_2));
/// ```
pub fn iti0k0<T: Real>(x: T) -> (T, T) {
    g::iti0k0(x)
}

/// The integrals `(∫_0^x (I_0(t) - 1)/t dt, ∫_x^∞ K_0(t)/t dt)`.
///
/// The first is even in `x` and overflows to `+∞` above about `x = 717`; the second is NaN for
/// `x < 0` and `+∞` at 0. NaN for NaN.
///
/// **Accuracy** (relative, tested against high-precision references): `16 ε`, `ε = 2^-52` for
/// `f64` and `2^-104` for `Df64`.
///
/// # Examples
///
/// ```
/// use tsci_specials::it2i0k0;
///
/// let (i, k) = it2i0k0(1.0_f64);
/// assert!((i - 0.12897944249456852).abs() < 1e-16);
/// assert!((k - 0.2085182909001295).abs() < 1e-15);
/// ```
pub fn it2i0k0<T: Real>(x: T) -> (T, T) {
    g::it2i0k0(x)
}

/// The integrals of the Airy functions,
/// `(∫_0^x Ai(t) dt, ∫_0^x Bi(t) dt, ∫_0^x Ai(-t) dt, ∫_0^x Bi(-t) dt)` (SciPy's `itairy`).
///
/// For `x < 0` the pairs change places and sign. At `+∞` they are `(1/3, +∞, 2/3, 0)`. NaN for
/// NaN.
///
/// **Accuracy** (tested against high-precision references): `16 ε`, `ε = 2^-52` for `f64` and
/// `2^-104` for `Df64`, relative; for `∫Bi(-t)` (`∫Bi` for `x < 0`), which oscillates through
/// zero, relative to `max(|value|, min(1, |x|^(-3/4)/sqrt(π)))` from `|x| = 1/4` on.
///
/// The oscillating integrals reduce the phase `(2/3)|x|^(3/2)` in multiprecision where two
/// `f64` words do not hold it (for `Df64` everywhere past the series, `|x| > 1.5`; for `f64`
/// above about `|x| = 1e4`), so they are accurate for every finite `x`; such a call is much
/// more expensive than one below those limits.
///
/// # Examples
///
/// ```
/// use tsci_specials::itairy;
///
/// let (apt, bpt, ant, bnt) = itairy(1.0_f64);
/// assert!((apt - 0.2363173419171098).abs() < 1e-15);
/// assert!((bpt - 0.8727691167380082).abs() < 1e-15);
/// assert!((ant - 0.4656739834670686).abs() < 1e-15);
/// assert!((bnt - 0.37300500963429495).abs() < 1e-15);
/// ```
pub fn itairy<T: Real>(x: T) -> (T, T, T, T) {
    g::itairy(x)
}
