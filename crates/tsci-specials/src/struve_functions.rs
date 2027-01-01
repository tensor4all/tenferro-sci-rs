//! The Struve functions under SciPy's names, `struve` and `modstruve`, for every scalar type.
//! `f64` is `few_special_functions`; the double-double engine is `generic/struve.rs`.

use crate::generic::struve::{struve as engine, Kind};
use crate::real::k;
use crate::{Real, Strategy};

/// The Struve function `H_v(x)` of real order (`scipy.special.struve`, DLMF 11.2.1).
///
/// `f64` is [`struve::struve_h`](few_special_functions::struve::struve_h).
/// `Df64` (`xprec` feature) has an error of at most `16 · 2^-106 (1 + min(|v|, 16384) + |ln M|) M`,
/// where `M` is the larger of the value and the envelope `sqrt(2/(πx))` of
/// `Y_v`; for `x < 70` and `v` not one of `-1/2, -3/2, ...` the bound is relative to the value
/// itself, also next to a zero.
/// Results below about `1e-292` have a subnormal low word: add four of the smallest subnormals.
///
/// NaN for `x < 0` and a non-integer `v`. At `x = 0` the limit from the right: 0 for `v > -1` and
/// for `v = -3/2, -5/2, ...`, `2/π` for `v = -1`, otherwise a signed infinity.
///
/// ```
/// use tsci_specials::struve;
/// // H_{1/2}(x) = sqrt(2/(πx)) (1 - cos x), DLMF 11.4.5.
/// let x = 2.0_f64;
/// let want = (2.0 / (core::f64::consts::PI * x)).sqrt() * (1.0 - x.cos());
/// assert!((struve(0.5, x) - want).abs() <= 1e-14 * want);
/// ```
pub fn struve<T: Real>(v: T, x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k(few_special_functions::struve::struve_h(
            v.approx_f64(),
            x.approx_f64(),
        )),
        Strategy::Adaptive => engine(v, x, Kind::H),
    }
}

/// The modified Struve function `L_v(x)` of real order (`scipy.special.modstruve`, DLMF 11.2.2).
///
/// `f64` is [`struve::struve_l`](few_special_functions::struve::struve_l).
/// `Df64` (`xprec` feature) has an error of at most `16 · 2^-106 (1 + min(|v|, 16384) + |ln M|) M`,
/// where `M` is the larger of the value and `I_|v|(x)`; for `x < 70`
/// the bound is relative to the value itself, also next to a zero.
/// Results below about `1e-292` have a subnormal low word: add four of the smallest subnormals.
///
/// NaN for `x < 0` and a non-integer `v`. At `x = 0` the limit from the right, as for [`struve()`].
///
/// ```
/// use tsci_specials::modstruve;
/// // L_{1/2}(x) = sqrt(2/(πx)) (cosh x − 1), DLMF 11.4.7.
/// let x = 2.0_f64;
/// let want = (2.0 / (core::f64::consts::PI * x)).sqrt() * (x.cosh() - 1.0);
/// assert!((modstruve(0.5, x) - want).abs() <= 1e-14 * want);
/// ```
pub fn modstruve<T: Real>(v: T, x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k(few_special_functions::struve::struve_l(
            v.approx_f64(),
            x.approx_f64(),
        )),
        Strategy::Adaptive => engine(v, x, Kind::L),
    }
}
