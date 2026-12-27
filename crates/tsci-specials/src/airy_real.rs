//! Real-argument Airy functions, `scipy.special.airy` and `airye`.
use crate::{Real, Strategy};

/// Airy functions of a real argument (DLMF 9.2), returned as
/// `(Ai(x), Ai'(x), Bi(x), Bi'(x))` like `scipy.special.airy(x)`.
///
/// The complex versions are in [`crate::complex::airy`].
///
/// **`f64`** ports the public path of xsf (`92888e60`): Cephes for
/// `-2^34 <= x <= 10`, AMOS outside, except that above `x = 103` the
/// expansions DLMF 9.7 are evaluated. **`Df64`** runs in its own arithmetic: a
/// Taylor step from a tabulated node for `abs(x) <= 30` and the expansions
/// DLMF 9.7 outside, with the phase of `x < -30` reduced in multiprecision
/// arithmetic.
///
/// # Special values
///
/// NaN gives NaN. So do `x = +inf` and `x = -inf`, as in SciPy. `Bi` and `Bi'`
/// are `inf` where they overflow (`x` above about 104), `Ai` and `Ai'` are zero
/// where they underflow. In `f64`, as in xsf, all four values are NaN for
/// `x < -2^34`, where one `f64` no longer resolves the phase; `Df64` returns the
/// oscillating values for every finite negative `x`.
///
/// Differences from SciPy 1.16.3 (`docs/upstream-issues.md`): for
/// `-2^34 <= x < -10` this port follows the newer xsf, which is more accurate
/// and has values where SciPy returns NaN (`x < -2^20`); above `x = 103` SciPy
/// returns NaN for `Bi`, `Bi'`, zero for representable `Ai`, `Ai'`, and NaN for
/// all four from `x = 2^20`.
///
/// # Accuracy
///
/// Let `u` be `2^-52` (`f64`) or `2^-104` (`Df64`). For `x >= 0` the bounds are
/// relative. For `x < 0`, where each component has zeros, they are absolute,
/// in units of the modulus `sqrt(Ai^2 + Bi^2)` for `Ai` and `Bi` and of
/// `sqrt(Ai'^2 + Bi'^2)` for the derivatives (DLMF 9.8).
///
/// | type | `x < 0` | `x >= 0` |
/// | --- | --- | --- |
/// | `f64` | `128 u` | `(256 + 4 x^1.5) u` |
/// | `Df64` | `64 u` | `(64 + 8 x^1.5) u` |
///
/// plus `4` (`f64`) or `8` (`Df64`) smallest subnormals. The `x^1.5` term is
/// the condition number of the exponential (DLMF 9.7.5). `Df64` values below
/// about `1e-292` have a subnormal low word and lose accuracy accordingly.
///
/// # Examples
///
/// ```
/// let (ai, aip, bi, bip) = tsci_specials::airy(1.0_f64);
/// assert!((ai - 0.13529241631288141).abs() < 1e-15);
/// assert!((aip + 0.15914744129679322).abs() < 1e-15);
/// assert!((bi - 1.2074235949528713).abs() < 1e-14);
/// assert!((bip - 0.9324359333927756).abs() < 1e-14);
/// ```
pub fn airy<T: Real>(x: T) -> (T, T, T, T) {
    match T::STRATEGY {
        Strategy::F64Kernels => widen(crate::xsf::airy::airy(x.approx_f64())),
        _ => crate::generic::airy::real_airy(x, false),
    }
}

/// Exponentially scaled Airy functions of a real argument, returned as
/// `(eAi, eAi', eBi, eBi')` like `scipy.special.airye(x)`.
///
/// With `zeta = (2/3) x^(3/2)`: `eAi = Ai(x) exp(zeta)`, `eAi' = Ai'(x)
/// exp(zeta)`, `eBi = Bi(x) exp(-zeta)` and `eBi' = Bi'(x) exp(-zeta)` for
/// `x >= 0`. For `x < 0`, where `zeta` is imaginary, `eAi` and `eAi'` are NaN
/// (their values are complex, see [`crate::complex::airye`]) and `eBi`, `eBi'`
/// equal `Bi`, `Bi'`.
///
/// **`f64`** ports xsf (`92888e60`), which calls AMOS for every argument.
/// **`Df64`** uses the algorithms of [`airy`] and forms the scaled values of
/// large `x` without any exponential.
///
/// # Special values
///
/// NaN, `+inf` and `-inf` give NaN, as in SciPy. In `f64`, as in the pinned
/// xsf, `eBi` and `eBi'` are NaN for `x` below about `-2^34`, where AMOS reports a total
/// loss of precision; `Df64` has no such limit. Above `x = 2^34` `f64`
/// evaluates the expansions DLMF 9.7. SciPy 1.16.3, with an older AMOS, returns
/// NaN from `abs(x) = 2^20`.
///
/// # Accuracy
///
/// In the terms of [`airy`]: `f64` `256 u` for `x >= 0` and
/// `(256 + 4 abs(x)^1.5) u` for `x < 0` (AMOS carries the phase in one `f64`).
/// `Df64` as [`airy`], and `64 u` for `x > 30`.
///
/// # Examples
///
/// ```
/// let (eai, _, ebi, _) = tsci_specials::airye(10.0_f64);
/// assert!((eai - 0.15812366685434615).abs() < 6e-14);
/// assert!((ebi - 0.31834010533673446).abs() < 6e-14);
/// assert!(tsci_specials::airye(-1.0_f64).0.is_nan());
/// ```
pub fn airye<T: Real>(x: T) -> (T, T, T, T) {
    match T::STRATEGY {
        Strategy::F64Kernels => widen(crate::xsf::airy::airye(x.approx_f64())),
        _ => crate::generic::airy::real_airy(x, true),
    }
}

fn widen<T: Real>((a, b, c, d): (f64, f64, f64, f64)) -> (T, T, T, T) {
    let k = crate::real::k;
    (k(a), k(b), k(c), k(d))
}
