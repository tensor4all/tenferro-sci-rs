//! Kolmogorov's limiting two-sided distribution and the one-sided Smirnov
//! distribution (SciPy 1.16.3's `kolmogorov`, `kolmogi`, `smirnov`, `smirnovi`
//! and its private `_kolmogc`, `_kolmogci`, `_kolmogp`, `_smirnovc`,
//! `_smirnovci`, `_smirnovp`).
//!
//! `f64` uses xsf's `cephes/kolmogorov.h` (see `xsf/kolmogorov.rs`, which
//! carries double-double intermediates of its own). `Df64` uses
//! `generic/kolmogorov.rs`, written from the mathematics in double-double
//! arithmetic.

use crate::generic::kolmogorov as adaptive;
use crate::real::{Real, Strategy};
use crate::xsf::kolmogorov as k;

/// `f64` from xsf's kernel, `Df64` in its own arithmetic.
macro_rules! dispatch {
    ($name:ident($x:ident)) => {
        match T::STRATEGY {
            Strategy::F64Kernels => T::from_dd(k::$name($x.approx_f64()), 0.0),
            Strategy::Adaptive => adaptive::$name($x),
        }
    };
    ($name:ident($n:ident, $x:ident)) => {
        match T::STRATEGY {
            Strategy::F64Kernels => T::from_dd(k::$name($n, $x.approx_f64()), 0.0),
            Strategy::Adaptive => adaptive::$name($n, $x),
        }
    };
}

/// The survival function of Kolmogorov's limiting distribution, `1 - K(x)`,
/// with `K(x) = lim_{n -> ∞} P(sqrt(n) D_n <= x)`.
///
/// `1 - K(x) = 2 Σ_{k>=1} (-1)^(k-1) exp(-2 k² x²)`. Returns 1 for `x <= 0`,
/// 0 at `x = +∞` and NaN for a NaN argument.
///
/// Tested against mpmath: see the crate's mapping table for the tolerance.
///
/// # Examples
///
/// ```
/// use tsci_specials::kolmogorov;
///
/// assert_eq!(kolmogorov(0.0), 1.0);
/// assert!((kolmogorov(1.0) - 0.2699996716773545).abs() < 1e-16);
/// ```
pub fn kolmogorov<T: Real>(x: T) -> T {
    dispatch!(kolmogorov(x))
}

/// Kolmogorov's limiting distribution function `K(x) = 1 - kolmogorov(x)`
/// (SciPy's private `_kolmogc`), computed on its own side.
///
/// `K(x) = sqrt(2π)/x Σ_{k>=1} exp(-(2k-1)² π²/(8x²))`. Returns 0 for
/// `x <= 0`, 1 at `x = +∞` and NaN for a NaN argument.
///
/// Tolerance in the crate's mapping table.
///
/// # Examples
///
/// ```
/// use tsci_specials::kolmogc;
///
/// assert!((kolmogc(1.0) - 0.7300003283226455).abs() < 1e-15);
/// // Far in the lower tail, where 1 - kolmogorov(x) would round to 0.
/// assert!((kolmogc(0.2) / 5.050407338670088e-13 - 1.0).abs() < 1e-14);
/// ```
pub fn kolmogc<T: Real>(x: T) -> T {
    dispatch!(kolmogc(x))
}

/// The derivative of [`kolmogorov`] in `x`, `-K'(x)` (SciPy's private
/// `_kolmogp`).
///
/// Returns `-0` for `x <= 0` and NaN for a NaN argument.
///
/// Tolerance in the crate's mapping table.
///
/// # Examples
///
/// ```
/// use tsci_specials::kolmogp;
///
/// assert!((kolmogp(1.0) + 1.0719485583569417).abs() < 1e-15);
/// ```
pub fn kolmogp<T: Real>(x: T) -> T {
    dispatch!(kolmogp(x))
}

/// The inverse of [`kolmogorov`]: the `x` with `kolmogorov(x) = p`, for
/// `0 <= p <= 1`.
///
/// Returns `+∞` at `p = 0`, 0 at `p = 1` and NaN for `p` outside `[0, 1]` or
/// NaN. Found by a bracketed Newton iteration.
///
/// Tolerance in the crate's mapping table.
///
/// # Examples
///
/// ```
/// use tsci_specials::{kolmogi, kolmogorov};
///
/// let x = kolmogi(0.05);
/// assert!((x - 1.3580986393225505).abs() < 1e-15);
/// assert!((kolmogorov(x) - 0.05).abs() < 1e-16);
/// ```
pub fn kolmogi<T: Real>(p: T) -> T {
    dispatch!(kolmogi(p))
}

/// The inverse of [`kolmogc`]: the `x` with `kolmogc(x) = p`, for
/// `0 <= p <= 1` (SciPy's private `_kolmogci`).
///
/// Returns 0 at `p = 0`, `+∞` at `p = 1` and NaN for `p` outside `[0, 1]` or
/// NaN.
///
/// Tolerance in the crate's mapping table.
///
/// # Examples
///
/// ```
/// use tsci_specials::{kolmogc, kolmogci};
///
/// let x = kolmogci(1e-10);
/// assert!((kolmogc(x) / 1e-10 - 1.0).abs() < 1e-13);
/// ```
pub fn kolmogci<T: Real>(p: T) -> T {
    dispatch!(kolmogci(p))
}

/// The survival function of the one-sided Kolmogorov-Smirnov statistic,
/// `P(D_n^+ >= d)`, for a sample of size `n` (Smirnov's distribution).
///
/// For `0 < d < 1`, the Birnbaum-Tingey sum
/// `d Σ_{j=0}^{floor(n(1-d))} C(n, j) (1 - d - j/n)^(n-j) (d + j/n)^(j-1)`.
/// Returns 1 at `d = 0`, 0 at `d = 1` and NaN for `n < 1`, `d` outside
/// `[0, 1]` or NaN.
///
/// Above `n = 10^6` the `f64` kernel (xsf's) replaces the sum by the
/// approximation `exp(-(6 n d + 1)² / (18 n))`, which is not accurate to `f64`
/// precision. `Df64` has no such limit: it evaluates the sum for every `n`, by
/// Gregory's formula and quadrature where it is long. SciPy narrows `n` to a C
/// `int` (NaN above `2^31 - 1`); here `n` is an `i64`.
///
/// Tolerances are in the crate's mapping table.
///
/// # Examples
///
/// ```
/// use tsci_specials::smirnov;
///
/// // n = 1: P(D_1^+ >= d) = 1 - d.
/// assert_eq!(smirnov(1, 0.25), 0.75);
/// assert!((smirnov(5, 0.3) - 0.34282).abs() < 1e-15);
/// // In double-double, beyond the size where the `f64` kernel approximates.
/// # #[cfg(feature = "xprec")]
/// # {
/// use tsci_specials::{smirnovi, Real};
/// let d = <xprec::Df64 as Real>::from_dd(3e-4, 0.0);
/// let n = 10_000_000;
/// let back = smirnovi(n, smirnov(n, d));
/// assert!(((back - d) / d).hi().abs() < 1e-28);
/// # }
/// ```
pub fn smirnov<T: Real>(n: i64, d: T) -> T {
    dispatch!(smirnov(n, d))
}

/// The distribution function of the one-sided Kolmogorov-Smirnov statistic,
/// `P(D_n^+ < d) = 1 - smirnov(n, d)` (SciPy's private `_smirnovc`), computed
/// on its own side.
///
/// Returns 0 at `d = 0`, 1 at `d = 1` and NaN for `n < 1`, `d` outside
/// `[0, 1]` or NaN.
///
/// Tolerance in the crate's mapping table.
///
/// # Examples
///
/// ```
/// use tsci_specials::smirnovc;
///
/// assert!((smirnovc(5, 0.3) - 0.65718).abs() < 1e-15);
/// ```
pub fn smirnovc<T: Real>(n: i64, d: T) -> T {
    dispatch!(smirnovc(n, d))
}

/// The derivative of [`smirnov`] in `d` (SciPy's private `_smirnovp`).
///
/// The derivative jumps by `+1` at `d = 1/n` (`n >= 2`), where the mean of the
/// one-sided limits is returned (xsf's convention). Returns `-1` at `d = 0` (the limit
/// from the right) and for `n = 1`, `-0` at `d = 1`, and NaN for `n < 1`, `d`
/// outside `[0, 1]` or NaN.
///
/// Tolerance in the crate's mapping table.
///
/// # Examples
///
/// ```
/// use tsci_specials::smirnovp;
///
/// assert_eq!(smirnovp(1, 0.5), -1.0);
/// assert!((smirnovp(5, 0.3) + 2.286).abs() < 1e-14);
/// ```
pub fn smirnovp<T: Real>(n: i64, d: T) -> T {
    dispatch!(smirnovp(n, d))
}

/// The inverse of [`smirnov`] in `d`: the `d` with `smirnov(n, d) = p`, for
/// `n >= 1` and `0 <= p <= 1`.
///
/// Returns 1 at `p = 0`, 0 at `p = 1` and NaN for `n < 1`, `p` outside
/// `[0, 1]` or NaN. Found by a bracketed Newton iteration.
///
/// Tolerance in the crate's mapping table.
///
/// # Examples
///
/// ```
/// use tsci_specials::{smirnov, smirnovi};
///
/// let d = smirnovi(5, 0.34282);
/// assert!((d - 0.3).abs() < 1e-14);
/// assert!((smirnov(5, d) - 0.34282).abs() < 1e-15);
/// ```
pub fn smirnovi<T: Real>(n: i64, p: T) -> T {
    dispatch!(smirnovi(n, p))
}

/// The inverse of [`smirnovc`] in `d`: the `d` with `smirnovc(n, d) = p`, for
/// `n >= 1` and `0 <= p <= 1` (SciPy's private `_smirnovci`).
///
/// Returns 0 at `p = 0`, 1 at `p = 1` and NaN for `n < 1`, `p` outside
/// `[0, 1]` or NaN.
///
/// Tolerance in the crate's mapping table.
///
/// # Examples
///
/// ```
/// use tsci_specials::{smirnovc, smirnovci};
///
/// let d = smirnovci(5, 0.65718);
/// assert!((d - 0.3).abs() < 1e-14);
/// ```
pub fn smirnovci<T: Real>(n: i64, p: T) -> T {
    dispatch!(smirnovci(n, p))
}
