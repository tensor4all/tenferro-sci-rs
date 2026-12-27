//! Spherical Bessel functions of integer order and their derivatives
//! (SciPy's `spherical_jn`, `spherical_yn`, `spherical_in`, `spherical_kn`) and the
//! Riccati–Bessel functions (`riccati_jn`, `riccati_yn`) for real arguments. The engine is `generic/spherical_bessel.rs`.

use crate::generic::spherical_bessel as g;
use crate::Real;

/// Spherical Bessel function of the first kind, `j_n(x) = sqrt(π/(2x)) J_{n+1/2}(x)`.
///
/// Real `x` of either sign, `j_n(-x) = (-1)^n j_n(x)`. `j_0(0) = 1`,
/// `j_n(0) = 0` for `n >= 1`, and 0 at `x = ±∞`. NaN for a NaN argument and
/// for `n < 0`; also for `n >= 2^52` at finite `abs(x) >= n/10`, where the
/// order is not resolved (`j_n` underflows to 0 below).
///
/// **Accuracy** (tested against high-precision references, `ε = 2^-52` for
/// `f64` and `2^-104` for `Df64`): `(8 + min(n, 16384)) ε M`, where
/// `M = abs(j_n)` for `x <= n + 1/2` and `M = sqrt(j_n^2 + y_n^2)` beyond:
/// relative where `j_n` is monotonic, absolute in units of the amplitude (about
/// `1/x`) next to the zeros. Subnormal results add `4 + n/x` units of the
/// smallest subnormal.
///
/// **Work:** about `n` recurrence steps (a few hundred more next to `x = n`) below `n = 16384`, then
/// independent of `n`.
///
/// # Examples
///
/// ```
/// use tsci_specials::spherical_jn;
///
/// // j_0(x) = sin(x)/x
/// assert!((spherical_jn(0, 2.0_f64) - 2.0_f64.sin() / 2.0).abs() < 1e-16);
/// assert!((spherical_jn(10, 5.0_f64) / 0.00040734424424946041 - 1.0).abs() < 1e-14);
/// ```
pub fn spherical_jn<T: Real>(n: i64, x: T) -> T {
    g::jn(n, x)
}

/// The derivative `j_n'(x)` of [`spherical_jn`] (SciPy's `spherical_jn(n, x, derivative=True)`).
///
/// Domain, work and accuracy as [`spherical_jn`], with `M` the sum of those of
/// `j_n` and `j_n'` (from `abs(j_n')` and `sqrt(j_n'^2 + y_n'^2)`). `j_1'(0) = 1/3`; 0 at
/// `x = 0` for every other order.
///
/// # Examples
///
/// ```
/// use tsci_specials::{spherical_jn, spherical_jn_derivative};
///
/// // j_0' = -j_1
/// assert_eq!(spherical_jn_derivative(0, 2.0_f64), -spherical_jn(1, 2.0));
/// assert!((spherical_jn_derivative(10, 5.0_f64) / 0.00072194237812414795 - 1.0).abs() < 1e-14);
/// ```
pub fn spherical_jn_derivative<T: Real>(n: i64, x: T) -> T {
    g::jn_derivative(n, x)
}

/// Spherical Bessel function of the second kind, `y_n(x) = sqrt(π/(2x)) Y_{n+1/2}(x)`.
///
/// Real `x` of either sign, `y_n(-x) = (-1)^(n+1) y_n(x)`. `-∞` at `x = 0`
/// (of either sign, as SciPy) and on overflow for `x > 0`; 0 at `x = ±∞`. NaN
/// as [`spherical_jn`], with the same accuracy and work.
///
/// # Examples
///
/// ```
/// use tsci_specials::spherical_yn;
///
/// // y_0(x) = -cos(x)/x
/// assert!((spherical_yn(0, 2.0_f64) + 2.0_f64.cos() / 2.0).abs() < 1e-16);
/// assert_eq!(spherical_yn(3, 0.0_f64), f64::NEG_INFINITY);
/// ```
pub fn spherical_yn<T: Real>(n: i64, x: T) -> T {
    g::yn(n, x)
}

/// The derivative `y_n'(x)` of [`spherical_yn`] (SciPy's `spherical_yn(n, x, derivative=True)`).
///
/// `+∞` at `x = 0` (of either sign). Domain, work and accuracy as [`spherical_jn_derivative`].
///
/// # Examples
///
/// ```
/// use tsci_specials::{spherical_yn, spherical_yn_derivative};
///
/// // y_0' = -y_1
/// assert_eq!(spherical_yn_derivative(0, 2.0_f64), -spherical_yn(1, 2.0));
/// ```
pub fn spherical_yn_derivative<T: Real>(n: i64, x: T) -> T {
    g::yn_derivative(n, x)
}

/// Modified spherical Bessel function of the first kind, `i_n(x) = sqrt(π/(2x)) I_{n+1/2}(x)`
/// (`i_n^(1)` of the DLMF, 10.47.7).
///
/// Real `x` of either sign, `i_n(-x) = (-1)^n i_n(x)`. `i_0(0) = 1`,
/// `i_n(0) = 0` for `n >= 1`, `±∞` at `x = ±∞` and on overflow. NaN for a NaN
/// argument and for `n < 0`.
///
/// **Accuracy** (tested against high-precision references, `ε = 2^-52` for
/// `f64` and `2^-104` for `Df64`): `(8 + n) ε` relative up to `n = 1000` and
/// `8 ε` beyond, plus `4 + n/x` units of the smallest subnormal.
///
/// **Work:** at most about `n + 300` recurrence steps below `n = 1000`, then
/// independent of `n`.
///
/// # Examples
///
/// ```
/// use tsci_specials::spherical_in;
///
/// // i_0(x) = sinh(x)/x
/// assert!((spherical_in(0, 2.0_f64) - 2.0_f64.sinh() / 2.0).abs() < 1e-15);
/// assert_eq!(spherical_in(3, -2.0_f64), -spherical_in(3, 2.0));
/// ```
pub fn spherical_in<T: Real>(n: i64, x: T) -> T {
    g::i_n(n, x)
}

/// The derivative `i_n'(x)` of [`spherical_in`] (SciPy's `spherical_in(n, x, derivative=True)`).
///
/// `i_1'(0) = 1/3`; 0 at `x = 0` for every other order. Domain, work and
/// accuracy as [`spherical_in`].
///
/// # Examples
///
/// ```
/// use tsci_specials::{spherical_in, spherical_in_derivative};
///
/// // i_0' = i_1
/// assert_eq!(spherical_in_derivative(0, 2.0_f64), spherical_in(1, 2.0));
/// ```
pub fn spherical_in_derivative<T: Real>(n: i64, x: T) -> T {
    g::i_n_derivative(n, x)
}

/// Modified spherical Bessel function of the second kind, `k_n(x) = sqrt(π/(2x)) K_{n+1/2}(x)`
/// (DLMF 10.47.9, with the factor `π/2` in `k_0(x) = (π/2) exp(-x)/x`).
///
/// `+∞` at `x = 0` and on overflow for `x > 0`, 0 at `x = +∞` and `-∞` at
/// `x = -∞`. For `x < 0` the real continuation
/// `k_n(-x) = -π i_n(x) - (-1)^n k_n(x)`, as SciPy. NaN for a NaN argument and
/// for `n < 0`.
///
/// Accuracy and work as [`spherical_in`] for `x > 0`; for `x < 0` the bound is
/// relative to `π i_n(abs(x)) + k_n(abs(x))`, whose terms cancel for odd `n`.
///
/// # Examples
///
/// ```
/// use tsci_specials::spherical_kn;
///
/// // k_0(x) = (π/2) exp(-x)/x
/// let k0 = core::f64::consts::FRAC_PI_2 * (-2.0_f64).exp() / 2.0;
/// assert!((spherical_kn(0, 2.0_f64) - k0).abs() < 1e-16);
/// ```
pub fn spherical_kn<T: Real>(n: i64, x: T) -> T {
    g::kn(n, x)
}

/// The derivative `k_n'(x)` of [`spherical_kn`] (SciPy's `spherical_kn(n, x, derivative=True)`).
///
/// `-∞` at `x = 0` (of either sign). Domain, work and accuracy as [`spherical_kn`].
///
/// # Examples
///
/// ```
/// use tsci_specials::{spherical_kn, spherical_kn_derivative};
///
/// // k_0' = -k_1
/// assert_eq!(spherical_kn_derivative(0, 2.0_f64), -spherical_kn(1, 2.0));
/// ```
pub fn spherical_kn_derivative<T: Real>(n: i64, x: T) -> T {
    g::kn_derivative(n, x)
}

/// The Riccati–Bessel functions of the first kind `u_i(x) = x j_i(x)` and their derivatives
/// `u_i'(x)` for all orders `i = 0..=n` (`scipy.special.riccati_jn`), with `j_i` as
/// [`spherical_jn`]: `(values, derivatives)`, each of length `n + 1`.
///
/// Real `x` of either sign, `u_i(-x) = (-1)^(i+1) u_i(x)`. At `x = 0` every value is 0 and the
/// derivatives are `1, 0, 0, ...`. NaN for a NaN argument and at `x = ±∞`, where the functions
/// oscillate without a limit.
///
/// **Accuracy** (tested against high-precision references up to order 2500, `ε = 2^-52` for `f64`
/// and `2^-104` for `Df64`): `(8 + i) ε M`, where `M = abs(u_i)` for `x <= i + 1/2` and
/// `M = sqrt(u_i^2 + v_i^2)` beyond, `v_i = x y_i(x)`: relative where `u_i` is monotonic, absolute
/// next to the zeros. For a derivative `M` is the sum of those of `u_i` and `u_i'`. Results
/// below `2^-1022` (`f64`) or `2^-970` (`Df64`) add one smallest subnormal.
///
/// **Work:** about `2n` recurrence steps, a few hundred more next to `x = n`.
///
/// # Examples
///
/// ```
/// use tsci_specials::riccati_jn;
///
/// // u_0(x) = sin(x), u_1(x) = sin(x)/x - cos(x)
/// let (u, du) = riccati_jn(1, 2.0_f64);
/// assert!((u[0] - 2.0_f64.sin()).abs() < 1e-15);
/// assert!((u[1] - (2.0_f64.sin() / 2.0 - 2.0_f64.cos())).abs() < 1e-15);
/// assert!((du[0] - 2.0_f64.cos()).abs() < 1e-15);
/// ```
pub fn riccati_jn<T: Real>(n: usize, x: T) -> (Vec<T>, Vec<T>) {
    g::riccati_j(n, x)
}

/// The Riccati–Bessel functions of the second kind `v_i(x) = x y_i(x)` and their derivatives
/// `v_i'(x)` for all orders `i = 0..=n` (`scipy.special.riccati_yn`), with `y_i` as
/// [`spherical_yn`]: `(values, derivatives)`, each of length `n + 1`. As in SciPy there is no minus
/// sign in the definition.
///
/// Real `x` of either sign, `v_i(-x) = (-1)^i v_i(x)`. At `x = 0` (of either sign) the limits from
/// the right: `v_0 = -1`, `v_0' = 0`, and `-∞` and `+∞` for `i >= 1`. Overflow gives the same
/// infinities for `x > 0`, and for `x < 0` those with the signs of the reflection. NaN as [`riccati_jn`]. SciPy returns `-1e300` and `1e300` for these infinities, and
/// also for every `x < 0` (`docs/upstream-issues.md`).
///
/// Accuracy as [`riccati_jn`], with the roles of `u_i` and `v_i` exchanged. **Work:** `n`
/// recurrence steps.
///
/// # Examples
///
/// ```
/// use tsci_specials::riccati_yn;
///
/// // v_0(x) = -cos(x), v_1(x) = -cos(x)/x - sin(x)
/// let (v, dv) = riccati_yn(1, 2.0_f64);
/// assert!((v[0] + 2.0_f64.cos()).abs() < 1e-15);
/// assert!((v[1] + 2.0_f64.cos() / 2.0 + 2.0_f64.sin()).abs() < 1e-15);
/// assert!((dv[0] - 2.0_f64.sin()).abs() < 1e-15);
/// ```
pub fn riccati_yn<T: Real>(n: usize, x: T) -> (Vec<T>, Vec<T>) {
    g::riccati_y(n, x)
}
