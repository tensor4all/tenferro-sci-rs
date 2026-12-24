//! Complex zeros of the error function and of the Fresnel integrals (#99).
//!
//! The API and conventions follow SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`), `scipy/special/_basic.py`. The implementation is
//! written from the NIST DLMF; the `specfun` routines `cerzo` and `fcszo` behind SciPy's
//! functions are not translated.
//!
//! Each zero is computed on its own, by Newton's iteration on the logarithm of its equation,
//! whose branch is the number `n` of the zero. With the Faddeeva function `w`
//! (DLMF 7.2.3):
//!
//! - **`erf`.** `erf z = 1 - e^(-z²) w(iz)`, so a zero solves `z² - ln w(iz) = 2πin`.
//! - **`C` and `S`.** DLMF 7.5.8 gives them through `erf(√π (1 ∓ i) z / 2)`, hence through
//!   `w_1 = w(√π (1 + i) z / 2)`, `w_2 = w(√π (i - 1) z / 2)` and `e^(±iφ)`, `φ = πz²/2`. A zero
//!   solves `e^(-iφ) = N/D` with `D = (1 - i) w_2`, and `N = 2 - (1 + i) e^(iφ) w_1` for `C`,
//!   `N = -2i + (1 + i) e^(iφ) w_1` for `S`; in logarithms, `-iφ + ln(D/N) + 2πin = 0`.
//!
//! All arguments of `w` lie in the upper half plane, where it is bounded, and no exponential
//! larger than 1 is formed. The large parts of `z²` cancel against `2πin` or `4n` in two-word
//! arithmetic.

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use num_complex::Complex;
use thiserror::Error;

use crate::xsf::faddeeva::wofz_complex;
use crate::xsf::two_word::two_prod;

/// `TAU` minus its binary64 value.
const TAU_LO: f64 = 2.4492935982947064e-16;

/// Errors of [`erf_zeros`](crate::erf_zeros) and of the zeros of the Fresnel integrals.
///
/// # Examples
///
/// ```
/// use tsci_specials::{erf_zeros, ErfZerosError};
///
/// assert_eq!(erf_zeros(0), Err(ErfZerosError::InvalidCount(0)));
/// ```
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErfZerosError {
    /// The number of zeros is 0 (SciPy raises `ValueError` too), or so large that the result
    /// cannot be allocated.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{fresnelc_zeros, ErfZerosError};
    ///
    /// assert_eq!(fresnelc_zeros(0), Err(ErfZerosError::InvalidCount(0)));
    /// ```
    #[error("the number of zeros must be positive and the result must fit in memory, got {0}")]
    InvalidCount(usize),
}

/// Newton's iteration; `step` returns `g(z)/g'(z)`.
fn newton(mut z: Complex<f64>, step: impl Fn(Complex<f64>) -> Complex<f64>) -> Complex<f64> {
    // Two or three steps suffice; the limit is a safeguard.
    for _ in 0..8 {
        let d = step(z);
        z -= d;
        // The error after a step is about `abs(d)^2`.
        if d.norm() <= 1e-9 {
            break;
        }
    }
    z
}

/// A start for the `n`-th zero of `erf`, from `w(iz) ~ 1/(√π z)`.
fn erf_start(n: f64) -> Complex<f64> {
    let target = Complex::new(0.0, TAU * n);
    let mut z = target.sqrt();
    for _ in 0..3 {
        z = (target - (PI.sqrt() * z).ln()).sqrt();
    }
    z
}

/// `g/g'` for `g = z² - ln w(iz) - 2πin`.
fn erf_step(n: f64, z: Complex<f64>) -> Complex<f64> {
    let w = wofz_complex(Complex::new(-z.im, z.re));
    let (xx, yy) = (two_prod(z.re, z.re), two_prod(z.im, z.im));
    let xy = two_prod(2.0 * z.re, z.im);
    let turns = two_prod(TAU, n);
    let g = Complex::new(
        (xx.0 - yy.0) + (xx.1 - yy.1),
        (xy.0 - turns.0) + (xy.1 - turns.1 - TAU_LO * n),
    ) - w.ln();
    // g' = 2/(√π w).
    g * w * (PI.sqrt() / 2.0)
}

/// The `n`-th zero of `erf` in the first quadrant.
fn erf_zero(n: f64) -> Complex<f64> {
    newton(erf_start(n), |z| erf_step(n, z))
}

#[derive(Clone, Copy)]
enum Fresnel {
    C,
    S,
}

/// A start for the `n`-th zero of `C` or `S`, from `N/D ~ iπz` for `C` and `πz` for `S`.
fn fresnel_start(kind: Fresnel, n: f64) -> Complex<f64> {
    let base = match kind {
        Fresnel::C => 4.0 * n - 1.0,
        Fresnel::S => 4.0 * n,
    };
    let mut z = Complex::new(base.sqrt(), 0.0);
    for _ in 0..3 {
        z = Complex::new(base, 2.0 / PI * (PI * z.norm()).ln()).sqrt();
    }
    z
}

/// `g/g'` for `g = -iφ + ln(D/N) + 2πin`.
fn fresnel_step(kind: Fresnel, n: f64, z: Complex<f64>) -> Complex<f64> {
    let half = PI.sqrt() / 2.0;
    let w1 = wofz_complex(Complex::new(half * (z.re - z.im), half * (z.re + z.im)));
    let w2 = wofz_complex(Complex::new(-half * (z.re + z.im), half * (z.re - z.im)));
    let (xx, yy) = (two_prod(z.re, z.re), two_prod(z.im, z.im));
    // x² - y² - 4n.
    let d = ((xx.0 - 4.0 * n) - yy.0) + (xx.1 - yy.1);
    let e = Complex::from_polar((-PI * z.re * z.im).exp(), FRAC_PI_2 * d);
    let ew = Complex::new(1.0, 1.0) * e * w1;
    let (num, sign) = match kind {
        Fresnel::C => (2.0 - ew, 1.0),
        Fresnel::S => (Complex::new(0.0, -2.0) + ew, -1.0),
    };
    let den = Complex::new(1.0, -1.0) * w2;
    let log = (den / num).ln();
    let g = Complex::new(PI * z.re * z.im + log.re, -FRAC_PI_2 * d + log.im);
    // g' = -2 (1/D ± e^(iφ)/N) where g = 0.
    g / (-2.0 * (den.inv() + sign * (e / num)))
}

/// The `n`-th zero of `C` or `S` next to the positive real axis.
fn fresnel_zero(kind: Fresnel, n: f64) -> Complex<f64> {
    newton(fresnel_start(kind, n), |z| fresnel_step(kind, n, z))
}

fn collect(nt: usize, f: impl Fn(f64) -> Complex<f64>) -> Result<Vec<Complex<f64>>, ErfZerosError> {
    if nt == 0 {
        return Err(ErfZerosError::InvalidCount(nt));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(nt)
        .map_err(|_| ErfZerosError::InvalidCount(nt))?;
    out.extend((1..=nt).map(|n| f(n as f64)));
    Ok(out)
}

/// The first `nt` zeros of `erf z` in the first quadrant, in increasing modulus
/// (`scipy.special.erf_zeros(nt)`).
///
/// The zero at the origin is not included. The other zeros follow from `erf(-z) = -erf(z)` and
/// `erf(conj z) = conj(erf z)`. `f64` only.
///
/// **Accuracy:** `abs(Δz) <= 1e-13 / (2 abs(z)) + 4 ε abs(z)` (`ε = 2^-52`), checked against
/// mpmath up to `n = 100000`.
///
/// **Work:** at most four evaluations of the Faddeeva function per zero.
///
/// SciPy 1.16.3 returns NaN from the 77th zero on.
///
/// # Errors
///
/// [`ErfZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
///
/// let z = tsci_specials::erf_zeros(1)?;
/// assert!((z[0] - Complex::new(1.4506161632436756, 1.8809430001533154)).norm() < 3e-14);
/// # Ok::<(), tsci_specials::ErfZerosError>(())
/// ```
pub fn erf_zeros(nt: usize) -> Result<Vec<Complex<f64>>, ErfZerosError> {
    collect(nt, erf_zero)
}

/// The first `nt` zeros of the Fresnel integral `C(z) = ∫_0^z cos(πt²/2) dt` next to the
/// positive real axis, in increasing modulus (`scipy.special.fresnelc_zeros(nt)`).
///
/// These are the zeros in the first quadrant with `Re z > Im z`. The zero at the origin is not
/// included. Since `C(-z) = -C(z)`, `C(iz) = iC(z)` and `C(conj z) = conj(C(z))`, the other
/// zeros are `-z`, `±iz` and their conjugates; in particular `i conj(z)` is a zero in the first
/// quadrant next to the imaginary axis. `f64` only.
///
/// **Accuracy:** each component within `2e-13 / (π abs(z))` plus `4 ε` of itself (`ε = 2^-52`),
/// checked against mpmath up to `n = 100000`.
///
/// **Work:** at most four Newton steps per zero, each with two evaluations of the Faddeeva
/// function. SciPy 1.16.3 returns NaN from the 332nd zero on.
///
/// # Errors
///
/// [`ErfZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
///
/// let z = tsci_specials::fresnelc_zeros(1)?;
/// assert!((z[0] - Complex::new(1.743667486182003, 0.30573506362964936)).norm() < 4e-14);
/// # Ok::<(), tsci_specials::ErfZerosError>(())
/// ```
pub fn fresnelc_zeros(nt: usize) -> Result<Vec<Complex<f64>>, ErfZerosError> {
    collect(nt, |n| fresnel_zero(Fresnel::C, n))
}

/// The first `nt` zeros of the Fresnel integral `S(z) = ∫_0^z sin(πt²/2) dt` next to the
/// positive real axis, in increasing modulus (`scipy.special.fresnels_zeros(nt)`).
///
/// As [`fresnelc_zeros`](crate::fresnelc_zeros), with `S(iz) = -iS(z)`; the zero of order three
/// at the origin is not included.
///
/// # Errors
///
/// [`ErfZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
///
/// let z = tsci_specials::fresnels_zeros(1)?;
/// assert!((z[0] - Complex::new(2.009257011822007, 0.28854789733343966)).norm() < 4e-14);
/// # Ok::<(), tsci_specials::ErfZerosError>(())
/// ```
pub fn fresnels_zeros(nt: usize) -> Result<Vec<Complex<f64>>, ErfZerosError> {
    collect(nt, |n| fresnel_zero(Fresnel::S, n))
}

/// The first `nt` zeros of `S` and of `C`, in this order (`scipy.special.fresnel_zeros(nt)`).
///
/// The same values as [`fresnels_zeros`](crate::fresnels_zeros) and
/// [`fresnelc_zeros`](crate::fresnelc_zeros).
///
/// # Errors
///
/// [`ErfZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// use tsci_specials::{fresnel_zeros, fresnelc_zeros};
///
/// let (_s, c) = fresnel_zeros(3)?;
/// assert_eq!(c, fresnelc_zeros(3)?);
/// # Ok::<(), tsci_specials::ErfZerosError>(())
/// ```
#[allow(clippy::type_complexity)]
pub fn fresnel_zeros(nt: usize) -> Result<(Vec<Complex<f64>>, Vec<Complex<f64>>), ErfZerosError> {
    Ok((fresnels_zeros(nt)?, fresnelc_zeros(nt)?))
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;

    /// The documented work: at most four Newton steps, so the limit of eight is never reached.
    #[test]
    fn newton_takes_at_most_four_steps() {
        let steps = |start, step: &dyn Fn(Complex<f64>) -> Complex<f64>| {
            let count = Cell::new(0);
            newton(start, |z| {
                count.set(count.get() + 1);
                step(z)
            });
            count.get()
        };
        let large = [1e4, 1e6, 1e9, 1e12];
        for n in (1..=10_000).map(f64::from).chain(large) {
            assert!(steps(erf_start(n), &|z| erf_step(n, z)) <= 4, "erf {n}");
            for kind in [Fresnel::C, Fresnel::S] {
                let k = steps(fresnel_start(kind, n), &|z| fresnel_step(kind, n, z));
                assert!(k <= 4, "Fresnel {n}: {k}");
            }
        }
    }
}
