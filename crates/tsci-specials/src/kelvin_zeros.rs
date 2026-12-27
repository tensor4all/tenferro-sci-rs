//! Zeros of the Kelvin functions of order 0 and of their derivatives (#99).
//!
//! The API and conventions follow SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`), `scipy/special/_basic.py`. The
//! implementation is written from the NIST DLMF; the `specfun` routine `klvnzo` behind SciPy's
//! functions is not translated.
//!
//! By Hankel's expansions (DLMF 10.40.1, 10.40.2 and 10.61.1 to 10.61.4) each function is the real
//! or imaginary part of a modulus times `e^{±iθ(x)}`, with `θ = x/√2 + constant + phase of a series
//! in 1/x`. The `m`-th zero solves `x/√2 = t ∓ phase(x)`, with `t` from DLMF 10.70; a fixed-point
//! iteration contracts by about `3/(8 x^2)` at most. From `x = 30` on, this is the result, without
//! any exponential, so there is no largest index. (The other exponential in `ber x + i bei x` is
//! `e^{-√2 x} < 4e-19` relative.) Below, it is the start, within 0.1 of the zero, for Halley's
//! iteration with the functions of `generic/kelvin.rs`. The zeros of one function are more than
//! 4.3 apart, so the index is right by construction.

use core::f64::consts::{PI, SQRT_2};

use crate::bessel_zeros::{collect, BesselZerosError};
use crate::generic::kelvin::{ber_family, ker_family};

/// From here on the phase alone gives the zero.
const PHASE_MIN: f64 = 30.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kelvin {
    Ber,
    Bei,
    Ker,
    Kei,
    Berp,
    Beip,
    Kerp,
    Keip,
}

impl Kelvin {
    /// SciPy's order in `kelvin_zeros`.
    const ALL: [Self; 8] = [
        Self::Ber,
        Self::Bei,
        Self::Ker,
        Self::Kei,
        Self::Berp,
        Self::Beip,
        Self::Kerp,
        Self::Keip,
    ];

    fn derivative(self) -> bool {
        matches!(self, Self::Berp | Self::Beip | Self::Kerp | Self::Keip)
    }

    fn second_kind(self) -> bool {
        matches!(self, Self::Ker | Self::Kei | Self::Kerp | Self::Keip)
    }

    fn imaginary(self) -> bool {
        matches!(self, Self::Bei | Self::Kei | Self::Beip | Self::Keip)
    }

    /// `(g, g', g'')` of the function, from `w'' = i w - w'/x` for `w = ber + i bei` or
    /// `ker + i kei` (DLMF 10.61.3).
    fn values(self, x: f64) -> (f64, f64, f64) {
        let [re, im, d_re, d_im] = if self.second_kind() {
            ker_family(x)
        } else {
            ber_family(x)
        };
        let (d2_re, d2_im) = (-im - d_re / x, re - d_im / x);
        if self.derivative() {
            // w''' = i w' - w''/x + w'/x^2.
            let d3_re = -d_im - d2_re / x + d_re / (x * x);
            let d3_im = d_re - d2_im / x + d_im / (x * x);
            if self.imaginary() {
                (d_im, d2_im, d3_im)
            } else {
                (d_re, d2_re, d3_re)
            }
        } else if self.imaginary() {
            (im, d_im, d2_im)
        } else {
            (re, d_re, d2_re)
        }
    }

    /// The phase of `Σ_{k <= terms} s^k a_k(ν) x^(-k) e^{-ikπ/4}` (DLMF 10.17.1), `ν = 0` for the
    /// function, 1 for its derivative; `s = 1` for the second kind and -1 for the first.
    fn phase(self, x: f64, terms: u32) -> f64 {
        let s = if self.second_kind() { 1.0 } else { -1.0 };
        let mu = if self.derivative() { 4.0 } else { 0.0 };
        let h = core::f64::consts::FRAC_1_SQRT_2;
        let (mut re, mut im, mut r) = (1.0, 0.0, 1.0);
        for k in 1..=terms {
            let odd = f64::from(2 * k - 1);
            r *= s * (mu - odd * odd) / (8.0 * f64::from(k) * x);
            let (c, d) = [
                (1.0, 0.0),
                (h, -h),
                (0.0, -1.0),
                (-h, -h),
                (-1.0, 0.0),
                (-h, h),
                (0.0, 1.0),
                (h, h),
            ][(k % 8) as usize];
            re += r * c;
            im += r * d;
            if r.abs() < 1e-18 {
                break;
            }
        }
        im.atan2(re)
    }

    /// The solution of `x/√2 = t ± phase(x)` for the `m`-th zero.
    fn asymptotic(self, m: f64, terms: u32) -> f64 {
        let shift = match self {
            Self::Ber | Self::Kerp => -3.0,
            Self::Ker => -5.0,
            Self::Kei | Self::Beip => -1.0,
            Self::Bei | Self::Keip => 1.0,
            Self::Berp => 3.0,
        } / 8.0;
        let t = (m + shift) * PI;
        let sign = if self.second_kind() { 1.0 } else { -1.0 };
        let mut x = SQRT_2 * t;
        for _ in 0..6 {
            x = SQRT_2 * (t + sign * self.phase(x, terms));
        }
        x
    }

    /// The `m`-th positive zero, `m >= 1`.
    fn zero(self, m: usize) -> f64 {
        let mut x = self.asymptotic(m as f64, 2);
        if x >= PHASE_MIN {
            return self.asymptotic(m as f64, 40);
        }
        // Two or three steps suffice; the limit is a safeguard.
        for _ in 0..8 {
            let (g, g1, g2) = self.values(x);
            let newton = g / g1;
            let step = newton / (1.0 - 0.5 * newton * g2 / g1);
            x -= step;
            // The error after a step is a small multiple of its cube.
            if step.abs() <= 2e-6 {
                break;
            }
        }
        x
    }

    fn zeros(self, nt: usize) -> Result<Vec<f64>, BesselZerosError> {
        collect(nt, |m| self.zero(m))
    }
}

/// The first `nt` positive zeros of [`ber`](crate::ber), in increasing order
/// (`scipy.special.ber_zeros(nt)`).
///
/// **Accuracy:** within `8 ε` relative (`ε = 2^-52`) for all eight functions, against mpmath for the
/// first 5000 zeros. `f64` only.
///
/// **Work:** constant per zero.
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// let z = tsci_specials::ber_zeros(1)?;
/// assert!((z[0] - 2.84891782079514).abs() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn ber_zeros(nt: usize) -> Result<Vec<f64>, BesselZerosError> {
    Kelvin::Ber.zeros(nt)
}

/// The first `nt` positive zeros of [`bei`](crate::bei), in increasing order
/// (`scipy.special.bei_zeros(nt)`).
///
/// The zero at `x = 0` is not included.
///
/// The accuracy and the work are those of [`ber_zeros`].
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// let z = tsci_specials::bei_zeros(1)?;
/// assert!((z[0] - 5.026223951953152).abs() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn bei_zeros(nt: usize) -> Result<Vec<f64>, BesselZerosError> {
    Kelvin::Bei.zeros(nt)
}

/// The first `nt` positive zeros of [`ker`](crate::ker), in increasing order
/// (`scipy.special.ker_zeros(nt)`).
///
/// The accuracy and the work are those of [`ber_zeros`].
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// let z = tsci_specials::ker_zeros(1)?;
/// assert!((z[0] - 1.7185429596232313).abs() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn ker_zeros(nt: usize) -> Result<Vec<f64>, BesselZerosError> {
    Kelvin::Ker.zeros(nt)
}

/// The first `nt` positive zeros of [`kei`](crate::kei), in increasing order
/// (`scipy.special.kei_zeros(nt)`).
///
/// The accuracy and the work are those of [`ber_zeros`].
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// let z = tsci_specials::kei_zeros(1)?;
/// assert!((z[0] - 3.914667606843246).abs() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn kei_zeros(nt: usize) -> Result<Vec<f64>, BesselZerosError> {
    Kelvin::Kei.zeros(nt)
}

/// The first `nt` positive zeros of [`berp`](crate::berp), in increasing order
/// (`scipy.special.berp_zeros(nt)`).
///
/// The zero at `x = 0` is not included.
///
/// The accuracy and the work are those of [`ber_zeros`].
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// let z = tsci_specials::berp_zeros(1)?;
/// assert!((z[0] - 6.038710806721278).abs() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn berp_zeros(nt: usize) -> Result<Vec<f64>, BesselZerosError> {
    Kelvin::Berp.zeros(nt)
}

/// The first `nt` positive zeros of [`beip`](crate::beip), in increasing order
/// (`scipy.special.beip_zeros(nt)`).
///
/// The zero at `x = 0` is not included.
///
/// The accuracy and the work are those of [`ber_zeros`].
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// let z = tsci_specials::beip_zeros(1)?;
/// assert!((z[0] - 3.772673304934953).abs() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn beip_zeros(nt: usize) -> Result<Vec<f64>, BesselZerosError> {
    Kelvin::Beip.zeros(nt)
}

/// The first `nt` positive zeros of [`kerp`](crate::kerp), in increasing order
/// (`scipy.special.kerp_zeros(nt)`).
///
/// The accuracy and the work are those of [`ber_zeros`].
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// let z = tsci_specials::kerp_zeros(1)?;
/// assert!((z[0] - 2.6658397930175575).abs() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn kerp_zeros(nt: usize) -> Result<Vec<f64>, BesselZerosError> {
    Kelvin::Kerp.zeros(nt)
}

/// The first `nt` positive zeros of [`keip`](crate::keip), in increasing order
/// (`scipy.special.keip_zeros(nt)`).
///
/// The accuracy and the work are those of [`ber_zeros`].
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// let z = tsci_specials::keip_zeros(1)?;
/// assert!((z[0] - 4.931811941152377).abs() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn keip_zeros(nt: usize) -> Result<Vec<f64>, BesselZerosError> {
    Kelvin::Keip.zeros(nt)
}

/// The first `nt` positive zeros of all eight Kelvin functions, in the order `ber`, `bei`, `ker`,
/// `kei`, `ber'`, `bei'`, `ker'`, `kei'` (`scipy.special.kelvin_zeros(nt)`).
///
/// The same values as [`ber_zeros`] and the other seven functions.
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// use tsci_specials::{ber_zeros, keip_zeros, kelvin_zeros};
///
/// let [ber, .., keip] = kelvin_zeros(3)?;
/// assert_eq!(ber, ber_zeros(3)?);
/// assert_eq!(keip, keip_zeros(3)?);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn kelvin_zeros(nt: usize) -> Result<[Vec<f64>; 8], BesselZerosError> {
    let mut out: [Vec<f64>; 8] = Default::default();
    for (column, function) in out.iter_mut().zip(Kelvin::ALL) {
        *column = function.zeros(nt)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The claims that fix the index of each zero and join the two methods.
    #[test]
    fn asymptotic_starts_are_close_to_their_zeros() {
        for function in Kelvin::ALL {
            for m in 1..=12 {
                let z = function.zero(m);
                let start = function.asymptotic(m as f64, 2);
                assert!((start - z).abs() < 0.1, "{function:?} {m}: {start} {z}");
                assert!(function.zero(m + 1) - z > 4.3, "{function:?} {m}");
                if z > 26.0 {
                    let phase = function.asymptotic(m as f64, 40);
                    assert!(
                        (phase / z - 1.0).abs() < 2e-15,
                        "{function:?} {m}: {phase} {z}"
                    );
                }
            }
        }
    }
}
