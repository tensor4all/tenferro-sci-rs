//! Zeros of the Bessel functions of integer order and of their derivatives (#99).
//!
//! The API and conventions follow SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`), `scipy/special/_basic.py`. The
//! implementation is written from the NIST DLMF; the `specfun` routines `jyzo` and `jdzo`
//! behind SciPy's functions are not translated.
//!
//! Each zero is computed on its own, in two steps:
//!
//! 1. **Start.** For `n >= 1` the leading term of Olver's uniform expansion (DLMF 10.21.41 and
//!    10.21.43), `n z(ζ)` with `ζ = n^(-2/3) a`, where `a` is the zero of the same index of `Ai`,
//!    `Ai'`, `Bi` or `Bi'` (DLMF 9.9.6 to 9.9.21). For `n = 0` McMahon's expansion (DLMF
//!    10.21.19). The start is within 0.2 of the zero, and two zeros of one function are more
//!    than 3 apart, so the index is right by construction: no zero is skipped or repeated.
//! 2. **Refinement.** Halley's iteration (third order), with the higher derivatives from
//!    Bessel's equation. The last step adds a small correction to a rounded abscissa, so its
//!    own rounding is the only one of the size of an ulp.

use core::cmp::Ordering;
use core::f64::consts::PI;
use std::collections::BinaryHeap;

use thiserror::Error;

/// The orders at which [`crate::jv`] evaluates in two-word arithmetic.
const MAX_ORDER: u64 = 16_383;
/// The first zeros of `Ai'` and `Bi`, where the expansions of DLMF 9.9 are too coarse.
const AI_PRIME_1: f64 = -1.018_792_971_647_471;
const BI_1: f64 = -1.173_713_222_709_128;

/// Errors of the Bessel-zero functions.
///
/// # Examples
///
/// ```
/// use tsci_specials::{jn_zeros, BesselZerosError};
///
/// assert_eq!(jn_zeros(0, 0), Err(BesselZerosError::InvalidCount(0)));
/// ```
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum BesselZerosError {
    /// The number of zeros is 0 (SciPy raises `ValueError` too), or so large that the result
    /// cannot be allocated.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{yn_zeros, BesselZerosError};
    ///
    /// assert_eq!(yn_zeros(1, 0), Err(BesselZerosError::InvalidCount(0)));
    /// ```
    #[error("the number of zeros must be positive and the result must fit in memory, got {0}")]
    InvalidCount(usize),

    /// The absolute value of the order is above 16383, or [`crate::jnjnp_zeros`] would need
    /// such an order.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{jn_zeros, BesselZerosError};
    ///
    /// assert_eq!(jn_zeros(-16384, 1), Err(BesselZerosError::InvalidOrder(16384)));
    /// ```
    #[error("the absolute value of the order must be at most 16383, got {0}")]
    InvalidOrder(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    J,
    Jp,
    Y,
    Yp,
}

/// `(f, f')` for `f = J_n` or `Y_n`, with `f' = f_(n-1) - (n/x) f_n` (DLMF 10.6.2).
fn values(kind: Kind, n: u64, x: f64) -> (f64, f64) {
    let f = |n: u64| match kind {
        Kind::J | Kind::Jp => crate::jv(n as f64, x),
        Kind::Y | Kind::Yp => crate::yn(n as i64, x),
    };
    let fn_ = f(n);
    if n == 0 {
        (fn_, -f(1))
    } else {
        (fn_, f(n - 1) - n as f64 / x * fn_)
    }
}

/// The `k`-th negative zero of `Ai`, `Ai'`, `Bi` or `Bi'` (DLMF 9.9.6 to 9.9.21), as a start:
/// within `2e-3`.
fn airy_zero(kind: Kind, k: f64) -> f64 {
    let (shift, derivative) = match kind {
        Kind::J => (1.0, false),
        Kind::Jp if k == 1.0 => return AI_PRIME_1,
        Kind::Jp => (3.0, true),
        Kind::Y if k == 1.0 => return BI_1,
        Kind::Y => (3.0, false),
        Kind::Yp => (1.0, true),
    };
    let t = 3.0 * PI / 8.0 * (4.0 * k - shift);
    let s = 1.0 / (t * t);
    let series = if derivative {
        1.0 + s * (-7.0 / 48.0 + s * 35.0 / 288.0)
    } else {
        1.0 + s * (5.0 / 48.0 - s * 5.0 / 36.0)
    };
    -(t * t).cbrt() * series
}

/// A start for the `k`-th positive zero, `k >= 1`; `n >= 1` for the derivatives.
fn start(kind: Kind, n: u64, k: f64) -> f64 {
    if n == 0 {
        let beta = match kind {
            Kind::J | Kind::Yp => k - 0.25,
            Kind::Y | Kind::Jp => k - 0.75,
        } * PI;
        return beta + 0.125 / beta;
    }
    // w = (2/3) (-ζ)^(3/2) = sqrt(z^2 - 1) - arcsec(z) (DLMF 10.20.3) = u - atan(u), with
    // u = sqrt(z^2 - 1). The function of u is convex, so Newton's iteration converges.
    let nu = n as f64;
    let a = -airy_zero(kind, k);
    let w = 2.0 / 3.0 * a * a.sqrt() / nu;
    let mut u = if w < 1.0 {
        (3.0 * w).cbrt()
    } else {
        w + PI / 2.0
    };
    for _ in 0..5 {
        u -= (u - u.atan() - w) * (1.0 + u * u) / (u * u);
    }
    nu * u.hypot(1.0)
}

/// The `k`-th positive zero, `k >= 1`.
fn zero(kind: Kind, n: u64, k: usize) -> f64 {
    // J_0' = -J_1 and Y_0' = -Y_1.
    let (kind, n) = match (kind, n) {
        (Kind::Jp, 0) => (Kind::J, 1),
        (Kind::Yp, 0) => (Kind::Y, 1),
        other => other,
    };
    let nu = n as f64;
    let mut x = start(kind, n, k as f64);
    // Two or three steps suffice; the limit is a safeguard.
    for _ in 0..8 {
        let (f, d) = values(kind, n, x);
        let q = (1.0 - nu / x) * (1.0 + nu / x);
        let d2 = -d / x - q * f;
        let (g, g1, g2) = match kind {
            Kind::J | Kind::Y => (f, d, d2),
            Kind::Jp | Kind::Yp => {
                let r = nu / x;
                (d, d2, -d2 / x + d / (x * x) - q * d - 2.0 * r * r / x * f)
            }
        };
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

pub(crate) fn collect<T>(nt: usize, f: impl Fn(usize) -> T) -> Result<Vec<T>, BesselZerosError> {
    if nt == 0 {
        return Err(BesselZerosError::InvalidCount(nt));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(nt)
        .map_err(|_| BesselZerosError::InvalidCount(nt))?;
    out.extend((1..=nt).map(f));
    Ok(out)
}

fn zeros(kind: Kind, n: i64, nt: usize) -> Result<Vec<f64>, BesselZerosError> {
    let n = n.unsigned_abs();
    if n > MAX_ORDER {
        return Err(BesselZerosError::InvalidOrder(n));
    }
    collect(nt, |k| zero(kind, n, k))
}

/// The first `nt` positive zeros of `J_n`, in increasing order
/// (`scipy.special.jn_zeros(n, nt)`).
///
/// A negative `n` gives the zeros of `J_abs(n) = ±J_n`. For `n != 0` the zero at `x = 0` is not
/// included. `f64` only.
///
/// **Accuracy:** within `2 ε x` (`ε = 2^-52`), against mpmath for orders 0 to 16383.
///
/// **Work:** two or three evaluations of [`jv`](crate::jv) at two orders per zero.
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated, and
/// [`BesselZerosError::InvalidOrder`] if `abs(n) > 16383`.
///
/// # Examples
///
/// ```
/// let z = tsci_specials::jn_zeros(0, 3)?;
/// assert!((z[0] - 2.404825557695773).abs() < 1e-15);
/// assert!((z[2] - 8.653727912911013).abs() < 4e-15);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn jn_zeros(n: i64, nt: usize) -> Result<Vec<f64>, BesselZerosError> {
    zeros(Kind::J, n, nt)
}

/// The first `nt` positive zeros of `J_n'`, in increasing order
/// (`scipy.special.jnp_zeros(n, nt)`).
///
/// The zero of `J_n'` at `x = 0` is not included, also for `n = 0`, where DLMF 10.21(i) counts it
/// as the first one. The accuracy, the limits and negative orders are those of [`jn_zeros`].
///
/// # Errors
///
/// Those of [`jn_zeros`].
///
/// # Examples
///
/// ```
/// // The lowest mode of a circular waveguide, TE11.
/// let z = tsci_specials::jnp_zeros(1, 1)?;
/// assert!((z[0] - 1.8411837813406593).abs() < 1e-15);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn jnp_zeros(n: i64, nt: usize) -> Result<Vec<f64>, BesselZerosError> {
    zeros(Kind::Jp, n, nt)
}

/// The first `nt` positive zeros of `Y_n`, in increasing order
/// (`scipy.special.yn_zeros(n, nt)`).
///
/// The accuracy, the limits and negative orders are those of [`jn_zeros`], with
/// [`yn`](crate::yn) in place of `jv`.
///
/// # Errors
///
/// Those of [`jn_zeros`].
///
/// # Examples
///
/// ```
/// let z = tsci_specials::yn_zeros(2, 1)?;
/// assert!((z[0] - 3.3842417671495935).abs() < 2e-15);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn yn_zeros(n: i64, nt: usize) -> Result<Vec<f64>, BesselZerosError> {
    zeros(Kind::Y, n, nt)
}

/// The first `nt` positive zeros of `Y_n'`, in increasing order
/// (`scipy.special.ynp_zeros(n, nt)`).
///
/// The accuracy, the limits and negative orders are those of [`yn_zeros`].
///
/// # Errors
///
/// Those of [`jn_zeros`].
///
/// # Examples
///
/// ```
/// let z = tsci_specials::ynp_zeros(0, 1)?;
/// assert!((z[0] - 2.197141326031017).abs() < 1e-15);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn ynp_zeros(n: i64, nt: usize) -> Result<Vec<f64>, BesselZerosError> {
    zeros(Kind::Yp, n, nt)
}

/// The first `nt` positive zeros of `J_n`, `J_n'`, `Y_n` and `Y_n'`, in this order
/// (`scipy.special.jnyn_zeros(n, nt)`).
///
/// The same values as [`jn_zeros`], [`jnp_zeros`], [`yn_zeros`] and [`ynp_zeros`].
///
/// # Errors
///
/// Those of [`jn_zeros`].
///
/// # Examples
///
/// ```
/// use tsci_specials::{jn_zeros, jnyn_zeros, ynp_zeros};
///
/// let (j, _jp, _y, yp) = jnyn_zeros(3, 4)?;
/// assert_eq!(j, jn_zeros(3, 4)?);
/// assert_eq!(yp, ynp_zeros(3, 4)?);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
#[allow(clippy::type_complexity)]
pub fn jnyn_zeros(
    n: i64,
    nt: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), BesselZerosError> {
    Ok((
        jn_zeros(n, nt)?,
        jnp_zeros(n, nt)?,
        yn_zeros(n, nt)?,
        ynp_zeros(n, nt)?,
    ))
}

fn zeros_and_values(
    kind: Kind,
    n: u64,
    nt: usize,
) -> Result<(Vec<f64>, Vec<f64>), BesselZerosError> {
    let z = collect(nt, |k| zero(kind, n, k))?;
    let v = collect(nt, |k| {
        let (f, d) = values(kind, n, z[k - 1]);
        if kind == Kind::Yp {
            f
        } else {
            d
        }
    })?;
    Ok((z, v))
}

/// The first `nt` positive zeros `z` of `Y_0`, and `Y_0'(z)` (`scipy.special.y0_zeros(nt)`).
///
/// SciPy 1.16.3 returns `Y_1(z) = -Y_0'(z)` as the second array, against its documentation; this
/// function returns `Y_0'(z)`.
///
/// SciPy returns both as complex arrays, with zero imaginary parts; here they are real. The
/// complex zeros (`complex=True`) are [`y0_complex_zeros`](crate::y0_complex_zeros). The accuracy
/// of the zeros is that of [`yn_zeros`]; the values are within `16 ε` relative.
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// let (z, d) = tsci_specials::y0_zeros(1)?;
/// assert!((z[0] - 0.8935769662791675).abs() < 1e-15);
/// assert!((d[0] - 0.8794208024971948).abs() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn y0_zeros(nt: usize) -> Result<(Vec<f64>, Vec<f64>), BesselZerosError> {
    zeros_and_values(Kind::Y, 0, nt)
}

/// The first `nt` positive zeros `z` of `Y_1`, and `Y_1'(z)` (`scipy.special.y1_zeros(nt)`).
///
/// Real values and accuracy as for [`y0_zeros`].
///
/// # Errors
///
/// Those of [`y0_zeros`].
///
/// # Examples
///
/// ```
/// let (z, d) = tsci_specials::y1_zeros(1)?;
/// assert!((z[0] - 2.197141326031017).abs() < 1e-15);
/// assert!((d[0] - 0.5207864124022675).abs() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn y1_zeros(nt: usize) -> Result<(Vec<f64>, Vec<f64>), BesselZerosError> {
    zeros_and_values(Kind::Y, 1, nt)
}

/// The first `nt` positive zeros `z` of `Y_1'`, and `Y_1(z)` (`scipy.special.y1p_zeros(nt)`).
///
/// Real values and accuracy as for [`y0_zeros`].
///
/// # Errors
///
/// Those of [`y0_zeros`].
///
/// # Examples
///
/// ```
/// let (z, y) = tsci_specials::y1p_zeros(1)?;
/// assert!((z[0] - 3.6830228565851773).abs() < 2e-15);
/// assert!((y[0] - 0.4167299281064511).abs() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn y1p_zeros(nt: usize) -> Result<(Vec<f64>, Vec<f64>), BesselZerosError> {
    zeros_and_values(Kind::Yp, 1, nt)
}

/// One zero returned by [`jnjnp_zeros`].
///
/// # Examples
///
/// ```
/// let first = tsci_specials::jnjnp_zeros(3)?[2];
/// assert_eq!((first.order, first.index, first.derivative), (0, 1, false));
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct BesselModeZero {
    /// The zero.
    pub zero: f64,
    /// The order `n`.
    pub order: u32,
    /// The serial number `m` of the zero among the positive zeros of its function; 0 for the
    /// zero of `J_0'` at the origin.
    pub index: usize,
    /// Whether this is a zero of `J_n'` (SciPy's `t = 1`) and not of `J_n` (`t = 0`).
    pub derivative: bool,
}

/// The heap returns the smallest zero first, and `J_1` before `J_0'` at their common zeros.
struct Next(BesselModeZero);

impl Next {
    fn new(order: u32, index: usize, derivative: bool) -> Self {
        let kind = if derivative { Kind::Jp } else { Kind::J };
        Self(BesselModeZero {
            zero: zero(kind, u64::from(order), index),
            order,
            index,
            derivative,
        })
    }
}

impl Ord for Next {
    fn cmp(&self, other: &Self) -> Ordering {
        let (a, b) = (&self.0, &other.0);
        b.zero
            .total_cmp(&a.zero)
            .then(b.derivative.cmp(&a.derivative))
            .then(b.order.cmp(&a.order))
    }
}

impl PartialOrd for Next {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Next {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Next {}

/// The `nt` smallest zeros of all `J_n` and `J_n'`, `n >= 0`, in increasing order
/// (`scipy.special.jnjnp_zeros(nt)`).
///
/// These are the cutoffs of the modes of a circular waveguide. As in SciPy, the first entry is
/// the zero of `J_0'` at `x = 0`, with index 0, which [`jnp_zeros`] leaves out; and where `J_1`
/// and `J_0' = -J_1` vanish together, the entry of `J_1` comes first (SciPy's order at these ties
/// depends on rounding). SciPy's limit of 1200 zeros does not apply. The accuracy is that of [`jn_zeros`].
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated, and
/// [`BesselZerosError::InvalidOrder`] if an order above 16383 is needed (tens of millions of
/// zeros).
///
/// # Examples
///
/// ```
/// let z = tsci_specials::jnjnp_zeros(4)?;
/// assert_eq!(z[0].zero, 0.0);
/// // TE11, TM01, TE21.
/// let modes: Vec<_> = z[1..].iter().map(|z| (z.order, z.index, z.derivative)).collect();
/// assert_eq!(modes, [(1, 1, true), (0, 1, false), (2, 1, true)]);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn jnjnp_zeros(nt: usize) -> Result<Vec<BesselModeZero>, BesselZerosError> {
    if nt == 0 {
        return Err(BesselZerosError::InvalidCount(nt));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(nt)
        .map_err(|_| BesselZerosError::InvalidCount(nt))?;
    out.push(BesselModeZero {
        zero: 0.0,
        order: 0,
        index: 0,
        derivative: true,
    });
    // The first zero of J_n' is the smallest one of order n >= 1 and increases with n
    // (DLMF 10.21.3), so order n + 1 enters when it is taken.
    let mut heap = BinaryHeap::from([
        Next::new(0, 1, false),
        Next::new(0, 1, true),
        Next::new(1, 1, true),
    ]);
    while out.len() < nt {
        let Some(Next(z)) = heap.pop() else { break };
        out.push(z);
        heap.push(Next::new(z.order, z.index + 1, z.derivative));
        if z.order > 0 && z.index == 1 && z.derivative {
            heap.push(Next::new(z.order, 1, false));
            if u64::from(z.order) == MAX_ORDER {
                return Err(BesselZerosError::InvalidOrder(MAX_ORDER + 1));
            }
            heap.push(Next::new(z.order + 1, 1, true));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The claim that fixes the index of each zero: the start is within 0.2 of it, against a
    /// spacing above 3 (`tests/bessel_zeros.rs` checks the zeros themselves).
    #[test]
    fn starts_are_close_to_their_zeros() {
        let mut worst = [0.0_f64; 4];
        for (i, kind) in [Kind::J, Kind::Jp, Kind::Y, Kind::Yp]
            .into_iter()
            .enumerate()
        {
            for n in [0, 1, 2, 3, 7, 20, 100, 1000, MAX_ORDER] {
                if n == 0 && matches!(kind, Kind::Jp | Kind::Yp) {
                    continue;
                }
                let mut last = f64::NEG_INFINITY;
                for k in 1..=60 {
                    let z = zero(kind, n, k);
                    assert!(z - last > 3.0, "{kind:?} {n} {k}");
                    last = z;
                    worst[i] = worst[i].max((start(kind, n, k as f64) - z).abs());
                }
            }
        }
        assert!(worst.iter().all(|w| *w < 0.2), "{worst:?}");
        println!("{worst:?}");
    }
}
