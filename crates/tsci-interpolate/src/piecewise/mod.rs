//! Local piecewise-polynomial interpolation.
//!
//! The scalar-independent representation and cubic constructors follow the
//! array and interval conventions of SciPy 1.16.3 (`_interpolate.py`,
//! `_ppoly.pyx`, and `_cubic.py`, commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`). The coefficient formulas are
//! implemented from the polynomial identities and the published shape-preserving
//! Hermite, Akima and modified Akima rules; no SciPy implementation code is
//! translated. The polynomial companion matrix is passed to the existing
//! `colmat` eigenvalue backend.
//!
//! PCHIP follows Fritsch and Butland, “A method for constructing local monotone
//! piecewise cubic interpolants,” *SIAM Journal on Scientific and Statistical
//! Computing* 5(2), 300–304 (1984). Akima follows “A new method of interpolation
//! and smooth curve fitting based on local procedures,” *Journal of the ACM*
//! 17(4), 589–602 (1970); Makima uses the modified weights documented by SciPy.

mod akima;
mod cubic_hermite;
mod error;
mod pchip;
mod ppoly;

pub use akima::{Akima1DInterpolator, AkimaMethod};
pub use cubic_hermite::CubicHermiteSpline;
pub use error::PiecewiseError;
pub use pchip::{pchip_interpolate, pchip_interpolate_batched, PchipInterpolator};
pub use ppoly::PPoly;

use crate::Scalar;

/// How a [`PPoly`] treats evaluation outside its knot interval.
///
/// Periodic evaluation wraps into the interval from the first to last knot in
/// traversal order. Antiderivatives of periodic polynomials use disabled
/// extrapolation, matching SciPy's antiderivative contract.
///
/// ```
/// use tsci_interpolate::Extrapolate;
///
/// let mode = Extrapolate::Periodic;
/// assert_eq!(mode, Extrapolate::Periodic);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Extrapolate {
    /// Evaluate the first or last polynomial outside the knot interval.
    #[default]
    Enabled,
    /// Return NaN outside the knot interval.
    Disabled,
    /// Wrap queries periodically over the full knot interval.
    Periodic,
}

pub(crate) fn batch_len(batch_shape: &[usize]) -> Result<usize, PiecewiseError> {
    batch_shape
        .iter()
        .try_fold(1usize, |length, &dimension| length.checked_mul(dimension))
        .ok_or_else(|| PiecewiseError::BatchShapeTooLarge(batch_shape.to_vec()))
}

/// Validate knot shape and return whether the order is ascending. PPoly accepts repeated knots; interpolation constructors do
/// not. The all-equal case uses ascending traversal, which gives a defined right-interval rule for evaluation.
pub(crate) fn validate_knots(x: &[f64], strict: bool) -> Result<bool, PiecewiseError> {
    if x.len() < 2 {
        return Err(PiecewiseError::TooFewKnots { len: x.len() });
    }
    for (index, &value) in x.iter().enumerate() {
        if !value.is_finite() {
            return Err(PiecewiseError::NonFiniteKnot { index, value });
        }
    }
    let mut direction = 0i8;
    for (index, pair) in x.windows(2).enumerate() {
        if strict && pair[0] >= pair[1] {
            return Err(PiecewiseError::NotStrictlyIncreasing {
                index: index + 1,
                previous: pair[0],
                current: pair[1],
            });
        }
        let next = if pair[0] < pair[1] {
            1
        } else if pair[0] > pair[1] {
            -1
        } else {
            0
        };
        if next != 0 {
            if direction != 0 && direction != next {
                return Err(PiecewiseError::NonMonotoneKnots {
                    index: index + 1,
                    previous: pair[0],
                    current: pair[1],
                });
            }
            direction = next;
        }
    }
    Ok(direction >= 0)
}

pub(crate) fn expected_samples(
    x: &[f64],
    batch_shape: &[usize],
    what: &'static str,
    actual: usize,
) -> Result<usize, PiecewiseError> {
    let batch = batch_len(batch_shape)?;
    let expected = x
        .len()
        .checked_mul(batch)
        .ok_or(PiecewiseError::SizeOverflow("sample"))?;
    if expected != actual {
        return Err(PiecewiseError::SampleLength {
            what,
            actual,
            expected,
        });
    }
    Ok(batch)
}

#[inline]
pub(crate) fn hermite_coefficients<T: Scalar, const CHECK_RANGE: bool>(
    x0: f64,
    x1: f64,
    y0: T,
    y1: T,
    d0: T,
    d1: T,
) -> ([T; 4], bool) {
    let h = x1 - x0;
    let delta = (y1 - y0).fdiv(T::from_real(h));
    let two = T::from_real(2.0);
    let width = T::from_real(h);
    let a = (d0 + d1 - two * delta).fdiv(width).fdiv(width);
    let b = (T::from_real(3.0) * delta - two * d0 - d1).fdiv(width);
    if a.is_finite() && b.is_finite() && (!CHECK_RANGE || h.is_finite()) {
        return ([a, b, d0, y0], false);
    }
    if CHECK_RANGE {
        return retry_hermite_coefficients(x0, x1, y0, y1, d0, d1, delta);
    }
    let (a, b) = hermite_error_coefficients(width, delta, d0, d1);
    ([a, b, d0, y0], false)
}

#[inline]
fn hermite_error_coefficients<T: Scalar>(width: T, delta: T, d0: T, d1: T) -> (T, T) {
    // Large slopes on a tiny interval can amplify roundoff in the power
    // coefficients to infinity, even for an exactly linear segment.
    let left_error = d0 - delta;
    let right_error = d1 - delta;
    let a = (left_error + right_error).fdiv(width).fdiv(width);
    let b = -(left_error + left_error + right_error).fdiv(width);
    (a, b)
}

#[cold]
#[inline(never)]
fn retry_hermite_coefficients<T: Scalar>(
    x0: f64,
    x1: f64,
    y0: T,
    y1: T,
    d0: T,
    d1: T,
    delta: T,
) -> ([T; 4], bool) {
    let h = x1 - x0;
    let (a, b) = hermite_error_coefficients(T::from_real(h), delta, d0, d1);
    if (!a.is_finite() || !b.is_finite() || !h.is_finite())
        && [y0, y1, d0, d1].iter().all(|value| value.is_finite())
    {
        let (a, b) = scaled_hermite_coefficients(x0, x1, y0, y1, d0, d1, delta);
        return ([a, b, d0, y0], !a.is_finite() || !b.is_finite());
    }
    ([a, b, d0, y0], false)
}

fn scaled_hermite_coefficients<T: Scalar>(
    x0: f64,
    x1: f64,
    y0: T,
    y1: T,
    d0: T,
    d1: T,
    delta: T,
) -> (T, T) {
    let h = x1 - x0;
    let wide = !h.is_finite();
    let divide = |value: T| {
        if wide {
            (value * T::from_real(0.5)).fdiv(T::from_real(x1 * 0.5 - x0 * 0.5))
        } else {
            value.fdiv(T::from_real(h))
        }
    };
    // Scale values and slopes by the same binary factor to leave headroom
    // for the sample difference and the two linear combinations of slopes.
    let scale = T::from_real(1.0 / 16.0);
    let delta = if !wide && delta.is_finite() {
        delta * scale
    } else {
        divide(y1 * scale - y0 * scale)
    };
    let left_error = d0 * scale - delta;
    let right_error = d1 * scale - delta;
    let divide_and_restore = |value: T| {
        let factor = T::from_real(16.0);
        let restored = value * factor;
        if restored.is_finite() {
            divide(restored)
        } else {
            divide(value) * factor
        }
    };
    let a = divide_and_restore(divide(left_error + right_error));
    let b = divide_and_restore(-(left_error + left_error + right_error));
    (a, b)
}
