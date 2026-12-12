//! Cubic Hermite coefficients from the endpoint value and slope conditions.
//! See the parent module for SciPy API conventions and provenance.

use std::ops::Deref;

use super::{
    expected_samples, hermite_coefficients, scaled_hermite_coefficients, validate_knots,
    Extrapolate, PPoly, PiecewiseError,
};
use crate::scalar::difference_tail;
use crate::Scalar;

/// A cubic Hermite spline with caller-supplied values and first derivatives.
///
/// The spline stores the same reusable [`PPoly`] representation as the other
/// interpolators. Methods on the wrapper dereference to that polynomial; use
/// [`as_ppoly`](Self::as_ppoly) to borrow it or [`into_ppoly`](Self::into_ppoly)
/// to take ownership.
/// Non-finite values and slopes propagate through coefficient arithmetic.
///
/// ```
/// use tsci_interpolate::CubicHermiteSpline;
///
/// let h = CubicHermiteSpline::new(&[0.0, 1.0], &[0.0, 1.0], &[1.0, 1.0]).unwrap();
/// assert!((h.eval(&[0.5])[0] - 0.5).abs() < 1e-14);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct CubicHermiteSpline<T: Scalar> {
    ppoly: PPoly<T>,
}

impl<T: Scalar> CubicHermiteSpline<T> {
    /// Builds a scalar-valued cubic Hermite spline with extrapolation enabled.
    ///
    /// # Errors
    ///
    /// Returns [`PiecewiseError::TooFewKnots`], [`PiecewiseError::NonFiniteKnot`],
    /// [`PiecewiseError::NotStrictlyIncreasing`], [`PiecewiseError::BatchShapeTooLarge`],
    /// [`PiecewiseError::SampleLength`] or [`PiecewiseError::SizeOverflow`] for invalid input shapes.
    /// Returns [`PiecewiseError::UnrepresentableCoefficients`] if finite data produce
    /// nonfinite power coefficients.
    ///
    /// ```
    /// use tsci_interpolate::CubicHermiteSpline;
    ///
    /// let h = CubicHermiteSpline::new(&[0.0, 2.0], &[1.0, 5.0], &[2.0, 2.0]).unwrap();
    /// assert_eq!(h.eval(&[0.0, 1.0, 2.0]), vec![1.0, 3.0, 5.0]);
    /// ```
    pub fn new(x: &[f64], y: &[T], dydx: &[T]) -> Result<Self, PiecewiseError> {
        Self::with_options(x, y, dydx, &[], Extrapolate::Enabled)
    }

    /// Builds a Hermite spline for flattened `[sample, batch...]` value and derivative arrays.
    ///
    /// # Errors
    ///
    /// Returns [`PiecewiseError::TooFewKnots`], [`PiecewiseError::NonFiniteKnot`],
    /// [`PiecewiseError::NotStrictlyIncreasing`], [`PiecewiseError::BatchShapeTooLarge`],
    /// [`PiecewiseError::SampleLength`] or [`PiecewiseError::SizeOverflow`] for invalid input shapes.
    /// Returns [`PiecewiseError::UnrepresentableCoefficients`] if finite data produce
    /// nonfinite power coefficients.
    ///
    /// ```
    /// use tsci_interpolate::{CubicHermiteSpline, Extrapolate};
    ///
    /// let h = CubicHermiteSpline::with_options(
    ///     &[0.0, 1.0], &[1.0, 2.0, 2.0, 4.0], &[1.0, 0.0, 0.0, 2.0], &[2], Extrapolate::Disabled,
    /// ).unwrap();
    /// assert_eq!(h.eval(&[0.0, 1.0]), vec![1.0, 2.0, 2.0, 4.0]);
    /// ```
    pub fn with_options(
        x: &[f64],
        y: &[T],
        dydx: &[T],
        batch_shape: &[usize],
        extrapolate: Extrapolate,
    ) -> Result<Self, PiecewiseError> {
        validate_knots(x, true)?;
        let batch = expected_samples(x, batch_shape, "y", y.len())?;
        let expected = x
            .len()
            .checked_mul(batch)
            .ok_or(PiecewiseError::SizeOverflow("Hermite sample"))?;
        if dydx.len() != expected {
            return Err(PiecewiseError::SampleLength {
                what: "dydx",
                actual: dydx.len(),
                expected,
            });
        }
        let intervals = x.len() - 1;
        let stride = intervals
            .checked_mul(batch)
            .ok_or(PiecewiseError::SizeOverflow("Hermite coefficient"))?;
        let size = 4usize
            .checked_mul(stride)
            .ok_or(PiecewiseError::SizeOverflow("Hermite coefficient"))?;
        let mut coefficients = vec![T::zero(); size];
        'intervals: for interval in 0..intervals {
            for entry in 0..batch {
                let i = interval * batch + entry;
                let (y0, y1) = (y[i], y[i + batch]);
                let (d0, d1) = (dydx[i], dydx[i + batch]);
                let (c, overflowed) =
                    hermite_coefficients::<T, true>(x[interval], x[interval + 1], y0, y1, d0, d1);
                if overflowed {
                    Self::retry_interval(interval, x, y, dydx, batch, stride, &mut coefficients)?;
                    continue 'intervals;
                }
                for power in 0..4 {
                    coefficients[power * stride + interval * batch + entry] = c[power];
                }
            }
        }
        // A width may overflow even though dividing by it left finite
        // coefficients. The full span bounds every individual width.
        if !(x[intervals] - x[0]).is_finite()
            && let Some(interval) = x.windows(2).position(|k| !(k[1] - k[0]).is_finite())
        {
            // Strictly ordered finite knots have at most one such interval:
            // two overflowing widths would exceed the span from -MAX to MAX.
            Self::retry_interval(interval, x, y, dydx, batch, stride, &mut coefficients)?;
        }
        // Only the two boundary polynomials can be evaluated far from their
        // own interpolation intervals. Retain the secant's rounding error
        // there so extrapolation does not amplify it in the cubic term.
        Self::refine_boundary(0, x, y, dydx, batch, stride, &mut coefficients);
        if intervals > 1 {
            Self::refine_boundary(intervals - 1, x, y, dydx, batch, stride, &mut coefficients);
        }
        Ok(Self {
            ppoly: PPoly::new(coefficients, 3, x.to_vec(), batch_shape, extrapolate)?,
        })
    }

    #[cold]
    #[inline(never)]
    fn retry_interval(
        interval: usize,
        x: &[f64],
        y: &[T],
        dydx: &[T],
        batch: usize,
        stride: usize,
        coefficients: &mut [T],
    ) -> Result<(), PiecewiseError> {
        let (x0, x1) = (x[interval], x[interval + 1]);
        let wide = !(x1 - x0).is_finite();
        for component in 0..batch {
            let i = interval * batch + component;
            let (y0, y1) = (y[i], y[i + batch]);
            let (d0, d1) = (dydx[i], dydx[i + batch]);
            let (mut c, overflowed) = hermite_coefficients::<T, true>(x0, x1, y0, y1, d0, d1);
            if overflowed || (wide && [y0, y1, d0, d1].iter().all(|v| v.is_finite())) {
                let (a, b) = scaled_hermite_coefficients(x0, x1, y0, y1, d0, d1);
                if !a.is_finite() || !b.is_finite() {
                    return Err(PiecewiseError::UnrepresentableCoefficients {
                        interval,
                        component,
                    });
                }
                c = [a, b, d0, y0];
            }
            for power in 0..4 {
                coefficients[power * stride + i] = c[power];
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn refine_boundary(
        interval: usize,
        x: &[f64],
        y: &[T],
        dydx: &[T],
        batch: usize,
        stride: usize,
        coefficients: &mut [T],
    ) {
        let h = x[interval + 1] - x[interval];
        if !h.is_normal() {
            return;
        }
        let h_tail = difference_tail(x[interval + 1], x[interval], h);
        let width = T::from_real(h);
        let two = T::from_real(2.0);
        let three = T::from_real(3.0);
        for component in 0..batch {
            let i = interval * batch + component;
            let (y0, y1) = (y[i], y[i + batch]);
            let delta_y = y1 - y0;
            let delta = delta_y.fdiv(width);
            let delta_y_tail = difference_tail(y1, y0, delta_y);
            let remainder =
                delta.mul_add_real(-h, delta_y) + delta.mul_add_real(-h_tail, delta_y_tail);
            let correction = remainder.fdiv(width);
            let left = dydx[i] - delta;
            let right = dydx[i + batch] - delta;
            let a = ((left + right) - two * correction).fdiv(width).fdiv(width);
            let b = (three * correction - (left + left + right)).fdiv(width);
            if a.is_finite() && b.is_finite() {
                coefficients[i] = a;
                coefficients[stride + i] = b;
            }
        }
    }

    /// Borrows the shared piecewise-polynomial representation.
    ///
    /// ```
    /// use tsci_interpolate::CubicHermiteSpline;
    ///
    /// let h = CubicHermiteSpline::new(&[0.0, 1.0], &[0.0, 1.0], &[1.0, 1.0]).unwrap();
    /// assert_eq!(h.as_ppoly().degree(), 3);
    /// ```
    pub fn as_ppoly(&self) -> &PPoly<T> {
        &self.ppoly
    }

    /// Consumes the spline and returns its [`PPoly`].
    ///
    /// ```
    /// use tsci_interpolate::CubicHermiteSpline;
    ///
    /// let h = CubicHermiteSpline::new(&[0.0, 1.0], &[0.0, 1.0], &[1.0, 1.0]).unwrap();
    /// let p = h.into_ppoly();
    /// assert_eq!(p.eval(&[0.5]), vec![0.5]);
    /// ```
    pub fn into_ppoly(self) -> PPoly<T> {
        self.ppoly
    }
}

impl<T: Scalar> Deref for CubicHermiteSpline<T> {
    type Target = PPoly<T>;

    fn deref(&self) -> &Self::Target {
        &self.ppoly
    }
}
