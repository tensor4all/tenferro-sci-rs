use std::ops::Deref;

use super::{
    expected_samples, hermite_coefficients, validate_knots, Extrapolate, PPoly, PiecewiseError,
};
use crate::Scalar;

/// A cubic Hermite spline with caller-supplied values and first derivatives.
///
/// The spline stores the same reusable [`PPoly`] representation as the other
/// interpolators. Methods on the wrapper dereference to that polynomial; use
/// [`as_ppoly`](Self::as_ppoly) to borrow it or [`into_ppoly`](Self::into_ppoly)
/// to take ownership.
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
        for interval in 0..intervals {
            for entry in 0..batch {
                let i = interval * batch + entry;
                let (y0, y1) = (y[i], y[i + batch]);
                let (d0, d1) = (dydx[i], dydx[i + batch]);
                let c = hermite_coefficients(x[interval], x[interval + 1], y0, y1, d0, d1);
                if (!c[0].is_finite() || !c[1].is_finite())
                    && [y0, y1, d0, d1].iter().all(|value| value.is_finite())
                {
                    return Err(PiecewiseError::UnrepresentableCoefficients {
                        interval,
                        component: entry,
                    });
                }
                for power in 0..4 {
                    coefficients[power * stride + interval * batch + entry] = c[power];
                }
            }
        }
        Ok(Self {
            ppoly: PPoly::new(coefficients, 3, x.to_vec(), batch_shape, extrapolate)?,
        })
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
