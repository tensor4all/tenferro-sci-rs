//! Akima's local slope weighting and SciPy's modified Akima convention.
//! See the parent module for the algorithm and reference revision.

use std::ops::Deref;

use super::{
    expected_samples, hermite_coefficients, validate_knots, Extrapolate, PPoly, PiecewiseError,
};

/// Local slope weighting used by [`Akima1DInterpolator`].
///
/// ```
/// use tsci_interpolate::AkimaMethod;
///
/// let method = AkimaMethod::Makima;
/// assert_eq!(method, AkimaMethod::Makima);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum AkimaMethod {
    /// Akima's original absolute-slope-difference weights.
    #[default]
    Akima,
    /// Modified Akima weights, adding half the absolute slope sum.
    Makima,
}

/// A piecewise cubic Akima or modified Akima interpolator for real ordinates.
/// Non-finite values propagate through the coefficient arithmetic.
///
/// The two slopes on each knot are extended by linear extrapolation at the
/// edges. Akima defaults to no extrapolation, matching SciPy. Two samples form
/// the line through those points.
///
/// ```
/// use tsci_interpolate::{Akima1DInterpolator, AkimaMethod};
///
/// let p = Akima1DInterpolator::with_method(&[0.0, 1.0, 2.0], &[0.0, 1.0, 1.5], AkimaMethod::Makima).unwrap();
/// assert_eq!(p.eval(&[0.0, 2.0]), vec![0.0, 1.5]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Akima1DInterpolator {
    ppoly: PPoly<f64>,
}

impl Akima1DInterpolator {
    /// Builds a scalar-valued Akima interpolator with the default method and no extrapolation.
    ///
    /// # Errors
    ///
    /// Returns [`PiecewiseError::TooFewKnots`], [`PiecewiseError::NonFiniteKnot`],
    /// [`PiecewiseError::NotStrictlyIncreasing`], [`PiecewiseError::BatchShapeTooLarge`],
    /// [`PiecewiseError::SampleLength`] or [`PiecewiseError::SizeOverflow`] for invalid input shapes.
    ///
    /// ```
    /// use tsci_interpolate::Akima1DInterpolator;
    ///
    /// let p = Akima1DInterpolator::new(&[0.0, 2.0], &[1.0, 5.0]).unwrap();
    /// assert_eq!(p.eval(&[0.0, 1.0, 2.0]), vec![1.0, 3.0, 5.0]);
    /// assert!(p.eval(&[-1.0])[0].is_nan());
    /// ```
    pub fn new(x: &[f64], y: &[f64]) -> Result<Self, PiecewiseError> {
        Self::with_options(x, y, &[], AkimaMethod::Akima, false)
    }

    /// Builds scalar-valued Akima or Makima with no extrapolation.
    ///
    /// # Errors
    ///
    /// Returns [`PiecewiseError::TooFewKnots`], [`PiecewiseError::NonFiniteKnot`],
    /// [`PiecewiseError::NotStrictlyIncreasing`], [`PiecewiseError::BatchShapeTooLarge`],
    /// [`PiecewiseError::SampleLength`] or [`PiecewiseError::SizeOverflow`] for invalid input shapes.
    ///
    /// ```
    /// use tsci_interpolate::{Akima1DInterpolator, AkimaMethod};
    ///
    /// let p = Akima1DInterpolator::with_method(&[0.0, 1.0, 2.0], &[0.0, 1.0, 1.5], AkimaMethod::Akima).unwrap();
    /// assert!((p.eval(&[1.0])[0] - 1.0).abs() < 1e-14);
    /// ```
    pub fn with_method(x: &[f64], y: &[f64], method: AkimaMethod) -> Result<Self, PiecewiseError> {
        Self::with_options(x, y, &[], method, false)
    }

    /// Builds Akima or Makima from flattened `[sample, batch...]` real ordinates.
    ///
    /// # Errors
    ///
    /// Returns [`PiecewiseError::TooFewKnots`], [`PiecewiseError::NonFiniteKnot`],
    /// [`PiecewiseError::NotStrictlyIncreasing`], [`PiecewiseError::BatchShapeTooLarge`],
    /// [`PiecewiseError::SampleLength`] or [`PiecewiseError::SizeOverflow`] for invalid input shapes.
    ///
    /// ```
    /// use tsci_interpolate::{Akima1DInterpolator, AkimaMethod};
    ///
    /// let p = Akima1DInterpolator::with_options(
    ///     &[0.0, 1.0], &[1.0, 2.0, 3.0, 5.0], &[2], AkimaMethod::Makima, true,
    /// ).unwrap();
    /// assert_eq!(p.eval(&[0.0, 1.0]), vec![1.0, 2.0, 3.0, 5.0]);
    /// ```
    pub fn with_options(
        x: &[f64],
        y: &[f64],
        batch_shape: &[usize],
        method: AkimaMethod,
        extrapolate: bool,
    ) -> Result<Self, PiecewiseError> {
        validate_knots(x, true)?;
        let batch = expected_samples(x, batch_shape, "y", y.len())?;
        let intervals = x.len() - 1;
        let stride = intervals
            .checked_mul(batch)
            .ok_or(PiecewiseError::SizeOverflow("Akima coefficient"))?;
        let size = 4usize
            .checked_mul(stride)
            .ok_or(PiecewiseError::SizeOverflow("Akima coefficient"))?;
        let mut coefficients = vec![0.0; size];
        let tangents = akima_tangents(x, y, batch, method);
        for interval in 0..intervals {
            for entry in 0..batch {
                let (c, _) = hermite_coefficients::<f64, false>(
                    x[interval],
                    x[interval + 1],
                    y[interval * batch + entry],
                    y[(interval + 1) * batch + entry],
                    tangents[interval * batch + entry],
                    tangents[(interval + 1) * batch + entry],
                );
                for power in 0..4 {
                    coefficients[power * stride + interval * batch + entry] = c[power];
                }
            }
        }
        Ok(Self {
            ppoly: PPoly::new(
                coefficients,
                3,
                x.to_vec(),
                batch_shape,
                if extrapolate {
                    Extrapolate::Enabled
                } else {
                    Extrapolate::Disabled
                },
            )?,
        })
    }

    /// Borrows the shared piecewise-polynomial representation.
    ///
    /// ```
    /// use tsci_interpolate::Akima1DInterpolator;
    ///
    /// let p = Akima1DInterpolator::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
    /// assert_eq!(p.as_ppoly().degree(), 3);
    /// ```
    pub fn as_ppoly(&self) -> &PPoly<f64> {
        &self.ppoly
    }

    /// Consumes the interpolator and returns its [`PPoly`].
    ///
    /// ```
    /// use tsci_interpolate::Akima1DInterpolator;
    ///
    /// let p = Akima1DInterpolator::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
    /// assert_eq!(p.into_ppoly().eval(&[0.5]), vec![0.5]);
    /// ```
    pub fn into_ppoly(self) -> PPoly<f64> {
        self.ppoly
    }
}

impl Deref for Akima1DInterpolator {
    type Target = PPoly<f64>;

    fn deref(&self) -> &Self::Target {
        &self.ppoly
    }
}

fn akima_tangents(x: &[f64], y: &[f64], batch: usize, method: AkimaMethod) -> Vec<f64> {
    let samples = x.len();
    let mut tangents = vec![0.0; samples * batch];
    let h: Vec<f64> = x.windows(2).map(|pair| pair[1] - pair[0]).collect();
    if samples == 2 {
        for entry in 0..batch {
            let slope = (y[batch + entry] - y[entry]) / h[0];
            tangents[entry] = slope;
            tangents[batch + entry] = slope;
        }
        return tangents;
    }

    let mut extended = vec![0.0; samples + 3];
    let mut fallback = Vec::with_capacity(tangents.len());
    let mut max_weight: f64 = 0.0;
    for entry in 0..batch {
        for (i, &width) in h.iter().enumerate() {
            extended[i + 2] = (y[(i + 1) * batch + entry] - y[i * batch + entry]) / width;
        }
        extended[1] = 2.0 * extended[2] - extended[3];
        extended[0] = 2.0 * extended[1] - extended[2];
        extended[samples + 1] = 2.0 * extended[samples] - extended[samples - 1];
        extended[samples + 2] = 2.0 * extended[samples + 1] - extended[samples];
        for (i, window) in extended.windows(4).enumerate() {
            let (w1, w2) = akima_weights(window, method);
            let denominator = w1 + w2;
            let index = i * batch + entry;
            let outer_mean = 0.5 * (window[0] + window[3]);
            if denominator > 0.0 {
                max_weight = max_weight.max(denominator);
                fallback.push((index, denominator, outer_mean));
                let numerator = w1 * window[1] + w2 * window[2];
                tangents[index] = if numerator.is_normal() {
                    numerator / denominator
                } else {
                    // Normalize before multiplying when the intermediate
                    // slope products overflow or underflow.
                    (w1 / denominator) * window[1] + (w2 / denominator) * window[2]
                };
            } else {
                // A zero-weight node will take the fallback regardless of
                // the maximum over the rest of the samples.
                tangents[index] = outer_mean;
            }
        }
    }

    // SciPy's _cubic.py uses one threshold across every node and batch entry.
    let threshold = 1e-9 * max_weight;
    for (index, weight, outer_mean) in fallback {
        if weight <= threshold {
            tangents[index] = outer_mean;
        }
    }
    tangents
}

fn akima_weights(slopes: &[f64], method: AkimaMethod) -> (f64, f64) {
    let mut w1 = (slopes[3] - slopes[2]).abs();
    let mut w2 = (slopes[1] - slopes[0]).abs();
    if method == AkimaMethod::Makima {
        w1 += 0.5 * (slopes[3] + slopes[2]).abs();
        w2 += 0.5 * (slopes[1] + slopes[0]).abs();
    }
    (w1, w2)
}
