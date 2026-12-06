//! Shape-preserving Hermite interpolation with Fritsch–Butland slopes.
//! See the parent module for the algorithm and SciPy reference revision.

use std::ops::Deref;

use super::{
    expected_samples, hermite_coefficients, validate_knots, Extrapolate, PPoly, PiecewiseError,
};

/// A shape-preserving piecewise cubic Hermite interpolator for real ordinates.
///
/// The derivative at an interior knot is zero when adjacent secants have
/// different signs or either is zero; otherwise it is their interval-weighted
/// harmonic mean. Endpoint slopes use the one-sided shape-preserving limiter.
/// Non-finite sample values are allowed and can propagate through the coefficients.
///
/// ```
/// use tsci_interpolate::PchipInterpolator;
///
/// let p = PchipInterpolator::new(&[0.0, 1.0, 2.0], &[0.0, 1.0, 1.5]).unwrap();
/// assert_eq!(p.eval(&[0.0, 2.0]), vec![0.0, 1.5]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct PchipInterpolator {
    ppoly: PPoly<f64>,
}

impl PchipInterpolator {
    /// Builds a scalar-valued PCHIP interpolator with extrapolation enabled.
    ///
    /// PCHIP accepts real ordinates, matching SciPy. Complex ordinates are not represented by this constructor.
    ///
    /// # Errors
    ///
    /// Returns [`PiecewiseError::TooFewKnots`], [`PiecewiseError::NonFiniteKnot`],
    /// [`PiecewiseError::NotStrictlyIncreasing`], [`PiecewiseError::BatchShapeTooLarge`],
    /// [`PiecewiseError::SampleLength`] or [`PiecewiseError::SizeOverflow`] for invalid input shapes.
    ///
    /// ```
    /// use tsci_interpolate::PchipInterpolator;
    ///
    /// let p = PchipInterpolator::new(&[0.0, 1.0, 3.0], &[0.0, 1.0, 2.0]).unwrap();
    /// assert_eq!(p.eval(&[0.0, 3.0]), vec![0.0, 2.0]);
    /// ```
    pub fn new(x: &[f64], y: &[f64]) -> Result<Self, PiecewiseError> {
        Self::with_options(x, y, &[], true)
    }

    /// Builds PCHIP for flattened `[sample, batch...]` real ordinates.
    ///
    /// # Errors
    ///
    /// Returns [`PiecewiseError::TooFewKnots`], [`PiecewiseError::NonFiniteKnot`],
    /// [`PiecewiseError::NotStrictlyIncreasing`], [`PiecewiseError::BatchShapeTooLarge`],
    /// [`PiecewiseError::SampleLength`] or [`PiecewiseError::SizeOverflow`] for invalid input shapes.
    ///
    /// ```
    /// use tsci_interpolate::PchipInterpolator;
    ///
    /// // Two independent monotone curves are stored sample-major.
    /// let p = PchipInterpolator::with_options(&[0.0, 1.0, 2.0], &[0.0, 0.0, 1.0, 2.0, 1.5, 4.0], &[2], false).unwrap();
    /// assert_eq!(p.eval(&[0.0, 2.0]), vec![0.0, 0.0, 1.5, 4.0]);
    /// ```
    pub fn with_options(
        x: &[f64],
        y: &[f64],
        batch_shape: &[usize],
        extrapolate: bool,
    ) -> Result<Self, PiecewiseError> {
        validate_knots(x, true)?;
        let batch = expected_samples(x, batch_shape, "y", y.len())?;
        let intervals = x.len() - 1;
        let stride = intervals
            .checked_mul(batch)
            .ok_or(PiecewiseError::SizeOverflow("PCHIP coefficient"))?;
        let size = 4usize
            .checked_mul(stride)
            .ok_or(PiecewiseError::SizeOverflow("PCHIP coefficient"))?;
        let mut coefficients = vec![0.0; size];
        let tangents = pchip_tangents(x, y, batch);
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
    /// use tsci_interpolate::PchipInterpolator;
    ///
    /// let p = PchipInterpolator::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
    /// assert_eq!(p.as_ppoly().degree(), 3);
    /// ```
    pub fn as_ppoly(&self) -> &PPoly<f64> {
        &self.ppoly
    }

    /// Consumes the interpolator and returns its [`PPoly`].
    ///
    /// ```
    /// use tsci_interpolate::PchipInterpolator;
    ///
    /// let p = PchipInterpolator::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
    /// assert_eq!(p.into_ppoly().eval(&[0.5]), vec![0.5]);
    /// ```
    pub fn into_ppoly(self) -> PPoly<f64> {
        self.ppoly
    }
}

impl Deref for PchipInterpolator {
    type Target = PPoly<f64>;

    fn deref(&self) -> &Self::Target {
        &self.ppoly
    }
}

/// Evaluates a scalar PCHIP interpolant or one of its derivatives.
///
/// `derivative` is zero for values, one for first derivatives, and so on. The
/// knots must be finite and strictly increasing; ordinates are real.
///
/// # Errors
///
/// Returns [`PiecewiseError`] when the knots or sample lengths are invalid.
///
/// ```
/// use tsci_interpolate::pchip_interpolate;
///
/// let values = pchip_interpolate(&[0.0, 1.0, 2.0], &[0.0, 1.0, 1.5], &[0.5], 0).unwrap();
/// assert!((values[0] - 0.5729166666666666).abs() < 1e-14);
/// ```
pub fn pchip_interpolate(
    x: &[f64],
    y: &[f64],
    query: &[f64],
    derivative: usize,
) -> Result<Vec<f64>, PiecewiseError> {
    let interpolator = PchipInterpolator::new(x, y)?;
    Ok(interpolator.derivative(derivative).eval(query))
}

/// Evaluates batched PCHIP data, returning row-major `[query, batch...]` values.
///
/// # Errors
///
/// Returns [`PiecewiseError`] when the knots, batch shape or sample lengths are invalid.
///
/// ```
/// use tsci_interpolate::pchip_interpolate_batched;
///
/// // The first curve is y=x and the second is y=2x.
/// let values = pchip_interpolate_batched(&[0.0, 1.0, 2.0], &[0.0, 0.0, 1.0, 2.0, 2.0, 4.0], &[0.5], &[2], 0).unwrap();
/// assert_eq!(values, vec![0.5, 1.0]);
/// ```
pub fn pchip_interpolate_batched(
    x: &[f64],
    y: &[f64],
    query: &[f64],
    batch_shape: &[usize],
    derivative: usize,
) -> Result<Vec<f64>, PiecewiseError> {
    let interpolator = PchipInterpolator::with_options(x, y, batch_shape, true)?;
    Ok(interpolator.derivative(derivative).eval(query))
}

fn pchip_tangents(x: &[f64], y: &[f64], batch: usize) -> Vec<f64> {
    let samples = x.len();
    let h: Vec<f64> = x.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let mut tangents = vec![0.0; samples * batch];
    for entry in 0..batch {
        let slopes: Vec<f64> = (0..samples - 1)
            .map(|i| (y[(i + 1) * batch + entry] - y[i * batch + entry]) / h[i])
            .collect();
        if samples == 2 {
            tangents[entry] = slopes[0];
            tangents[batch + entry] = slopes[0];
            continue;
        }
        tangents[entry] = endpoint_tangent(h[0], h[1], slopes[0], slopes[1]);
        tangents[(samples - 1) * batch + entry] = endpoint_tangent(
            h[samples - 2],
            h[samples - 3],
            slopes[samples - 2],
            slopes[samples - 3],
        );
        for i in 1..samples - 1 {
            let left = slopes[i - 1];
            let right = slopes[i];
            let tangent = if left.is_nan() || right.is_nan() {
                f64::NAN
            } else if left == 0.0 || right == 0.0 || (left > 0.0) != (right > 0.0) {
                0.0
            } else {
                interior_tangent(h[i - 1], h[i], left, right)
            };
            tangents[i * batch + entry] = tangent;
        }
    }
    tangents
}

fn interior_tangent(h0: f64, h1: f64, left: f64, right: f64) -> f64 {
    let w1 = 2.0 * h1 + h0;
    let w2 = h1 + 2.0 * h0;
    let tangent = (w1 + w2) / (w1 / left + w2 / right);
    if tangent != 0.0 && tangent.is_finite() {
        return tangent;
    }

    // Scale by the smaller same-sign slope. The reciprocal ratios have
    // magnitude at most one even when the slopes are subnormal.
    let width_scale = h0.max(h1);
    let (h0, h1) = (h0 / width_scale, h1 / width_scale);
    let w1 = 2.0 * h1 + h0;
    let w2 = h1 + 2.0 * h0;
    let scale = if left.abs() <= right.abs() {
        left
    } else {
        right
    };
    scale * ((w1 + w2) / (w1 * (scale / left) + w2 * (scale / right)))
}

fn endpoint_tangent(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    if m0.is_nan() || m1.is_nan() {
        return f64::NAN;
    }
    let mut derivative = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if !derivative.is_finite() {
        let scale = h0.max(h1);
        let (h0, h1) = (h0 / scale, h1 / scale);
        let blend = h0 / (h0 + h1);
        derivative = m0 + (blend * m0 - blend * m1);
    }
    if derivative == 0.0 || (derivative > 0.0) != (m0 > 0.0) {
        derivative = 0.0;
    } else if (m0 > 0.0) != (m1 > 0.0) && derivative.abs() > 3.0 * m0.abs() {
        derivative = 3.0 * m0;
    }
    derivative
}
