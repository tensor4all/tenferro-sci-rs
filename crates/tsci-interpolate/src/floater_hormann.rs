//! Floater-Hormann interpolation.
//!
//! Derived from SciPy v1.16.3, commit
//! b9105ccc2237f57acb1060202cd77f6dd264fb34,
//! scipy/interpolate/_bary_rational.py, class FloaterHormannInterpolator.
//! The crate ships SciPy's BSD-3-Clause license text.

use crate::barycentric::BarycentricRational;
use crate::interpolation::{
    batch_len, check_rational_eval_storage, expected_value_len, filter_sort_dedupe,
    floater_hormann_weights, InterpolationError,
};
use crate::polynomial::precision::Precision;
use crate::Scalar;

/// Floater-Hormann rational interpolation with no real poles for real nodes.
///
/// Values use sample-major storage with trailing batch entries:
/// values[k * batch_len + b]. Evaluation returns query-major values:
/// result[q * batch_len + b]. An empty batch shape means scalar values.
///
/// Non-finite value rows are removed before sorting and exact-node
/// deduplication; duplicate nodes retain the first surviving input row. Nodes
/// themselves must be finite. Complex nodes are sorted by real part, then
/// imaginary part. Degree is checked after filtering, so it must be less than
/// the number of surviving unique nodes.
///
/// # Examples
///
/// ```
/// use tsci_interpolate::FloaterHormannInterpolator;
///
/// let r = FloaterHormannInterpolator::new(
///     vec![0.0, 1.0, 2.0, 3.0],
///     vec![0.0, 1.0, 4.0, 9.0],
///     &[],
/// )?;
/// let y = r.eval(&[0.5])?;
/// assert!((y[0] - 0.25).abs() < 1e-13);
/// # Ok::<(), tsci_interpolate::InterpolationError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct FloaterHormannInterpolator<T: Scalar> {
    rational: BarycentricRational<T>,
    degree: usize,
    batch_len: usize,
    /// Compensated evaluation when degree n - 1 makes this a polynomial.
    precision: Precision,
}

impl<T: Scalar> FloaterHormannInterpolator<T> {
    /// Build an interpolator using the SciPy default degree 3.
    ///
    /// # Errors
    ///
    /// Returns EmptyNodes if no value row survives filtering, NonFiniteNode
    /// for a non-finite point, ValueLengthMismatch
    /// for an incorrectly sized values slice, ShapeTooLarge for overflowing
    /// storage, InvalidDegree if 3 is not less than the surviving node count,
    /// UnrepresentableWeight if a weight cannot be represented, or Barycentric
    /// if the shared evaluator rejects the validated data.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::FloaterHormannInterpolator;
    ///
    /// let r = FloaterHormannInterpolator::new(
    ///     vec![0.0, 1.0, 2.0, 3.0],
    ///     vec![0.0, 1.0, 4.0, 9.0],
    ///     &[],
    /// )?;
    /// assert_eq!(r.degree(), 3);
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn new(
        points: Vec<T>,
        values: Vec<T>,
        batch_shape: &[usize],
    ) -> Result<Self, InterpolationError> {
        Self::with_degree(points, values, 3, batch_shape)
    }

    /// Build an interpolator with an explicit Floater-Hormann degree.
    ///
    /// # Errors
    ///
    /// Returns EmptyNodes if no value row survives filtering, NonFiniteNode for
    /// a non-finite point, ValueLengthMismatch for an incorrectly sized values
    /// slice, ShapeTooLarge for an overflowing shape, InvalidDegree unless the
    /// degree is smaller than the surviving node count, UnrepresentableWeight
    /// when a weight is not representable, or Barycentric if the shared evaluator
    /// rejects the validated data.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::FloaterHormannInterpolator;
    ///
    /// let r = FloaterHormannInterpolator::with_degree(
    ///     vec![0.0, 1.0, 2.0],
    ///     vec![0.0, 1.0, 2.0],
    ///     1,
    ///     &[],
    /// )?;
    /// assert_eq!(r.degree(), 1);
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn with_degree(
        points: Vec<T>,
        values: Vec<T>,
        degree: usize,
        batch_shape: &[usize],
    ) -> Result<Self, InterpolationError> {
        let trailing = batch_len(batch_shape)?;
        expected_value_len(points.len(), trailing, batch_shape)?;
        let (points, values) = filter_sort_dedupe(&points, &values, trailing, batch_shape)?;
        if degree >= points.len() {
            return Err(InterpolationError::InvalidDegree {
                degree,
                nodes: points.len(),
            });
        }
        let weights = floater_hormann_weights(&points, degree)?;
        let rational = BarycentricRational::new(points, values, weights, batch_shape)?;
        let precision = if degree + 1 == rational.support_points().len() {
            Precision::new(rational.support_points(), rational.weights())
        } else {
            Precision::none()
        };
        Ok(Self {
            rational,
            degree,
            batch_len: trailing,
            precision,
        })
    }

    /// Sorted, finite, unique interpolation nodes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::FloaterHormannInterpolator;
    ///
    /// let r = FloaterHormannInterpolator::with_degree(
    ///     vec![1.0, 0.0], vec![1.0, 0.0], 1, &[]
    /// )?;
    /// assert_eq!(r.points(), &[0.0, 1.0]);
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn points(&self) -> &[T] {
        self.rational.support_points()
    }

    /// Kept sample values in sample-major, trailing-batch order.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::FloaterHormannInterpolator;
    ///
    /// let r = FloaterHormannInterpolator::with_degree(
    ///     vec![1.0, 0.0], vec![1.0, 0.0], 1, &[]
    /// )?;
    /// assert_eq!(r.values(), &[0.0, 1.0]);
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn values(&self) -> &[T] {
        self.rational.support_values()
    }

    /// Floater-Hormann barycentric weights, normalized to maximum magnitude one.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::FloaterHormannInterpolator;
    ///
    /// let r = FloaterHormannInterpolator::<f64>::with_degree(
    ///     vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0], 1, &[]
    /// )?;
    /// for (&weight, expected) in r.weights().iter().zip([0.5, -1.0, 0.5]) {
    ///     assert!((weight / r.weights()[1] + expected).abs() < 1e-14);
    /// }
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn weights(&self) -> &[T] {
        self.rational.weights()
    }

    /// The degree used to form the Floater-Hormann weights.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::FloaterHormannInterpolator;
    ///
    /// let r = FloaterHormannInterpolator::with_degree(
    ///     vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0], 1, &[]
    /// )?;
    /// assert_eq!(r.degree(), 1);
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Trailing batch shape of the values; empty for a scalar-valued interpolant.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::FloaterHormannInterpolator;
    ///
    /// let r = FloaterHormannInterpolator::with_degree(
    ///     vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0], 1, &[]
    /// )?;
    /// assert!(r.batch_shape().is_empty());
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn batch_shape(&self) -> &[usize] {
        self.rational.batch_shape()
    }

    /// Evaluate at query points, returning query-major values. Distant real
    /// extrapolation on real nodes combines adjacent polynomial windows. With
    /// degree n - 1 the interpolant is the polynomial, evaluated as
    /// BarycentricInterpolator::eval evaluates it.
    ///
    /// # Errors
    ///
    /// Returns ShapeTooLarge if query storage or the shared Cauchy-matrix
    /// storage exceeds usize.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::FloaterHormannInterpolator;
    ///
    /// let r = FloaterHormannInterpolator::with_degree(
    ///     vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0], 1, &[]
    /// )?;
    /// let y = r.eval(&[0.5, 1.5])?;
    /// assert!((y[0] - 0.5).abs() < 1e-13 && (y[1] - 1.5).abs() < 1e-13);
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn eval(&self, queries: &[T]) -> Result<Vec<T>, InterpolationError> {
        check_rational_eval_storage(
            self.points().len(),
            queries.len(),
            self.batch_len,
            self.rational.batch_shape(),
        )?;
        let values = self.rational.support_values();
        let compensated =
            self.precision
                .evaluate(self.points(), values, self.batch_len, queries, 0, 1);
        if let Some((output, true)) = compensated {
            return Ok(output);
        }
        let mut output = self.rational.eval_interpolant(queries, values);
        crate::extrapolation::floater_hormann(
            self.points(),
            values,
            self.batch_len,
            self.degree,
            queries,
            &mut output,
        );
        if let Some((mut compensated, _)) = compensated {
            for (value, regular) in compensated.iter_mut().zip(output) {
                if value.is_nan() {
                    *value = regular;
                }
            }
            return Ok(compensated);
        }
        Ok(output)
    }
}
