//! Polynomial barycentric interpolation.
//!
//! Derived from SciPy v1.16.3, commit
//! b9105ccc2237f57acb1060202cd77f6dd264fb34,
//! scipy/interpolate/_polyint.py, class BarycentricInterpolator and function
//! barycentric_interpolate. The crate ships SciPy's BSD-3-Clause license text.

use crate::barycentric::BarycentricRational;
use crate::interpolation::{
    batch_len, check_rational_eval_storage, check_values, expected_value_len, normalize_weights,
    output_len, polynomial_weights, validate_distinct_nodes, InterpolationError,
};
use crate::Scalar;

pub(crate) mod precision;
use precision::Precision;

/// Polynomial interpolation in the second barycentric form.
///
/// Values use sample-major storage with trailing batch entries:
/// values[k * batch_len + b]. Evaluation returns query-major values:
/// result[q * batch_len + b]. An empty batch shape means scalar values.
/// Nodes are finite and distinct; values may be set after construction.
///
/// # Examples
///
/// ```
/// use tsci_interpolate::BarycentricInterpolator;
///
/// let p = BarycentricInterpolator::new(vec![0.0, 1.0, 2.0], Some(vec![0.0, 1.0, 4.0]), &[])?;
/// let y = p.eval(&[0.5])?;
/// assert!((y[0] - 0.25).abs() < 1e-13);
/// # Ok::<(), tsci_interpolate::InterpolationError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct BarycentricInterpolator<T: Scalar> {
    rational: BarycentricRational<T>,
    batch_shape: Vec<usize>,
    batch_len: usize,
    has_values: bool,
    precision: Precision,
}

impl<T: Scalar> BarycentricInterpolator<T> {
    /// Build an interpolator and compute weights from its nodes.
    ///
    /// Pass None to set values later with set_yi. Polynomial weights are
    /// normalized by a common scale; if their relative magnitudes cannot all be
    /// represented, construction returns UnrepresentableWeight.
    ///
    /// # Errors
    ///
    /// Returns EmptyNodes for no nodes, NonFiniteNode or DuplicateNode for
    /// invalid nodes, ValueLengthMismatch for incorrectly sized values,
    /// ShapeTooLarge for overflowing storage, UnrepresentableWeight if a weight
    /// underflows after normalization, or Barycentric if the shared evaluator
    /// rejects the validated data.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::BarycentricInterpolator;
    ///
    /// let mut p = BarycentricInterpolator::<f64>::new(vec![0.0, 1.0, 2.0], None, &[])?;
    /// p.set_yi(Some(&[0.0, 1.0, 4.0]))?;
    /// let y = p.eval(&[0.5])?;
    /// assert!((y[0] - 0.25).abs() < 1e-13);
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn new(
        points: Vec<T>,
        values: Option<Vec<T>>,
        batch_shape: &[usize],
    ) -> Result<Self, InterpolationError> {
        validate_distinct_nodes(&points)?;
        let trailing = batch_len(batch_shape)?;
        let expected = expected_value_len(points.len(), trailing, batch_shape)?;
        if let Some(values) = values.as_ref() {
            check_values(points.len(), values, trailing, batch_shape)?;
        }
        let weights = polynomial_weights(&points)?;
        Self::from_validated(points, values, weights, batch_shape, trailing, expected)
    }

    /// Build an interpolator with caller-supplied barycentric weights.
    ///
    /// Supply the polynomial barycentric weights corresponding to these nodes.
    /// Weights are finite, nonzero, and normalized by their largest magnitude;
    /// they are defined up to a common nonzero factor.
    ///
    /// # Errors
    ///
    /// Returns EmptyNodes, NonFiniteNode, or DuplicateNode for invalid nodes;
    /// ValueLengthMismatch for incorrectly sized values; WeightLengthMismatch
    /// or InvalidWeight for invalid supplied weights; ShapeTooLarge for
    /// overflowing storage; UnrepresentableWeight if normalization loses a
    /// nonzero entry; or Barycentric if construction of the shared evaluator
    /// fails after validation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::BarycentricInterpolator;
    ///
    /// let p = BarycentricInterpolator::with_weights(
    ///     vec![0.0, 1.0, 2.0],
    ///     Some(vec![0.0, 1.0, 4.0]),
    ///     vec![0.5, -1.0, 0.5],
    ///     &[],
    /// )?;
    /// let y = p.eval(&[0.5])?;
    /// assert!((y[0] - 0.25).abs() < 1e-13);
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn with_weights(
        points: Vec<T>,
        values: Option<Vec<T>>,
        weights: Vec<T>,
        batch_shape: &[usize],
    ) -> Result<Self, InterpolationError> {
        validate_distinct_nodes(&points)?;
        let trailing = batch_len(batch_shape)?;
        let expected = expected_value_len(points.len(), trailing, batch_shape)?;
        if let Some(values) = values.as_ref() {
            check_values(points.len(), values, trailing, batch_shape)?;
        }
        let weights = normalize_weights(&weights, points.len())?;
        Self::from_validated(points, values, weights, batch_shape, trailing, expected)
    }

    fn from_validated(
        points: Vec<T>,
        values: Option<Vec<T>>,
        weights: Vec<T>,
        batch_shape: &[usize],
        batch_len: usize,
        expected: usize,
    ) -> Result<Self, InterpolationError> {
        let has_values = values.is_some();
        let stored_values = values.unwrap_or_else(|| vec![T::zero(); expected]);
        let rational = BarycentricRational::new(points, stored_values, weights, batch_shape)?;
        let precision = Precision::new(rational.support_points(), rational.weights());
        Ok(Self {
            rational,
            batch_shape: batch_shape.to_vec(),
            batch_len,
            has_values,
            precision,
        })
    }

    /// The finite, distinct interpolation nodes in their supplied order.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::BarycentricInterpolator;
    ///
    /// let p = BarycentricInterpolator::new(vec![0.0, 1.0], Some(vec![0.0, 1.0]), &[])?;
    /// assert_eq!(p.points(), &[0.0, 1.0]);
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn points(&self) -> &[T] {
        self.rational.support_points()
    }

    /// Values in sample-major, trailing-batch order, or None before set_yi.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::BarycentricInterpolator;
    ///
    /// let p = BarycentricInterpolator::new(vec![0.0, 1.0], Some(vec![0.0, 1.0]), &[])?;
    /// assert_eq!(p.values(), Some(&[0.0, 1.0][..]));
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn values(&self) -> Option<&[T]> {
        self.has_values.then(|| self.rational.support_values())
    }

    /// Barycentric weights, normalized by a common scale.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::BarycentricInterpolator;
    ///
    /// let p = BarycentricInterpolator::<f64>::new(vec![0.0, 1.0, 2.0], None, &[])?;
    /// for (&weight, expected) in p.weights().iter().zip([0.5, -1.0, 0.5]) {
    ///     assert!((weight / p.weights()[1] + expected).abs() < 1e-14);
    /// }
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn weights(&self) -> &[T] {
        self.rational.weights()
    }

    /// Trailing batch shape; empty for a scalar-valued polynomial.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::BarycentricInterpolator;
    ///
    /// let p = BarycentricInterpolator::new(vec![0.0, 1.0], Some(vec![0.0, 1.0]), &[])?;
    /// assert!(p.batch_shape().is_empty());
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    /// Replace or clear the sample values without recomputing the weights.
    ///
    /// The update is atomic: a wrong-sized slice leaves the previous values
    /// untouched. Passing None clears the values; evaluation then returns
    /// ValuesUnset.
    ///
    /// # Errors
    ///
    /// Returns ValueLengthMismatch if the supplied slice is not
    /// points.len() * batch_len entries, or ShapeTooLarge if that length
    /// overflows usize.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::BarycentricInterpolator;
    ///
    /// let mut p = BarycentricInterpolator::<f64>::new(vec![0.0, 1.0], None, &[])?;
    /// p.set_yi(Some(&[0.0, 1.0]))?;
    /// let y = p.eval(&[0.5])?;
    /// assert!((y[0] - 0.5).abs() < 1e-13);
    /// p.set_yi(None)?;
    /// assert!(p.values().is_none());
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn set_yi(&mut self, values: Option<&[T]>) -> Result<(), InterpolationError> {
        let expected = expected_value_len(self.points().len(), self.batch_len, &self.batch_shape)?;
        let stored_values = match values {
            Some(values) => {
                check_values(
                    self.points().len(),
                    values,
                    self.batch_len,
                    &self.batch_shape,
                )?;
                values.to_vec()
            }
            None => vec![T::zero(); expected],
        };
        self.rational.set_support_values(stored_values);
        self.has_values = values.is_some();
        self.precision.invalidate();
        Ok(())
    }

    /// Append nodes and, when values are set, one trailing-batch value row for
    /// every appended node.
    ///
    /// The new weights are recomputed from all nodes. This avoids the sign error
    /// in SciPy 1.16.3's incremental update and makes the operation atomic: any
    /// invalid node, value shape, or unrepresentable weight leaves the prior
    /// interpolator unchanged.
    ///
    /// # Errors
    ///
    /// Returns NonFiniteNode or DuplicateNode for invalid nodes,
    /// MissingAddedValues when current values exist but no new values are passed,
    /// UnexpectedAddedValues when no current values exist but values are passed,
    /// ValueLengthMismatch for a wrongly sized new value slice, ShapeTooLarge
    /// for overflowing storage, UnrepresentableWeight if a recomputed weight
    /// cannot be represented, or Barycentric if the validated replacement state
    /// cannot be stored.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::BarycentricInterpolator;
    ///
    /// let mut p = BarycentricInterpolator::new(vec![0.0, 1.0], Some(vec![0.0, 1.0]), &[])?;
    /// p.add_xi(&[2.0], Some(&[4.0]))?;
    /// let y = p.eval(&[0.5])?;
    /// assert!((y[0] - 0.25).abs() < 1e-13);
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn add_xi(&mut self, points: &[T], values: Option<&[T]>) -> Result<(), InterpolationError> {
        let total = self
            .points()
            .len()
            .checked_add(points.len())
            .ok_or_else(|| InterpolationError::ShapeTooLarge(self.batch_shape.clone()))?;
        let mut new_points = Vec::with_capacity(total);
        new_points.extend_from_slice(self.points());
        new_points.extend_from_slice(points);
        validate_distinct_nodes(&new_points)?;

        let new_values = match (self.has_values, values) {
            (true, Some(values)) => {
                check_values(points.len(), values, self.batch_len, &self.batch_shape)?;
                let expected = expected_value_len(total, self.batch_len, &self.batch_shape)?;
                let mut all_values = Vec::with_capacity(expected);
                all_values.extend_from_slice(self.rational.support_values());
                all_values.extend_from_slice(values);
                all_values
            }
            (true, None) => return Err(InterpolationError::MissingAddedValues),
            (false, Some(_)) => return Err(InterpolationError::UnexpectedAddedValues),
            (false, None) => {
                let expected = expected_value_len(total, self.batch_len, &self.batch_shape)?;
                vec![T::zero(); expected]
            }
        };

        let new_weights = polynomial_weights(&new_points)?;
        let new_rational =
            BarycentricRational::new(new_points, new_values, new_weights, &self.batch_shape)?;
        self.precision = Precision::new(new_rational.support_points(), new_rational.weights());
        self.rational = new_rational;
        Ok(())
    }

    fn eval_values(&self, queries: &[T], values: &[T]) -> Vec<T> {
        let mut output = self.rational.eval_interpolant(queries, values);
        crate::extrapolation::polynomial(
            self.points(),
            values,
            self.batch_len,
            queries,
            &mut output,
        );
        output
    }

    #[inline]
    fn with_precision(
        &self,
        queries: &[T],
        first: usize,
        count: usize,
        regular: impl FnOnce() -> Result<Vec<T>, InterpolationError>,
    ) -> Result<Vec<T>, InterpolationError> {
        let Some((mut output, complete)) = self.precision.evaluate(
            self.points(),
            self.rational.support_values(),
            self.batch_len,
            queries,
            first,
            count,
        ) else {
            return regular();
        };
        if !complete {
            for (value, ordinary) in output.iter_mut().zip(regular()?) {
                if value.is_nan() {
                    *value = ordinary;
                }
            }
        }
        Ok(output)
    }

    /// Evaluate the polynomial at query points. Real nodes use compensated
    /// Newton evaluation at finite real queries outside the node hull, where
    /// the barycentric denominator cancels, and at every finite real query
    /// when their weights are widely unequal. Other distant extrapolation
    /// uses Newton divided differences. For real nodes, queries at real-axis
    /// infinity use the sign and degree of each polynomial component.
    ///
    /// # Errors
    ///
    /// Returns ValuesUnset before set_yi or ShapeTooLarge for overflowing
    /// query or Cauchy-matrix storage.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::BarycentricInterpolator;
    ///
    /// let p = BarycentricInterpolator::new(vec![0.0, 1.0, 2.0], Some(vec![0.0, 1.0, 4.0]), &[])?;
    /// let y = p.eval(&[-1.0, 0.5, 3.0])?;
    /// assert!(y.iter().zip([1.0, 0.25, 9.0]).all(|(a, b)| (*a - b).abs() < 1e-13));
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn eval(&self, queries: &[T]) -> Result<Vec<T>, InterpolationError> {
        self.require_values()?;
        check_rational_eval_storage(
            self.points().len(),
            queries.len(),
            self.batch_len,
            &self.batch_shape,
        )?;
        self.with_precision(queries, 0, 1, || {
            Ok(self.eval_values(queries, self.rational.support_values()))
        })
    }

    /// Evaluate the derivative of the requested order; order zero is the
    /// polynomial itself. Derivatives are evaluated at nodes and away from nodes
    /// by repeatedly applying the polynomial differentiation matrix. Where
    /// eval uses the compensated Newton form, its derivative is used instead.
    ///
    /// # Errors
    ///
    /// Returns ValuesUnset before set_yi, ShapeTooLarge for overflowing output,
    /// matrix, or Cauchy storage, UnrepresentableDerivativeMatrix if a
    /// differentiation coefficient is not representable.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::BarycentricInterpolator;
    ///
    /// let p = BarycentricInterpolator::new(vec![0.0, 1.0, 2.0], Some(vec![0.0, 1.0, 4.0]), &[])?;
    /// let d1 = p.derivative(&[0.5], 1)?;
    /// let d2 = p.derivative(&[0.5], 2)?;
    /// assert!((d1[0] - 1.0).abs() < 1e-13);
    /// assert!((d2[0] - 2.0).abs() < 1e-13);
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn derivative(&self, queries: &[T], order: usize) -> Result<Vec<T>, InterpolationError> {
        self.require_values()?;
        check_rational_eval_storage(
            self.points().len(),
            queries.len(),
            self.batch_len,
            &self.batch_shape,
        )?;
        if order == 0 {
            return self.with_precision(queries, 0, 1, || {
                Ok(self.eval_values(queries, self.rational.support_values()))
            });
        }
        let output = output_len(queries.len(), self.batch_len, &self.batch_shape)?;
        if order >= self.points().len() || output == 0 {
            return Ok(vec![T::zero(); output]);
        }

        self.with_precision(queries, order, 1, || {
            check_matrix_storage(self.points().len(), &self.batch_shape)?;
            let matrix = differentiation_matrix(self.points(), self.weights())?;
            let mut values = self.rational.support_values().to_vec();
            for _ in 0..order {
                values = <T as crate::scalar::sealed::Sealed>::matmul(
                    &values,
                    self.batch_len,
                    self.points().len(),
                    &matrix,
                    self.points().len(),
                );
            }
            Ok(self.eval_values(queries, &values))
        })
    }

    /// Evaluate derivatives from order zero through count minus one, in
    /// derivative-major, query-major, trailing-batch order.
    ///
    /// # Errors
    ///
    /// Returns ValuesUnset before set_yi, ShapeTooLarge for an overflowing
    /// output or matrix, UnrepresentableDerivativeMatrix if a differentiation
    /// coefficient is not representable.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_interpolate::BarycentricInterpolator;
    ///
    /// let p = BarycentricInterpolator::new(vec![0.0, 1.0, 2.0], Some(vec![0.0, 1.0, 4.0]), &[])?;
    /// let d = p.derivatives(&[0.5], 4)?;
    /// assert!(d.iter().zip([0.25, 1.0, 2.0, 0.0]).all(|(a, b)| (*a - b).abs() < 1e-13));
    /// # Ok::<(), tsci_interpolate::InterpolationError>(())
    /// ```
    pub fn derivatives(&self, queries: &[T], count: usize) -> Result<Vec<T>, InterpolationError> {
        self.require_values()?;
        let one_order = output_len(queries.len(), self.batch_len, &self.batch_shape)?;
        let total = count
            .checked_mul(one_order)
            .ok_or_else(|| InterpolationError::ShapeTooLarge(self.batch_shape.clone()))?;
        check_rational_eval_storage(
            self.points().len(),
            queries.len(),
            self.batch_len,
            &self.batch_shape,
        )?;
        if count == 0 || one_order == 0 {
            return Ok(Vec::with_capacity(total));
        }

        self.with_precision(queries, 0, count, || {
            self.regular_derivatives(queries, count, total, one_order)
        })
    }

    fn regular_derivatives(
        &self,
        queries: &[T],
        count: usize,
        total: usize,
        one_order: usize,
    ) -> Result<Vec<T>, InterpolationError> {
        let n = self.points().len();
        let mut values = self.rational.support_values().to_vec();
        let matrix = if count > 1 && count.min(n) > 1 {
            check_matrix_storage(n, &self.batch_shape)?;
            Some(differentiation_matrix(self.points(), self.weights())?)
        } else {
            None
        };
        let mut result = Vec::with_capacity(total);
        for order in 0..count {
            if order >= n {
                result.resize(result.len() + one_order, T::zero());
            } else {
                result.extend(self.eval_values(queries, &values));
                if order + 1 < count
                    && order + 1 < n
                    && let Some(matrix) = &matrix
                {
                    values = <T as crate::scalar::sealed::Sealed>::matmul(
                        &values,
                        self.batch_len,
                        n,
                        &matrix[..],
                        n,
                    );
                }
            }
        }
        Ok(result)
    }

    fn require_values(&self) -> Result<(), InterpolationError> {
        if self.has_values {
            Ok(())
        } else {
            Err(InterpolationError::ValuesUnset)
        }
    }
}

fn check_matrix_storage(nodes: usize, batch_shape: &[usize]) -> Result<(), InterpolationError> {
    nodes
        .checked_mul(nodes)
        .ok_or_else(|| InterpolationError::ShapeTooLarge(batch_shape.to_vec()))?;
    Ok(())
}

fn differentiation_matrix<T: Scalar>(
    points: &[T],
    weights: &[T],
) -> Result<Vec<T>, InterpolationError> {
    let n = points.len();
    let mut matrix = vec![T::zero(); n * n];
    for column in 0..n {
        for row in 0..n {
            if row == column {
                continue;
            }
            let difference = points[row] - points[column];
            let ratio = weights[column].fdiv(weights[row]);
            let mut value = ratio.fdiv(difference);
            if !value.is_finite() || (value == T::zero() && !difference.is_finite()) {
                value = scaled_differentiation_entry(
                    points[row],
                    points[column],
                    weights[row],
                    weights[column],
                    difference,
                    ratio,
                );
            }
            if !value.is_finite() {
                return Err(InterpolationError::UnrepresentableDerivativeMatrix { row, column });
            }
            // Store the transpose of D in column-major order. Sample-major
            // values are already column-major V^T, so each derivative is
            // V^T D^T and keeps the same node-major flat layout.
            matrix[column + row * n] = value;
        }
    }

    // The diagonal is minus each off-diagonal row sum. For stored D^T, compute
    // the column sums with a colmat matrix product.
    let ones = vec![T::from_real(1.0); n];
    let row_sums = <T as crate::scalar::sealed::Sealed>::matmul(&ones, 1, n, &matrix, n);
    for row in 0..n {
        let diagonal = -row_sums[row];
        if !diagonal.is_finite() {
            return Err(InterpolationError::UnrepresentableDerivativeMatrix { row, column: row });
        }
        matrix[row + row * n] = diagonal;
    }
    Ok(matrix)
}

#[cold]
#[inline(never)]
fn scaled_differentiation_entry<T: Scalar>(
    x: T,
    y: T,
    row_weight: T,
    column_weight: T,
    mut difference: T,
    mut ratio: T,
) -> T {
    let scale = if difference.is_finite() {
        1.0
    } else {
        let half = T::from_real(if T::IS_COMPLEX { 0.25 } else { 0.5 });
        difference = x * half - y * half;
        half.re()
    };
    if !ratio.is_finite() {
        // Shift a power of two from the interval width into the small
        // row weight so the intermediate quotient fits before division.
        let shift = T::from_real(crate::scalar::power_of_two(512));
        ratio = column_weight.fdiv(row_weight * shift);
        difference = difference * T::from_real(crate::scalar::power_of_two(-512));
    }
    (ratio * T::from_real(scale)).fdiv(difference)
}

/// Interpolate values or one requested derivative using computed polynomial
/// barycentric weights.
///
/// The derivative order is zero for values, one for the first derivative, and
/// so on. Values use sample-major storage with trailing batch entries, as in
/// BarycentricInterpolator.
///
/// # Errors
///
/// Returns EmptyNodes, NonFiniteNode, DuplicateNode, ValueLengthMismatch,
/// ShapeTooLarge, UnrepresentableWeight, ValuesUnset, or
/// UnrepresentableDerivativeMatrix under the corresponding conditions
/// documented by BarycentricInterpolator.
///
/// # Examples
///
/// ```
/// use tsci_interpolate::barycentric_interpolate;
///
/// let y = barycentric_interpolate(&[0.0, 1.0, 2.0], &[0.0, 1.0, 4.0], &[0.5], 0, &[])?;
/// let dy = barycentric_interpolate(&[0.0, 1.0, 2.0], &[0.0, 1.0, 4.0], &[0.5], 1, &[])?;
/// assert!((y[0] - 0.25).abs() < 1e-13);
/// assert!((dy[0] - 1.0).abs() < 1e-13);
/// # Ok::<(), tsci_interpolate::InterpolationError>(())
/// ```
pub fn barycentric_interpolate<T: Scalar>(
    points: &[T],
    values: &[T],
    queries: &[T],
    derivative_order: usize,
    batch_shape: &[usize],
) -> Result<Vec<T>, InterpolationError> {
    let interpolator =
        BarycentricInterpolator::new(points.to_vec(), Some(values.to_vec()), batch_shape)?;
    interpolator.derivative(queries, derivative_order)
}
