//! Analytic-gradient checks against forward differences.
//!
//! The scalar return convention and `all`/random-direction checks follow SciPy v1.16.3
//! (`b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/_optimize.py` (`check_grad`). The direction variant accepts a caller-provided
//! vector so a caller can reproduce SciPy's random-direction calculation without hidden RNG state.

use super::config::{FiniteDifferenceError, FunctionValue, StepSize};
use super::derivative::approx_fprime;
use crate::vector::Vector;

/// Direction used by [`check_grad`].
///
/// A caller-supplied vector makes SciPy's random-direction check reproducible without a random
/// number dependency. The vector need not be normalized.
///
/// # Examples
///
/// ```
/// use tsci_optimize::finite_diff::{CheckGradDirection, check_grad};
///
/// let err = check_grad(
///     |x| x[0] * x[0],
///     |x| vec![2.0 * x[0]],
///     &[1.0],
///     None,
///     CheckGradDirection::Vector(&[1.0]),
/// )?;
/// assert!(err < 1e-6);
/// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CheckGradDirection<'a> {
    /// Compare every gradient coordinate and return the Euclidean norm of the difference.
    All,
    /// Compare the directional derivative along this caller-provided vector.
    Vector(&'a [f64]),
}

/// Compares an analytic gradient or Jacobian with a forward-difference approximation.
///
/// `direction = All` returns the Euclidean norm of the full gradient difference, as SciPy's
/// default. For vector objectives, `gradient` returns the Jacobian flattened column-major.
/// `direction = Vector(v)` compares `grad(x) · v` with a finite difference along `v` and is
/// available for scalar objectives only.
///
/// # Errors
///
/// Returns [`FiniteDifferenceError::GradientDimensionMismatch`] when the analytic gradient or
/// flattened Jacobian has the wrong number of entries,
/// [`FiniteDifferenceError::DirectionDimensionMismatch`] when `v` has a different length,
/// [`FiniteDifferenceError::DirectionalCheckRequiresScalarObjective`] for vector objectives in
/// directional mode, or the step-related errors documented by [`approx_fprime`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::finite_diff::{check_grad, CheckGradDirection};
///
/// let error = check_grad(
///     |x| x[0] * x[0] + x[1] * x[1],
///     |x| vec![2.0 * x[0], 2.0 * x[1]],
///     &[1.0, -2.0],
///     None,
///     CheckGradDirection::All,
/// )?;
/// assert!(error < 1e-6);
/// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
/// ```
pub fn check_grad<F, G, O, R>(
    mut function: F,
    mut gradient: G,
    x: &[f64],
    epsilon: Option<f64>,
    direction: CheckGradDirection<'_>,
) -> Result<f64, FiniteDifferenceError>
where
    F: FnMut(&[f64]) -> O,
    G: FnMut(&[f64]) -> R,
    O: Into<FunctionValue<f64>>,
    R: Into<Vec<f64>>,
{
    let analytical = gradient(x).into();
    let epsilon = epsilon.unwrap_or(1.4901161193847656e-8);

    match direction {
        CheckGradDirection::All => {
            let numerical = approx_fprime(
                x,
                |point| function(point).into().into_vec(),
                Some(StepSize::Scalar(epsilon)),
            )?;
            let expected = numerical.as_column_major_slice().len();
            if analytical.len() != expected {
                return Err(FiniteDifferenceError::GradientDimensionMismatch {
                    expected,
                    gradient: analytical.len(),
                });
            }
            let mut error = analytical;
            for (value, estimate) in error.iter_mut().zip(numerical.as_column_major_slice()) {
                *value -= estimate;
            }
            Ok(error.norm(&mut ()))
        }
        CheckGradDirection::Vector(direction) => {
            if direction.len() != x.len() {
                return Err(FiniteDifferenceError::DirectionDimensionMismatch {
                    point: x.len(),
                    direction: direction.len(),
                });
            }
            for (index, value) in direction.iter().enumerate() {
                if !value.is_finite() {
                    return Err(FiniteDifferenceError::NonFiniteDirection { index });
                }
            }
            let direction = direction.to_vec();
            let mut along_line = |step: &[f64]| {
                let point: Vec<f64> = x
                    .iter()
                    .zip(&direction)
                    .map(|(&xi, &vi)| xi + step[0] * vi)
                    .collect();
                function(&point).into().into_vec()
            };
            let numerical =
                approx_fprime(&[0.0], &mut along_line, Some(StepSize::Scalar(epsilon)))?;
            if numerical.rows() != 1 {
                return Err(FiniteDifferenceError::DirectionalCheckRequiresScalarObjective);
            }
            if analytical.len() != x.len() {
                return Err(FiniteDifferenceError::GradientDimensionMismatch {
                    expected: x.len(),
                    gradient: analytical.len(),
                });
            }
            let analytical_directional = analytical.dot(&mut (), &direction);
            let numerical_directional = numerical.as_column_major_slice().first().copied().ok_or(
                FiniteDifferenceError::OutputDimensionMismatch {
                    expected: 1,
                    actual: 0,
                },
            )?;
            Ok((analytical_directional - numerical_directional).abs())
        }
    }
}
