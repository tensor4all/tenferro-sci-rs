//! Options, validated bounds, and result types for finite differences.

use num_complex::Complex64;

/// A finite-difference method, following SciPy 1.16.3's `_numdiff.approx_derivative`.
///
/// # Examples
///
/// ```
/// use tsci_optimize::finite_diff::{DiffOptions, DifferenceMethod};
///
/// let options = DiffOptions::new(DifferenceMethod::TwoPoint);
/// let jac = tsci_optimize::finite_diff::approx_derivative(
///     &[2.0],
///     |x: &[f64]| x[0] * x[0],
///     &options,
/// )?;
/// assert!((jac.get(0, 0).unwrap() - 4.0).abs() < 1e-5);
/// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DifferenceMethod {
    /// First-order forward or backward difference.
    TwoPoint,
    /// Second-order central or one-sided difference.
    #[default]
    ThreePoint,
    /// Complex-step difference for analytic functions accepting complex inputs.
    ComplexStep,
}

/// A scalar step shared by all variables, or one step per variable.
///
/// # Examples
///
/// ```
/// use tsci_optimize::finite_diff::StepSize;
///
/// let shared = StepSize::Scalar(1e-6);
/// let per_coordinate = StepSize::PerCoordinate(&[1e-6, -2e-6]);
/// assert!(matches!(shared, StepSize::Scalar(_)));
/// assert!(matches!(per_coordinate, StepSize::PerCoordinate(_)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepSize<'a> {
    /// Use the same signed step in every coordinate.
    Scalar(f64),
    /// Use one signed step per coordinate.
    PerCoordinate(&'a [f64]),
}

/// Coordinatewise box bounds for `approx_derivative`.
///
/// Infinite endpoints are allowed. The number of endpoints must agree, and each lower endpoint
/// must not exceed its upper endpoint.
///
/// # Examples
///
/// ```
/// use tsci_optimize::finite_diff::Bounds;
///
/// let bounds = Bounds::new(vec![0.0, f64::NEG_INFINITY], vec![1.0, 2.0])?;
/// let options = tsci_optimize::finite_diff::DiffOptions::default().with_bounds(&bounds);
/// let jac = tsci_optimize::finite_diff::approx_derivative(
///     &[0.5, 0.0],
///     |x: &[f64]| x[0] + x[1],
///     &options,
/// )?;
/// assert_eq!((jac.rows(), jac.columns()), (1, 2));
/// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Bounds {
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl Bounds {
    /// Creates validated coordinatewise bounds.
    ///
    /// # Errors
    ///
    /// Returns [`FiniteDifferenceError::BoundsLengthMismatch`] when the vectors have different
    /// lengths, [`FiniteDifferenceError::NaNBound`] for a NaN endpoint, or
    /// [`FiniteDifferenceError::LowerExceedsUpper`] when a lower endpoint exceeds its upper one.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::finite_diff::{Bounds, FiniteDifferenceError};
    ///
    /// assert_eq!(
    ///     Bounds::new(vec![1.0], vec![0.0]),
    ///     Err(FiniteDifferenceError::LowerExceedsUpper { index: 0 }),
    /// );
    /// ```
    pub fn new(lower: Vec<f64>, upper: Vec<f64>) -> Result<Self, FiniteDifferenceError> {
        if lower.len() != upper.len() {
            return Err(FiniteDifferenceError::BoundsLengthMismatch {
                lower: lower.len(),
                upper: upper.len(),
            });
        }
        for (index, (&lo, &hi)) in lower.iter().zip(&upper).enumerate() {
            if lo.is_nan() || hi.is_nan() {
                return Err(FiniteDifferenceError::NaNBound { index });
            }
            if lo > hi {
                return Err(FiniteDifferenceError::LowerExceedsUpper { index });
            }
        }
        Ok(Self { lower, upper })
    }

    /// Creates an unbounded interval in each of `dimension` coordinates.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::finite_diff::{Bounds, DiffOptions, DifferenceMethod};
    ///
    /// let bounds = Bounds::unbounded(2);
    /// let jac = tsci_optimize::finite_diff::approx_derivative(
    ///     &[1.0, 2.0],
    ///     |x: &[f64]| x[0] + x[1],
    ///     &DiffOptions::new(DifferenceMethod::TwoPoint).with_bounds(&bounds),
    /// )?;
    /// assert_eq!(jac.columns(), 2);
    /// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
    /// ```
    pub fn unbounded(dimension: usize) -> Self {
        Self {
            lower: vec![f64::NEG_INFINITY; dimension],
            upper: vec![f64::INFINITY; dimension],
        }
    }

    pub(crate) fn lower(&self) -> &[f64] {
        &self.lower
    }

    pub(crate) fn upper(&self) -> &[f64] {
        &self.upper
    }
}

/// A finite-difference configuration.
///
/// By default the method is three-point with SciPy's automatically selected relative step.
/// Supplying an absolute step takes precedence over a relative step.
///
/// # Examples
///
/// ```
/// use tsci_optimize::finite_diff::{approx_derivative, DiffOptions, DifferenceMethod, StepSize};
///
/// let options = DiffOptions::new(DifferenceMethod::TwoPoint)
///     .with_relative_step(StepSize::Scalar(1e-6));
/// let jac = approx_derivative(&[2.0], |x: &[f64]| x[0] * x[0], &options)?;
/// assert!((jac.get(0, 0).unwrap() - 4.0).abs() < 1e-5);
/// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct DiffOptions<'a> {
    method: DifferenceMethod,
    relative_step: Option<StepSize<'a>>,
    absolute_step: Option<StepSize<'a>>,
    bounds: Option<&'a Bounds>,
}

impl<'a> DiffOptions<'a> {
    /// Selects a finite-difference method.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::finite_diff::{DiffOptions, DifferenceMethod};
    ///
    /// let options = DiffOptions::new(DifferenceMethod::ThreePoint);
    /// let jac = tsci_optimize::finite_diff::approx_derivative(
    ///     &[1.0],
    ///     |x: &[f64]| x[0] * x[0],
    ///     &options,
    /// )?;
    /// assert!((jac.get(0, 0).unwrap() - 2.0).abs() < 1e-6);
    /// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
    /// ```
    pub fn new(method: DifferenceMethod) -> Self {
        Self {
            method,
            ..Self::default()
        }
    }

    /// Uses an explicit relative step. It follows SciPy's signed rule for two-point differences;
    /// the sign is ignored for three-point differences.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::finite_diff::{DiffOptions, DifferenceMethod, StepSize};
    ///
    /// let options = DiffOptions::new(DifferenceMethod::TwoPoint)
    ///     .with_relative_step(StepSize::PerCoordinate(&[1e-6, 2e-6]));
    /// let jac = tsci_optimize::finite_diff::approx_derivative(
    ///     &[1.0, -2.0],
    ///     |x: &[f64]| x[0] + x[1],
    ///     &options,
    /// )?;
    /// assert_eq!(jac.columns(), 2);
    /// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
    /// ```
    pub fn with_relative_step(mut self, relative_step: StepSize<'a>) -> Self {
        self.relative_step = Some(relative_step);
        self
    }

    /// Uses an explicit absolute step, taking precedence over a relative step.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::finite_diff::{DiffOptions, DifferenceMethod, StepSize};
    ///
    /// let options = DiffOptions::new(DifferenceMethod::TwoPoint)
    ///     .with_absolute_step(StepSize::Scalar(1e-6));
    /// let jac = tsci_optimize::finite_diff::approx_derivative(
    ///     &[1.0],
    ///     |x: &[f64]| x[0] * x[0],
    ///     &options,
    /// )?;
    /// assert!((jac.get(0, 0).unwrap() - 2.0).abs() < 1e-5);
    /// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
    /// ```
    pub fn with_absolute_step(mut self, absolute_step: StepSize<'a>) -> Self {
        self.absolute_step = Some(absolute_step);
        self
    }

    /// Restricts real function evaluation points to `bounds`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::finite_diff::{Bounds, DiffOptions, DifferenceMethod};
    ///
    /// let bounds = Bounds::new(vec![0.0], vec![1.0])?;
    /// let options = DiffOptions::new(DifferenceMethod::ThreePoint).with_bounds(&bounds);
    /// let jac = tsci_optimize::finite_diff::approx_derivative(
    ///     &[0.0],
    ///     |x: &[f64]| x[0] * x[0],
    ///     &options,
    /// )?;
    /// assert!((jac.get(0, 0).unwrap()).abs() < 1e-6);
    /// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
    /// ```
    pub fn with_bounds(mut self, bounds: &'a Bounds) -> Self {
        self.bounds = Some(bounds);
        self
    }

    pub(crate) fn method(&self) -> DifferenceMethod {
        self.method
    }

    pub(crate) fn relative_step(&self) -> Option<StepSize<'a>> {
        self.relative_step
    }

    pub(crate) fn absolute_step(&self) -> Option<StepSize<'a>> {
        self.absolute_step
    }

    pub(crate) fn bounds(&self) -> Option<&'a Bounds> {
        self.bounds
    }
}

/// The real Jacobian matrix stored column-major.
///
/// Entry `(row, column)` is stored at `row + column * rows`. This matches the dense layout used
/// by `colmat` and analytic optimizer gradients.
///
/// # Examples
///
/// ```
/// use tsci_optimize::finite_diff::{approx_fprime, Jacobian};
///
/// let jac: Jacobian = approx_fprime(&[1.0, 2.0], |x| x[0] + 2.0 * x[1], None)?;
/// assert_eq!((jac.rows(), jac.columns()), (1, 2));
/// assert_eq!(jac.as_column_major_slice().len(), 2);
/// assert!((jac.get(0, 1).unwrap() - 2.0).abs() < 1e-6);
/// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Jacobian {
    rows: usize,
    columns: usize,
    values: Vec<f64>,
}

impl Jacobian {
    pub(crate) fn from_column_major(rows: usize, columns: usize, values: Vec<f64>) -> Self {
        Self {
            rows,
            columns,
            values,
        }
    }

    /// Number of output components (Jacobian rows).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::finite_diff::approx_fprime;
    ///
    /// let jac = approx_fprime(&[1.0], |x| x[0] * x[0], None)?;
    /// assert_eq!(jac.rows(), 1);
    /// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
    /// ```
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of input variables (Jacobian columns).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::finite_diff::approx_fprime;
    ///
    /// let jac = approx_fprime(&[1.0, 2.0], |x| x[0] + x[1], None)?;
    /// assert_eq!(jac.columns(), 2);
    /// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
    /// ```
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// Returns the element `(row, column)`, or `None` when the index is outside the matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::finite_diff::approx_fprime;
    ///
    /// let jac = approx_fprime(&[1.0], |x| x[0] * x[0], None)?;
    /// assert!((jac.get(0, 0).unwrap() - 2.0).abs() < 1e-6);
    /// assert_eq!(jac.get(1, 0), None);
    /// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
    /// ```
    pub fn get(&self, row: usize, column: usize) -> Option<f64> {
        if row >= self.rows || column >= self.columns {
            return None;
        }
        Some(self.values[row + column * self.rows])
    }

    /// Returns the complete column-major data buffer.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::finite_diff::approx_fprime;
    ///
    /// let jac = approx_fprime(&[2.0, 3.0], |x| x[0] + 2.0 * x[1], None)?;
    /// assert_eq!(jac.as_column_major_slice().len(), 2);
    /// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
    /// ```
    pub fn as_column_major_slice(&self) -> &[f64] {
        &self.values
    }
}

/// A scalar or vector result returned by a finite-difference objective.
///
/// A scalar produces one Jacobian row. A vector produces one row per component.
///
/// # Examples
///
/// ```
/// use tsci_optimize::finite_diff::FunctionValue;
///
/// let scalar: FunctionValue<f64> = 2.0.into();
/// let vector: FunctionValue<f64> = vec![2.0, 3.0].into();
/// assert!(matches!(scalar, FunctionValue::Scalar(_)));
/// assert!(matches!(vector, FunctionValue::Vector(_)));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum FunctionValue<T> {
    /// One scalar output value.
    Scalar(T),
    /// A one-dimensional vector output.
    Vector(Vec<T>),
}

impl<T> FunctionValue<T> {
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Scalar(value) => std::slice::from_ref(value),
            Self::Vector(values) => values,
        }
    }
}

impl<T> From<T> for FunctionValue<T> {
    fn from(value: T) -> Self {
        Self::Scalar(value)
    }
}

impl<T> From<Vec<T>> for FunctionValue<T> {
    fn from(value: Vec<T>) -> Self {
        Self::Vector(value)
    }
}

impl<T, const N: usize> From<[T; N]> for FunctionValue<T> {
    fn from(value: [T; N]) -> Self {
        Self::Vector(value.into())
    }
}

/// Real or complex scalar inputs accepted by [`crate::finite_diff::approx_derivative`].
///
/// Most callers use the provided implementations for `f64` and [`Complex64`].
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tsci_optimize::finite_diff::InputScalar;
///
/// assert!(!f64::IS_COMPLEX);
/// assert!(Complex64::IS_COMPLEX);
/// assert_eq!(Complex64::from_real(2.0).with_imaginary_delta(0.25), Complex64::new(2.0, 0.25));
/// ```
pub trait InputScalar: Copy {
    /// Whether this scalar can carry an imaginary perturbation.
    const IS_COMPLEX: bool;

    /// Builds the real value represented by `value`.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tsci_optimize::finite_diff::InputScalar;
    ///
    /// assert_eq!(f64::from_real(2.0), 2.0);
    /// assert_eq!(Complex64::from_real(2.0), Complex64::new(2.0, 0.0));
    /// ```
    fn from_real(value: f64) -> Self;

    /// Adds an imaginary perturbation. For `f64`, the value is unchanged; complex-step mode rejects that scalar type.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tsci_optimize::finite_diff::InputScalar;
    ///
    /// assert_eq!(Complex64::new(1.0, 0.0).with_imaginary_delta(0.5), Complex64::new(1.0, 0.5));
    /// ```
    fn with_imaginary_delta(self, delta: f64) -> Self;

    /// Returns the real component.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tsci_optimize::finite_diff::InputScalar;
    ///
    /// assert_eq!(Complex64::new(2.0, 3.0).real_component(), 2.0);
    /// ```
    fn real_component(self) -> f64;

    /// Returns the imaginary component, zero for `f64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tsci_optimize::finite_diff::InputScalar;
    ///
    /// assert_eq!(Complex64::new(2.0, 3.0).imaginary_component(), 3.0);
    /// assert_eq!(2.0_f64.imaginary_component(), 0.0);
    /// ```
    fn imaginary_component(self) -> f64;
}

impl InputScalar for f64 {
    const IS_COMPLEX: bool = false;

    fn from_real(value: f64) -> Self {
        value
    }

    fn with_imaginary_delta(self, _delta: f64) -> Self {
        self
    }

    fn real_component(self) -> f64 {
        self
    }

    fn imaginary_component(self) -> f64 {
        0.0
    }
}

impl InputScalar for Complex64 {
    const IS_COMPLEX: bool = true;

    fn from_real(value: f64) -> Self {
        Self::new(value, 0.0)
    }

    fn with_imaginary_delta(self, delta: f64) -> Self {
        Self::new(self.re, self.im + delta)
    }

    fn real_component(self) -> f64 {
        self.re
    }

    fn imaginary_component(self) -> f64 {
        self.im
    }
}

/// Why a finite-difference input or configuration was refused.
///
/// # Examples
///
/// ```
/// use tsci_optimize::finite_diff::{Bounds, FiniteDifferenceError};
///
/// assert_eq!(
///     Bounds::new(vec![2.0], vec![1.0]),
///     Err(FiniteDifferenceError::LowerExceedsUpper { index: 0 }),
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FiniteDifferenceError {
    /// Lower and upper endpoint vectors have different lengths.
    #[error("lower bounds have length {lower}, but upper bounds have length {upper}")]
    BoundsLengthMismatch {
        /// Lower-vector length.
        lower: usize,
        /// Upper-vector length.
        upper: usize,
    },
    /// A bound endpoint is NaN.
    #[error("bound endpoint is NaN at coordinate {index}")]
    NaNBound {
        /// Coordinate with the NaN endpoint.
        index: usize,
    },
    /// A lower endpoint exceeds its upper endpoint.
    #[error("lower bound exceeds upper bound at coordinate {index}")]
    LowerExceedsUpper {
        /// Coordinate with invalid bounds.
        index: usize,
    },
    /// Bounds and input point have different dimensions.
    #[error("bounds have length {bounds}, but the input point has length {point}")]
    BoundsDimensionMismatch {
        /// Bounds dimension.
        bounds: usize,
        /// Input-point dimension.
        point: usize,
    },
    /// The input point lies outside a coordinate's bounds.
    #[error("input point is outside bounds at coordinate {index}")]
    PointOutsideBounds {
        /// Coordinate outside the bounds.
        index: usize,
    },
    /// A relative or absolute step is not finite.
    #[error("step is not finite at coordinate {index}")]
    NonFiniteStep {
        /// Coordinate with a non-finite step.
        index: usize,
    },
    /// A step vector and input point have different dimensions.
    #[error("step has length {step}, but the input point has length {point}")]
    StepDimensionMismatch {
        /// Input-point dimension.
        point: usize,
        /// Step-vector length.
        step: usize,
    },
    /// Rounding and bounds leave no representable finite-difference displacement.
    #[error("no representable finite-difference step at coordinate {index}")]
    NoRepresentableStep {
        /// Coordinate without a representable step.
        index: usize,
    },
    /// A function's output size changed between evaluations.
    #[error("function output changed length from {expected} to {actual}")]
    OutputDimensionMismatch {
        /// Output length from the base evaluation.
        expected: usize,
        /// Output length at the perturbed point.
        actual: usize,
    },
    /// Complex-step mode needs a complex input scalar such as `Complex64`.
    #[error("complex-step differences require a complex input scalar")]
    ComplexStepRequiresComplexInput,
    /// A complex-valued function with a nonzero imaginary output cannot use real differences.
    #[error("real finite differences received an imaginary output at component {index}")]
    ComplexOutputForRealDifference {
        /// Output component with a nonzero imaginary part.
        index: usize,
    },
    /// An input coordinate is not finite.
    #[error("input point is not finite at coordinate {index}")]
    NonFinitePoint {
        /// Coordinate with a non-finite value.
        index: usize,
    },
    /// A caller-provided gradient-check direction is not finite.
    #[error("gradient-check direction is not finite at coordinate {index}")]
    NonFiniteDirection {
        /// Coordinate with a non-finite value.
        index: usize,
    },
    /// The analytic gradient or column-major Jacobian has the wrong number of entries.
    #[error("gradient has {gradient} entries, but the finite-difference result has {expected}")]
    GradientDimensionMismatch {
        /// Expected scalar-gradient or flattened Jacobian size.
        expected: usize,
        /// Number of entries returned by the analytic gradient callback.
        gradient: usize,
    },
    /// A gradient-check direction and point have different dimensions.
    #[error("direction has length {direction}, but the input point has length {point}")]
    DirectionDimensionMismatch {
        /// Input-point dimension.
        point: usize,
        /// Direction dimension.
        direction: usize,
    },
    /// Directional `check_grad` is defined only for scalar objectives.
    #[error("directional gradient checks require a scalar objective")]
    DirectionalCheckRequiresScalarObjective,
}
