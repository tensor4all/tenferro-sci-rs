//! Dense two-point, three-point, and complex-step derivative estimates.
//!
//! The step selection and bound-adjustment behavior follow SciPy v1.16.3
//! (`b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/_numdiff.py` (`approx_derivative`, `_compute_absolute_step`,
//! `_adjust_scheme_to_bounds`) and `scipy/optimize/_optimize.py` (`approx_fprime`).
//! This is an independent Rust implementation. Reference runs are in
//! `tests/data/finite_diff/`.

use super::config::{
    Bounds, DiffOptions, DifferenceMethod, FiniteDifferenceError, FunctionValue, InputScalar,
    Jacobian, StepSize,
};

const SQRT_EPSILON: f64 = 1.4901161193847656e-8;
const CBRT_EPSILON: f64 = 6.055_454_452_393_343e-6;

/// Approximates the Jacobian using SciPy's forward-difference `approx_fprime` convention.
///
/// A scalar objective returns a one-row [`Jacobian`], which is convenient as a gradient. A vector
/// objective returns one row per output component. `epsilon` may be a signed scalar or a
/// per-coordinate vector. When omitted, SciPy's automatic step is used:
/// `sqrt(EPSILON) * sign(x) * max(1, |x|)`. If adding a supplied step rounds to the same `f64`
/// point, the corresponding automatic step is used. Each derivative divides by the actual
/// rounded displacement.
///
/// # Errors
///
/// Returns [`FiniteDifferenceError::NonFinitePoint`] for a non-finite input coordinate,
/// [`FiniteDifferenceError::StepDimensionMismatch`] when a step vector has a different length
/// from `x`, [`FiniteDifferenceError::NonFiniteStep`] for a NaN or infinite step,
/// [`FiniteDifferenceError::NoRepresentableStep`] when rounding leaves no distinct forward point,
/// and [`FiniteDifferenceError::OutputDimensionMismatch`] when the objective changes output
/// length between evaluations.
///
/// # Examples
///
/// ```
/// use tsci_optimize::finite_diff::{approx_fprime, StepSize};
///
/// let jac = approx_fprime(
///     &[2.0, -3.0],
///     |x| x[0] * x[0] + x[1] * x[1],
///     Some(StepSize::PerCoordinate(&[1e-6, -1e-6])),
/// )?;
/// assert!((jac.get(0, 0).unwrap() - 4.0).abs() < 1e-5);
/// assert!((jac.get(0, 1).unwrap() + 6.0).abs() < 1e-5);
/// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
/// ```
pub fn approx_fprime<F, R>(
    x: &[f64],
    mut function: F,
    epsilon: Option<StepSize<'_>>,
) -> Result<Jacobian, FiniteDifferenceError>
where
    F: FnMut(&[f64]) -> R,
    R: Into<FunctionValue<f64>>,
{
    let options = DiffOptions::new(DifferenceMethod::TwoPoint);
    let options = if let Some(epsilon) = epsilon {
        options.with_absolute_step(epsilon)
    } else {
        options
    };
    approx_derivative(x, |point: &[f64]| function(point), &options)
}

/// Computes a dense finite-difference Jacobian using SciPy 1.16.3's `_numdiff.approx_derivative`
/// step and bound rules.
///
/// Real differences accept an `f64` input and real scalar or vector output. Complex-step mode
/// accepts `Complex64` input and output, while `x` remains a real point. The returned matrix is
/// column-major, with element `(i, j)` at `i + j * rows`.
///
/// # Errors
///
/// Returns [`FiniteDifferenceError::NonFinitePoint`] for a non-finite input coordinate,
/// [`FiniteDifferenceError::BoundsDimensionMismatch`] or
/// [`FiniteDifferenceError::PointOutsideBounds`] for invalid bounds and points,
/// [`FiniteDifferenceError::StepDimensionMismatch`] or
/// [`FiniteDifferenceError::NonFiniteStep`] for invalid step inputs,
/// [`FiniteDifferenceError::NoRepresentableStep`] when rounding and bounds leave no usable
/// displacement, [`FiniteDifferenceError::OutputDimensionMismatch`] when the objective changes
/// output length, [`FiniteDifferenceError::ComplexStepRequiresComplexInput`] when complex-step is
/// used with `f64`, and [`FiniteDifferenceError::ComplexOutputForRealDifference`] when a real
/// difference receives a complex output with a nonzero imaginary component.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tsci_optimize::finite_diff::{approx_derivative, DiffOptions, DifferenceMethod};
///
/// let jac = approx_derivative(
///     &[0.5],
///     |x: &[Complex64]| x[0].exp(),
///     &DiffOptions::new(DifferenceMethod::ComplexStep),
/// )?;
/// assert!((jac.get(0, 0).unwrap() - 0.5_f64.exp()).abs() < 1e-12);
/// # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
/// ```
pub fn approx_derivative<T, F, R>(
    x: &[f64],
    function: F,
    options: &DiffOptions<'_>,
) -> Result<Jacobian, FiniteDifferenceError>
where
    T: InputScalar,
    F: FnMut(&[T]) -> R,
    R: Into<FunctionValue<T>>,
{
    approx_derivative_with_base(x, function, options, None)
}

/// Computes a two-point real Jacobian when the base residual `f0` at `x` is
/// already available (SciPy's `VectorFunction` passes `f0` to `approx_derivative`
/// and does not evaluate the base point again).
pub(crate) fn approx_derivative_with_f0<F>(
    x: &[f64],
    function: F,
    options: &DiffOptions<'_>,
    f0: &[f64],
) -> Result<Jacobian, FiniteDifferenceError>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    approx_derivative_with_base::<f64, F, Vec<f64>>(
        x,
        function,
        options,
        Some(FunctionValue::Vector(f0.to_vec())),
    )
}

fn approx_derivative_with_base<T, F, R>(
    x: &[f64],
    mut function: F,
    options: &DiffOptions<'_>,
    provided_f0: Option<FunctionValue<T>>,
) -> Result<Jacobian, FiniteDifferenceError>
where
    T: InputScalar,
    F: FnMut(&[T]) -> R,
    R: Into<FunctionValue<T>>,
{
    if options.method() == DifferenceMethod::ComplexStep && !T::IS_COMPLEX {
        return Err(FiniteDifferenceError::ComplexStepRequiresComplexInput);
    }
    for (index, value) in x.iter().enumerate() {
        if !value.is_finite() {
            return Err(FiniteDifferenceError::NonFinitePoint { index });
        }
    }
    if let Some(bounds) = options.bounds() {
        if bounds.lower().len() != x.len() {
            return Err(FiniteDifferenceError::BoundsDimensionMismatch {
                bounds: bounds.lower().len(),
                point: x.len(),
            });
        }
        for (i, &value) in x.iter().enumerate() {
            if value < bounds.lower()[i] || value > bounds.upper()[i] {
                return Err(FiniteDifferenceError::PointOutsideBounds { index: i });
            }
        }
    }

    let method = options.method();
    let mut steps = absolute_steps(x, method, options.relative_step(), options.absolute_step())?;
    let one_sided = if method == DifferenceMethod::ComplexStep {
        vec![false; x.len()]
    } else {
        adjust_steps_to_bounds(x, &mut steps, method, options.bounds())?
    };

    let mut point = real_input::<T>(x);
    let f0 = match provided_f0 {
        Some(value) => value,
        None => evaluate(&mut function, &point, None)?,
    };
    let rows = f0.as_slice().len();
    let mut values = Vec::with_capacity(rows.saturating_mul(x.len()));

    for index in 0..x.len() {
        let h = steps[index];
        match method {
            DifferenceMethod::TwoPoint => {
                let x0 = x[index];
                let x1 = x0 + h;
                let dx = x1 - x0;
                if !x1.is_finite() || !dx.is_finite() || dx == 0.0 {
                    return Err(FiniteDifferenceError::NoRepresentableStep { index });
                }
                point[index] = T::from_real(x1);
                let y1 = evaluate(&mut function, &point, Some(rows))?;
                point[index] = T::from_real(x0);
                append_difference_column(&mut values, &y1, &f0, dx)?;
            }
            DifferenceMethod::ThreePoint if one_sided[index] => {
                let x0 = x[index];
                let x1 = x0 + h;
                let x2 = x0 + 2.0 * h;
                let dx1 = x1 - x0;
                let dx2 = x2 - x0;
                if !x1.is_finite()
                    || !x2.is_finite()
                    || !dx1.is_finite()
                    || !dx2.is_finite()
                    || dx2 == 0.0
                {
                    return Err(FiniteDifferenceError::NoRepresentableStep { index });
                }
                // A bound can leave only one representable neighbor. In that case the planned
                // first point can round back to x0, so use the distinct point with a first-order
                // quotient instead of applying the equally-spaced three-point formula to it.
                if dx1 == 0.0 || dx1 == dx2 {
                    point[index] = T::from_real(x2);
                    let y2 = evaluate(&mut function, &point, Some(rows))?;
                    point[index] = T::from_real(x0);
                    append_difference_column(&mut values, &y2, &f0, dx2)?;
                } else {
                    point[index] = T::from_real(x1);
                    let y1 = evaluate(&mut function, &point, Some(rows))?;
                    point[index] = T::from_real(x2);
                    let y2 = evaluate(&mut function, &point, Some(rows))?;
                    point[index] = T::from_real(x0);
                    append_one_sided_column(&mut values, &f0, &y1, &y2, dx1, dx2, index)?;
                }
            }
            DifferenceMethod::ThreePoint => {
                let x0 = x[index];
                let x1 = x0 - h;
                let x2 = x0 + h;
                let dx = x2 - x1;
                if !x1.is_finite() || !x2.is_finite() || !dx.is_finite() || dx == 0.0 {
                    return Err(FiniteDifferenceError::NoRepresentableStep { index });
                }
                if x1 == x0 || x2 == x0 || x1 == x2 {
                    let (x_eval, dx) =
                        if x1 == x0 || (x2 != x0 && (x2 - x0).abs() >= (x1 - x0).abs()) {
                            (x2, x2 - x0)
                        } else {
                            (x1, x1 - x0)
                        };
                    if dx == 0.0 || !dx.is_finite() {
                        return Err(FiniteDifferenceError::NoRepresentableStep { index });
                    }
                    point[index] = T::from_real(x_eval);
                    let y = evaluate(&mut function, &point, Some(rows))?;
                    point[index] = T::from_real(x0);
                    append_difference_column(&mut values, &y, &f0, dx)?;
                } else {
                    point[index] = T::from_real(x1);
                    let y1 = evaluate(&mut function, &point, Some(rows))?;
                    point[index] = T::from_real(x2);
                    let y2 = evaluate(&mut function, &point, Some(rows))?;
                    point[index] = T::from_real(x0);
                    append_difference_column(&mut values, &y2, &y1, dx)?;
                }
            }
            DifferenceMethod::ComplexStep => {
                if h == 0.0 || h.is_nan() {
                    return Err(FiniteDifferenceError::NoRepresentableStep { index });
                }
                point[index] = point[index].with_imaginary_delta(h);
                let y1 = evaluate(&mut function, &point, Some(rows))?;
                point[index] = T::from_real(x[index]);
                values.extend(
                    y1.as_slice()
                        .iter()
                        .map(|value| value.imaginary_component() / h),
                );
            }
        }
    }

    Ok(Jacobian::from_column_major(rows, x.len(), values))
}

fn evaluate<T, F, R>(
    function: &mut F,
    point: &[T],
    expected: Option<usize>,
) -> Result<FunctionValue<T>, FiniteDifferenceError>
where
    F: FnMut(&[T]) -> R,
    R: Into<FunctionValue<T>>,
{
    let value = function(point).into();
    if let Some(expected) = expected {
        let actual = value.as_slice().len();
        if actual != expected {
            return Err(FiniteDifferenceError::OutputDimensionMismatch { expected, actual });
        }
    }
    Ok(value)
}

fn append_difference_column<T: InputScalar>(
    output: &mut Vec<f64>,
    upper: &FunctionValue<T>,
    lower: &FunctionValue<T>,
    dx: f64,
) -> Result<(), FiniteDifferenceError> {
    let upper_values = upper.as_slice();
    let lower_values = lower.as_slice();
    for (index, (&upper, &lower)) in upper_values.iter().zip(lower_values).enumerate() {
        let upper = real_value(upper, index)?;
        let lower = real_value(lower, index)?;
        output.push(difference_quotient(upper, lower, dx));
    }
    Ok(())
}

fn append_one_sided_column<T: InputScalar>(
    output: &mut Vec<f64>,
    base: &FunctionValue<T>,
    first: &FunctionValue<T>,
    second: &FunctionValue<T>,
    dx1: f64,
    dx2: f64,
    index: usize,
) -> Result<(), FiniteDifferenceError> {
    let base_values = base.as_slice();
    let first_values = first.as_slice();
    let second_values = second.as_slice();
    let gap = dx2 - dx1;
    if gap == 0.0 || !gap.is_finite() {
        return Err(FiniteDifferenceError::NoRepresentableStep { index });
    }
    let first_weight = dx2 / gap;
    let second_weight = dx1 / gap;
    for (index, ((&base, &first), &second)) in base_values
        .iter()
        .zip(first_values)
        .zip(second_values)
        .enumerate()
    {
        let base_value = real_value(base, index)?;
        let first_slope = difference_quotient(real_value(first, index)?, base_value, dx1);
        let second_slope = difference_quotient(real_value(second, index)?, base_value, dx2);
        output.push(weighted_difference(
            first_weight,
            first_slope,
            second_weight,
            second_slope,
        ));
    }
    Ok(())
}

fn difference_quotient(upper: f64, lower: f64, dx: f64) -> f64 {
    let difference = upper - lower;
    if difference.is_finite() {
        difference / dx
    } else {
        // Opposite-sign finite values can overflow on subtraction even when the quotient fits.
        upper / dx - lower / dx
    }
}

fn weighted_difference(a: f64, x: f64, b: f64, y: f64) -> f64 {
    let first = a * x;
    let second = b * y;
    let direct = first - second;
    if first.is_finite() && second.is_finite() {
        return direct;
    }

    // Scale before combining when two overflowing products have opposite signs.
    let scale = x.abs().max(y.abs());
    if scale == 0.0 {
        return 0.0;
    }
    scale * (a * (x / scale) - b * (y / scale))
}

fn real_input<T: InputScalar>(x: &[f64]) -> Vec<T> {
    x.iter().copied().map(T::from_real).collect()
}

fn real_value<T: InputScalar>(value: T, index: usize) -> Result<f64, FiniteDifferenceError> {
    if T::IS_COMPLEX && value.imaginary_component() != 0.0 {
        return Err(FiniteDifferenceError::ComplexOutputForRealDifference { index });
    }
    Ok(value.real_component())
}

fn absolute_steps(
    x: &[f64],
    method: DifferenceMethod,
    relative_step: Option<StepSize<'_>>,
    absolute_step: Option<StepSize<'_>>,
) -> Result<Vec<f64>, FiniteDifferenceError> {
    let automatic_step = match method {
        DifferenceMethod::ThreePoint => CBRT_EPSILON,
        DifferenceMethod::TwoPoint | DifferenceMethod::ComplexStep => SQRT_EPSILON,
    };
    let sign = |value: f64| if value >= 0.0 { 1.0 } else { -1.0 };
    if let Some(steps) = absolute_step {
        let supplied = expand_steps(steps, x.len())?;
        return supplied
            .into_iter()
            .enumerate()
            .map(|(index, step)| {
                if !step.is_finite() {
                    return Err(FiniteDifferenceError::NonFiniteStep { index });
                }
                let dx = (x[index] + step) - x[index];
                let actual = if dx == 0.0 {
                    automatic_step * sign(x[index]) * finite_max_one_abs(x[index])
                } else {
                    step
                };
                finite_step(actual, index)
            })
            .collect();
    }

    if let Some(relative) = relative_step {
        let supplied = expand_steps(relative, x.len())?;
        return supplied
            .into_iter()
            .enumerate()
            .map(|(index, step)| {
                if !step.is_finite() {
                    return Err(FiniteDifferenceError::NonFiniteStep { index });
                }
                // Explicit rel_step follows SciPy's signed x-scaled rule, not max(1, |x|).
                let requested = step * sign(x[index]) * x[index].abs();
                if !requested.is_finite() {
                    return Err(FiniteDifferenceError::NonFiniteStep { index });
                }
                let dx = (x[index] + requested) - x[index];
                let actual = if dx == 0.0 {
                    automatic_step * sign(x[index]) * finite_max_one_abs(x[index])
                } else {
                    requested
                };
                finite_step(actual, index)
            })
            .collect();
    }

    x.iter()
        .enumerate()
        .map(|(index, &value)| {
            finite_step(
                automatic_step * sign(value) * finite_max_one_abs(value),
                index,
            )
        })
        .collect()
}

fn finite_max_one_abs(value: f64) -> f64 {
    let absolute = value.abs();
    if absolute > 1.0 {
        absolute
    } else {
        1.0
    }
}

fn finite_step(step: f64, index: usize) -> Result<f64, FiniteDifferenceError> {
    if step.is_finite() {
        Ok(step)
    } else {
        Err(FiniteDifferenceError::NonFiniteStep { index })
    }
}

fn expand_steps(steps: StepSize<'_>, dimension: usize) -> Result<Vec<f64>, FiniteDifferenceError> {
    match steps {
        StepSize::Scalar(step) => Ok(vec![step; dimension]),
        StepSize::PerCoordinate(steps) if steps.len() == dimension => Ok(steps.to_vec()),
        StepSize::PerCoordinate(steps) => Err(FiniteDifferenceError::StepDimensionMismatch {
            point: dimension,
            step: steps.len(),
        }),
    }
}

fn adjust_steps_to_bounds(
    x: &[f64],
    steps: &mut [f64],
    method: DifferenceMethod,
    bounds: Option<&Bounds>,
) -> Result<Vec<bool>, FiniteDifferenceError> {
    let Some(bounds) = bounds else {
        if method == DifferenceMethod::ThreePoint {
            for step in steps {
                *step = step.abs();
            }
        }
        return Ok(vec![method == DifferenceMethod::TwoPoint; x.len()]);
    };

    if bounds
        .lower()
        .iter()
        .zip(bounds.upper())
        .all(|(&lo, &hi)| lo == f64::NEG_INFINITY && hi == f64::INFINITY)
    {
        if method == DifferenceMethod::ThreePoint {
            for step in steps {
                *step = step.abs();
            }
        }
        return Ok(vec![method == DifferenceMethod::TwoPoint; x.len()]);
    }

    let mut use_one_sided = vec![method == DifferenceMethod::TwoPoint; x.len()];
    for i in 0..x.len() {
        let lower_distance = x[i] - bounds.lower()[i];
        let upper_distance = bounds.upper()[i] - x[i];
        match method {
            DifferenceMethod::TwoPoint => {
                let h = steps[i];
                let trial = x[i] + h;
                let violated = trial < bounds.lower()[i] || trial > bounds.upper()[i];
                let fitting = h.abs() <= lower_distance.max(upper_distance);
                if violated && fitting {
                    steps[i] = -h;
                } else if upper_distance >= lower_distance && !fitting {
                    steps[i] = upper_distance;
                } else if upper_distance < lower_distance && !fitting {
                    steps[i] = -lower_distance;
                }
            }
            DifferenceMethod::ThreePoint => {
                let h = steps[i].abs();
                let central = lower_distance >= h && upper_distance >= h;
                if upper_distance >= lower_distance && !central {
                    steps[i] = h.min(0.5 * upper_distance);
                    use_one_sided[i] = true;
                } else if upper_distance < lower_distance && !central {
                    steps[i] = -h.min(0.5 * lower_distance);
                    use_one_sided[i] = true;
                }
                let min_distance = lower_distance.min(upper_distance);
                let adjusted_central = !central && steps[i].abs() <= min_distance;
                if adjusted_central {
                    steps[i] = min_distance;
                    use_one_sided[i] = false;
                }
            }
            DifferenceMethod::ComplexStep => {}
        }
        if !steps[i].is_finite() {
            return Err(FiniteDifferenceError::NonFiniteStep { index: i });
        }
    }
    Ok(use_one_sided)
}
