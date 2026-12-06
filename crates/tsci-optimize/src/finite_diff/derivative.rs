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
/// from `x`, and [`FiniteDifferenceError::NonFiniteStep`] for a NaN or infinite step.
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
    mut function: F,
    options: &DiffOptions<'_>,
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

    let x_base = real_input::<T>(x);
    let f0 = evaluate(&mut function, &x_base, None)?;
    let rows = f0.len();
    let mut values = Vec::with_capacity(rows.saturating_mul(x.len()));

    for index in 0..x.len() {
        let h = steps[index];
        let column = match method {
            DifferenceMethod::TwoPoint => {
                let mut x1 = x.to_vec();
                x1[index] += h;
                let dx = x1[index] - x[index];
                if !x1[index].is_finite() || !dx.is_finite() || dx == 0.0 {
                    return Err(FiniteDifferenceError::NoRepresentableStep { index });
                }
                let y1 = evaluate(&mut function, &real_input::<T>(&x1), Some(rows))?;
                (0..rows)
                    .map(|i| Ok((real_value(y1[i], i)? - real_value(f0[i], i)?) / dx))
                    .collect::<Result<Vec<_>, FiniteDifferenceError>>()?
            }
            DifferenceMethod::ThreePoint if one_sided[index] => {
                let mut x1 = x.to_vec();
                let mut x2 = x.to_vec();
                x1[index] += h;
                x2[index] += 2.0 * h;
                let dx = x2[index] - x[index];
                if !x1[index].is_finite() || !x2[index].is_finite() || !dx.is_finite() || dx == 0.0
                {
                    return Err(FiniteDifferenceError::NoRepresentableStep { index });
                }
                let y1 = evaluate(&mut function, &real_input::<T>(&x1), Some(rows))?;
                let y2 = evaluate(&mut function, &real_input::<T>(&x2), Some(rows))?;
                (0..rows)
                    .map(|i| {
                        Ok((-3.0 * real_value(f0[i], i)? + 4.0 * real_value(y1[i], i)?
                            - real_value(y2[i], i)?)
                            / dx)
                    })
                    .collect::<Result<Vec<_>, FiniteDifferenceError>>()?
            }
            DifferenceMethod::ThreePoint => {
                let mut x1 = x.to_vec();
                let mut x2 = x.to_vec();
                x1[index] -= h;
                x2[index] += h;
                let dx = x2[index] - x1[index];
                if !x1[index].is_finite() || !x2[index].is_finite() || !dx.is_finite() || dx == 0.0
                {
                    return Err(FiniteDifferenceError::NoRepresentableStep { index });
                }
                let y1 = evaluate(&mut function, &real_input::<T>(&x1), Some(rows))?;
                let y2 = evaluate(&mut function, &real_input::<T>(&x2), Some(rows))?;
                (0..rows)
                    .map(|i| Ok((real_value(y2[i], i)? - real_value(y1[i], i)?) / dx))
                    .collect::<Result<Vec<_>, FiniteDifferenceError>>()?
            }
            DifferenceMethod::ComplexStep => {
                if h == 0.0 || h.is_nan() {
                    return Err(FiniteDifferenceError::NoRepresentableStep { index });
                }
                let mut x1 = x_base.clone();
                x1[index] = x1[index].with_imaginary_delta(h);
                let y1 = evaluate(&mut function, &x1, Some(rows))?;
                (0..rows).map(|i| y1[i].imaginary_component() / h).collect()
            }
        };
        values.extend(column);
    }

    Ok(Jacobian::from_column_major(rows, x.len(), values))
}

fn evaluate<T, F, R>(
    function: &mut F,
    point: &[T],
    expected: Option<usize>,
) -> Result<Vec<T>, FiniteDifferenceError>
where
    F: FnMut(&[T]) -> R,
    R: Into<FunctionValue<T>>,
{
    let value = function(point).into().into_vec();
    match expected {
        Some(expected) if value.len() != expected => {
            return Err(FiniteDifferenceError::OutputDimensionMismatch {
                expected,
                actual: value.len(),
            });
        }
        _ => {}
    }
    Ok(value)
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
