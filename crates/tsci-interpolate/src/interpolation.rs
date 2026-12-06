//! Shared validation and barycentric-weight routines.
//!
//! Input filtering follows SciPy 1.16.3, `scipy/interpolate/_bary_rational.py`
//! at `b9105ccc2237f57acb1060202cd77f6dd264fb34`. The polynomial weights
//! use the defining barycentric products. The rational weights use the
//! blending identity of Floater and Hormann (2007).

use std::cmp::Ordering;

use crate::scalar::{difference_tail, power_of_two};
use crate::Scalar;

/// Input or representability errors from interpolation.
///
/// # Examples
///
/// ```
/// use tsci_interpolate::{BarycentricInterpolator, InterpolationError};
///
/// let error = BarycentricInterpolator::<f64>::new(vec![0.0, 0.0], None, &[]).unwrap_err();
/// assert!(matches!(error, InterpolationError::DuplicateNode { .. }));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum InterpolationError {
    /// An interpolator requires at least one node.
    #[error("an interpolator needs at least one node")]
    EmptyNodes,
    /// A shape product or output length exceeds usize.
    #[error("shape {0:?} or its interpolation storage is too large")]
    ShapeTooLarge(Vec<usize>),
    /// A value slice has the wrong flat length.
    #[error(
        "{nodes} nodes with batch length {batch_len} require {expected} values, received {actual}"
    )]
    ValueLengthMismatch {
        /// Number of interpolation nodes.
        nodes: usize,
        /// Product of trailing batch dimensions.
        batch_len: usize,
        /// Required flat value length.
        expected: usize,
        /// Supplied flat value length.
        actual: usize,
    },
    /// A supplied weight slice has the wrong length.
    #[error("{nodes} nodes require {nodes} weights, received {actual}")]
    WeightLengthMismatch {
        /// Number of interpolation nodes.
        nodes: usize,
        /// Supplied weight length.
        actual: usize,
    },
    /// A node contains a NaN or infinity.
    #[error("node at input index {index} is not finite")]
    NonFiniteNode {
        /// Position in the input node slice.
        index: usize,
    },
    /// Two polynomial-interpolation nodes compare equal.
    #[error("node at input index {index} duplicates node {first_index}")]
    DuplicateNode {
        /// Position of the later occurrence.
        index: usize,
        /// Position of the first occurrence.
        first_index: usize,
    },
    /// Floater-Hormann degree is not less than the number of surviving nodes.
    #[error("Floater-Hormann degree {degree} must be less than the {nodes} surviving nodes")]
    InvalidDegree {
        /// Requested degree.
        degree: usize,
        /// Number of surviving nodes.
        nodes: usize,
    },
    /// A mathematically nonzero weight is not representable in f64.
    #[error("barycentric weight at node {index} is not representable in f64")]
    UnrepresentableWeight {
        /// Position in node order.
        index: usize,
    },
    /// A coefficient in the polynomial differentiation matrix is not representable.
    #[error("polynomial differentiation coefficient ({row}, {column}) is not representable")]
    UnrepresentableDerivativeMatrix {
        /// Matrix row, corresponding to the evaluation node.
        row: usize,
        /// Matrix column, corresponding to the source node.
        column: usize,
    },
    /// A supplied weight is zero or non-finite.
    #[error("weight at input index {index} must be finite and nonzero")]
    InvalidWeight {
        /// Position in the supplied weight slice.
        index: usize,
    },
    /// Evaluation was requested before values were assigned.
    #[error("no interpolation values are set; call set_yi before evaluation")]
    ValuesUnset,
    /// Existing values require one new value row for each appended node.
    #[error("pass one value row for each node appended with add_xi")]
    MissingAddedValues,
    /// Values cannot be appended while the interpolator has no values set.
    #[error("call set_yi before adding values")]
    UnexpectedAddedValues,
    /// Validation in the shared barycentric evaluator failed.
    #[error(transparent)]
    Barycentric(#[from] crate::BarycentricError),
}

pub(crate) fn batch_len(batch_shape: &[usize]) -> Result<usize, InterpolationError> {
    batch_shape.iter().try_fold(1usize, |product, &extent| {
        product
            .checked_mul(extent)
            .ok_or_else(|| InterpolationError::ShapeTooLarge(batch_shape.to_vec()))
    })
}

pub(crate) fn expected_value_len(
    nodes: usize,
    batch_len: usize,
    batch_shape: &[usize],
) -> Result<usize, InterpolationError> {
    nodes
        .checked_mul(batch_len)
        .ok_or_else(|| InterpolationError::ShapeTooLarge(batch_shape.to_vec()))
}

pub(crate) fn output_len(
    queries: usize,
    batch_len: usize,
    batch_shape: &[usize],
) -> Result<usize, InterpolationError> {
    queries
        .checked_mul(batch_len)
        .ok_or_else(|| InterpolationError::ShapeTooLarge(batch_shape.to_vec()))
}

pub(crate) fn check_rational_eval_storage(
    nodes: usize,
    queries: usize,
    batch_len: usize,
    batch_shape: &[usize],
) -> Result<(), InterpolationError> {
    let columns = batch_len
        .checked_add(1)
        .ok_or_else(|| InterpolationError::ShapeTooLarge(batch_shape.to_vec()))?;
    queries
        .checked_mul(nodes)
        .and_then(|_| nodes.checked_mul(columns))
        .and_then(|_| queries.checked_mul(batch_len))
        .ok_or_else(|| InterpolationError::ShapeTooLarge(batch_shape.to_vec()))?;
    Ok(())
}

pub(crate) fn check_values<T>(
    nodes: usize,
    values: &[T],
    batch_len: usize,
    batch_shape: &[usize],
) -> Result<(), InterpolationError> {
    let expected = expected_value_len(nodes, batch_len, batch_shape)?;
    if values.len() == expected {
        Ok(())
    } else {
        Err(InterpolationError::ValueLengthMismatch {
            nodes,
            batch_len,
            expected,
            actual: values.len(),
        })
    }
}

pub(crate) fn validate_finite_nodes<T: Scalar>(nodes: &[T]) -> Result<(), InterpolationError> {
    if nodes.is_empty() {
        return Err(InterpolationError::EmptyNodes);
    }
    for (index, &node) in nodes.iter().enumerate() {
        if !node.is_finite() {
            return Err(InterpolationError::NonFiniteNode { index });
        }
    }
    Ok(())
}

pub(crate) fn validate_distinct_nodes<T: Scalar>(nodes: &[T]) -> Result<(), InterpolationError> {
    validate_finite_nodes(nodes)?;
    if points_are_ordered(nodes) {
        return Ok(());
    }
    let mut order: Vec<_> = (0..nodes.len()).collect();
    order.sort_unstable_by(|&a, &b| point_cmp(nodes[a], nodes[b]).then_with(|| a.cmp(&b)));
    if let Some((index, first_index)) = order
        .windows(2)
        .filter(|pair| nodes[pair[0]] == nodes[pair[1]])
        .map(|pair| (pair[1], pair[0]))
        .min()
    {
        return Err(InterpolationError::DuplicateNode { index, first_index });
    }
    Ok(())
}

fn points_are_ordered<T: Scalar>(points: &[T]) -> bool {
    if !T::IS_COMPLEX {
        let first = points[0].re();
        let last = points[points.len() - 1].re();
        if first < last {
            return points.windows(2).all(|pair| pair[0].re() < pair[1].re());
        }
        return points.windows(2).all(|pair| pair[0].re() > pair[1].re());
    }
    false
}

fn point_cmp<T: Scalar>(left: T, right: T) -> Ordering {
    left.re()
        .partial_cmp(&right.re())
        .unwrap_or(Ordering::Equal)
        .then_with(|| {
            left.im()
                .partial_cmp(&right.im())
                .unwrap_or(Ordering::Equal)
        })
}

/// Drop non-finite value rows, stable-sort by node, and retain the first row at
/// each duplicate node, matching SciPy's _BarycentricRational input handling.
pub(crate) fn filter_sort_dedupe<T: Scalar>(
    points: &[T],
    values: &[T],
    batch_len: usize,
    batch_shape: &[usize],
) -> Result<(Vec<T>, Vec<T>), InterpolationError> {
    validate_finite_nodes(points)?;
    check_values(points.len(), values, batch_len, batch_shape)?;

    let mut order: Vec<usize> = (0..points.len())
        .filter(|&index| {
            let start = index * batch_len;
            values[start..start + batch_len]
                .iter()
                .all(|value| value.is_finite())
        })
        .collect();
    order.sort_by(|&left, &right| {
        point_cmp(points[left], points[right]).then_with(|| left.cmp(&right))
    });

    let mut sorted_points: Vec<T> = Vec::with_capacity(order.len());
    let mut sorted_values = Vec::with_capacity(order.len().saturating_mul(batch_len));
    for index in order {
        if sorted_points
            .last()
            .is_some_and(|&last| last == points[index])
        {
            continue;
        }
        sorted_points.push(points[index]);
        let start = index * batch_len;
        sorted_values.extend_from_slice(&values[start..start + batch_len]);
    }
    if sorted_points.is_empty() {
        return Err(InterpolationError::EmptyNodes);
    }
    Ok((sorted_points, sorted_values))
}

fn scaled_exp(log_value: f64, maximum_log: f64, index: usize) -> Result<f64, InterpolationError> {
    let magnitude = (log_value - maximum_log).exp();
    if magnitude == 0.0 || !magnitude.is_finite() {
        Err(InterpolationError::UnrepresentableWeight { index })
    } else {
        Ok(magnitude)
    }
}

/// Floater-Hormann Eq. (18), formed in log scale and normalized so the largest
/// magnitude is one. Each weight sums at most degree + 1 bounded-size products.
pub(crate) fn floater_hormann_weights<T: Scalar>(
    points: &[T],
    degree: usize,
) -> Result<Vec<T>, InterpolationError> {
    let n = points.len();
    if T::IS_COMPLEX && points.iter().any(|point| point.im() != 0.0) {
        return complex_floater_hormann_weights(points, degree);
    }
    let mut log_weights = Vec::with_capacity(n);
    for k in 0..n {
        let mut term_logs = Vec::with_capacity(degree.saturating_add(1));
        let first = k.saturating_sub(degree);
        let end = k.saturating_add(1).min(n - degree);
        for i in first..end {
            let mut log_term = 0.0;
            for j in i..=i + degree {
                if j == k {
                    continue;
                }
                let distance = points[k].re() - points[j].re();
                log_term -= if distance.is_finite() {
                    distance.abs().ln()
                } else {
                    (points[k].re() * 0.5 - points[j].re() * 0.5).abs().ln()
                        + std::f64::consts::LN_2
                };
            }
            if !log_term.is_finite() {
                return Err(InterpolationError::UnrepresentableWeight { index: k });
            }
            term_logs.push(log_term);
        }

        let largest_term = term_logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = term_logs
            .iter()
            .map(|&log_term| (log_term - largest_term).exp())
            .sum();
        let log_weight = largest_term + sum.ln();
        if !log_weight.is_finite() {
            return Err(InterpolationError::UnrepresentableWeight { index: k });
        }
        log_weights.push(log_weight);
    }

    let maximum_log = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    log_weights
        .iter()
        .enumerate()
        .map(|(index, &log_weight)| {
            let magnitude = scaled_exp(log_weight, maximum_log, index)?;
            let sign = if index % 2 == degree % 2 { 1.0 } else { -1.0 };
            Ok(T::from_real(sign * magnitude))
        })
        .collect()
}

fn complex_floater_hormann_weights<T: Scalar>(
    points: &[T],
    degree: usize,
) -> Result<Vec<T>, InterpolationError> {
    if degree + 1 == points.len() {
        return polynomial_weights(points);
    }
    let mut weights = Vec::with_capacity(points.len());
    let mut terms = Vec::with_capacity(degree + 1);
    for (k, &point) in points.iter().enumerate() {
        let error = InterpolationError::UnrepresentableWeight { index: k };
        let first = k.saturating_sub(degree);
        let end = (k + 1).min(points.len() - degree);
        terms.clear();
        // In the blending identity each window contributes the inverse
        // product of its complex differences times the window sign.
        for i in first..end {
            let mut log = 0.0;
            let mut phase = T::from_real(if i % 2 == 0 { 1.0 } else { -1.0 });
            for (offset, &other) in points[i..=i + degree].iter().enumerate() {
                if i + offset != k {
                    let (distance, direction) = log_polar_difference(point, other);
                    log -= distance;
                    phase = phase * direction.conj();
                }
            }
            terms.push((log, phase));
        }
        let anchor = terms
            .iter()
            .map(|(log, _)| *log)
            .fold(f64::NEG_INFINITY, f64::max);
        let sum = terms.iter().fold(T::zero(), |sum, &(log, phase)| {
            sum + phase * T::from_real((log - anchor).exp())
        });
        let magnitude = sum.abs();
        if magnitude == 0.0 || !magnitude.is_finite() {
            return Err(error);
        }
        weights.push((anchor + magnitude.ln(), sum.fdiv(T::from_real(magnitude))));
    }
    let anchor = weights
        .iter()
        .map(|(log, _)| *log)
        .fold(f64::NEG_INFINITY, f64::max);
    weights
        .into_iter()
        .enumerate()
        .map(|(index, (log, phase))| Ok(phase * T::from_real(scaled_exp(log, anchor, index)?)))
        .collect()
}

/// Log magnitude and unit direction without overflowing the subtraction or
/// the norm. Rescale subnormal differences before recovering their direction.
fn log_polar_difference<T: Scalar>(left: T, right: T) -> (f64, T) {
    let difference = left - right;
    let magnitude = difference.abs();
    if magnitude.is_normal() {
        return (magnitude.ln(), difference.fdiv(T::from_real(magnitude)));
    }
    let (difference, shift) = if !magnitude.is_finite() {
        let half = T::from_real(0.5);
        (left * half - right * half, 1.0)
    } else {
        (difference * T::from_real(power_of_two(512)), -512.0)
    };
    // Two complex components can still overflow the norm after halving
    // opposite extrema. Halve once more in that case.
    let (difference, shift) = if difference.abs().is_infinite() {
        (difference * T::from_real(0.5), shift + 1.0)
    } else {
        (difference, shift)
    };
    let magnitude = difference.abs();
    (
        magnitude.ln() + shift * std::f64::consts::LN_2,
        difference.fdiv(T::from_real(magnitude)),
    )
}

/// Real barycentric weights use compensated products with a separate binary
/// exponent. Keeping the common normalization a power of two preserves the
/// rounded significands even for clustered nodes.
fn real_polynomial_weights<T: Scalar>(points: &[T]) -> Result<Vec<T>, InterpolationError> {
    let mut products = Vec::with_capacity(points.len());
    let min_unscaled = power_of_two(-256);
    let max_unscaled = power_of_two(256);
    for (index, &point) in points.iter().enumerate() {
        let (mut high, mut low, mut exponent) = (1.0_f64, 0.0, 0_i64);
        let x = point.re();
        for other in points[..index].iter().chain(&points[index + 1..]) {
            let y = other.re();
            let delta = x - y;
            let (mut factor, mut tail) = if delta.is_finite() {
                (delta, difference_tail(x, y, delta))
            } else {
                let (x, y) = (x * 0.5, y * 0.5);
                let half = x - y;
                exponent += 1;
                (half, difference_tail(x, y, half))
            };
            let magnitude = factor.abs();
            // The product lies between 2^-512 and 2^512 as long as both
            // operands stay in range. Rescale only at those range boundaries.
            if magnitude < min_unscaled || magnitude >= max_unscaled {
                exponent += i64::from(normalize_pair(&mut factor, &mut tail));
            }
            let rounded = high * factor;
            let error = high.mul_add(factor, -rounded) + high * tail + low * factor;
            high = rounded + error;
            low = error - (high - rounded);
            let magnitude = high.abs();
            if magnitude < min_unscaled || magnitude >= max_unscaled {
                exponent += i64::from(normalize_pair(&mut high, &mut low));
            }
        }
        exponent += i64::from(normalize_pair(&mut high, &mut low));
        let reciprocal = high.recip();
        let reciprocal_error = (-reciprocal).mul_add(high, 1.0) - reciprocal * low;
        products.push((reciprocal + reciprocal_error / high, exponent));
    }

    let anchor = products
        .iter()
        .map(|&(_, exponent)| exponent)
        .min()
        .unwrap_or(0);
    products
        .into_iter()
        .enumerate()
        .map(|(index, (reciprocal, exponent))| {
            let shift = anchor - exponent;
            // Shift in two steps for subnormals so a rounded power of two
            // never erases a representable normalized weight.
            let weight = if shift >= -1022 {
                reciprocal * power_of_two(shift as i32)
            } else if shift >= -1075 {
                (reciprocal * power_of_two(shift as i32 + 54)) * power_of_two(-54)
            } else {
                0.0
            };
            if weight == 0.0 || !weight.is_finite() {
                Err(InterpolationError::UnrepresentableWeight { index })
            } else {
                Ok(T::from_real(weight))
            }
        })
        .collect()
}

/// Bring a finite, nonzero compensated value to a unit significand.
fn normalize_pair(high: &mut f64, low: &mut f64) -> i32 {
    let mut exponent = 0;
    if high.abs() < f64::MIN_POSITIVE {
        let scale = power_of_two(54);
        *high *= scale;
        *low *= scale;
        exponent -= 54;
    }
    let shift = ((high.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let scale = power_of_two(-shift);
    *high *= scale;
    *low *= scale;
    exponent + shift
}

/// Polynomial barycentric weights, normalized by a common scale.
pub(crate) fn polynomial_weights<T: Scalar>(points: &[T]) -> Result<Vec<T>, InterpolationError> {
    if !T::IS_COMPLEX {
        return real_polynomial_weights(points);
    }
    // INVARIANT: constructors and add_xi validate finite, distinct nodes before
    // this required pairwise product, so the O(n^2) formula does not rescan them.
    let mut log_magnitudes = Vec::with_capacity(points.len());
    let mut phases = Vec::with_capacity(points.len());
    for (index, &point) in points.iter().enumerate() {
        let mut log_magnitude = 0.0;
        let mut phase = T::from_real(1.0);
        for (other_index, &other) in points.iter().enumerate() {
            if other_index == index {
                continue;
            }
            let (log_distance, direction) = log_polar_difference(point, other);
            if !log_distance.is_finite() || !direction.is_finite() {
                return Err(InterpolationError::UnrepresentableWeight { index });
            }
            log_magnitude -= log_distance;
            phase = phase * direction;
        }
        let phase_magnitude = phase.abs();
        if phase_magnitude == 0.0 || !phase_magnitude.is_finite() || !log_magnitude.is_finite() {
            return Err(InterpolationError::UnrepresentableWeight { index });
        }
        log_magnitudes.push(log_magnitude);
        phases.push(phase.conj().fdiv(T::from_real(phase_magnitude)));
    }

    let maximum_log = log_magnitudes
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    log_magnitudes
        .iter()
        .enumerate()
        .map(|(index, &log_magnitude)| {
            let magnitude = scaled_exp(log_magnitude, maximum_log, index)?;
            Ok(phases[index] * T::from_real(magnitude))
        })
        .collect()
}

/// Normalize caller weights by their largest magnitude, a common factor that
/// leaves the barycentric interpolant unchanged.
pub(crate) fn normalize_weights<T: Scalar>(
    weights: &[T],
    nodes: usize,
) -> Result<Vec<T>, InterpolationError> {
    if weights.len() != nodes {
        return Err(InterpolationError::WeightLengthMismatch {
            nodes,
            actual: weights.len(),
        });
    }
    for (index, &weight) in weights.iter().enumerate() {
        if !weight.is_finite() || weight.abs() == 0.0 {
            return Err(InterpolationError::InvalidWeight { index });
        }
    }
    let maximum = weights
        .iter()
        .map(|weight| weight.abs())
        .fold(0.0, f64::max);
    let scale = if maximum.is_infinite() { 0.5 } else { 1.0 };
    let maximum = if maximum.is_infinite() {
        weights
            .iter()
            .map(|&w| (w * T::from_real(scale)).abs())
            .fold(0.0, f64::max)
    } else {
        maximum
    };
    weights
        .iter()
        .enumerate()
        .map(|(index, &weight)| {
            let normalized =
                T::from_parts(weight.re() * scale / maximum, weight.im() * scale / maximum);
            if normalized.is_finite() && normalized.abs() != 0.0 {
                Ok(normalized)
            } else {
                Err(InterpolationError::UnrepresentableWeight { index })
            }
        })
        .collect()
}
