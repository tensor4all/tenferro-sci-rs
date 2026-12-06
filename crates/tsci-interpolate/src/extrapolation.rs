//! Distant extrapolation avoids cancellation in the barycentric denominator.
//!
//! The polynomial path uses Newton divided differences. For real
//! Floater–Hormann nodes, pair adjacent terms in the blending formula from
//! Floater and Hormann (Numer. Math. 107, 2007, doi:10.1007/s00211-007-0093-y).
//! Outside the node interval the differences of the paired weights have one
//! sign, and each pair is a polynomial over the union of its node windows.
//! If `A_near > A_far` are the positive window weights, factoring their
//! difference gives `A_near - A_far = A_near * gap / distance_far`.
//! The corresponding numerator difference equals this weight difference
//! times the Newton interpolant over the union of the two windows.

use crate::{scalar::power_of_two, Scalar};

pub(crate) fn polynomial<T: Scalar>(
    nodes: &[T],
    values: &[T],
    batch: usize,
    queries: &[T],
    output: &mut [T],
) {
    if queries.is_empty() || batch == 0 || nodes.len() < 2 {
        return;
    }
    let origin = nodes[0];
    let span = nodes
        .iter()
        .map(|&node| (node - origin).abs())
        .fold(0.0, f64::max);
    let far = 2.0 * span;
    let mut newton = None;
    for (&query, row) in queries.iter().zip(output.chunks_exact_mut(batch)) {
        if query.is_finite() && (query - origin).abs() > far {
            let polynomial = newton.get_or_insert_with(|| Newton::new(nodes, values, batch));
            row.fill(T::zero());
            polynomial.accumulate(query, 1.0, row);
        }
    }
}

pub(crate) fn floater_hormann<T: Scalar>(
    nodes: &[T],
    values: &[T],
    batch: usize,
    degree: usize,
    queries: &[T],
    output: &mut [T],
) {
    if queries.is_empty()
        || batch == 0
        || nodes.len() < 2
        || (T::IS_COMPLEX && nodes.iter().any(|node| node.im() != 0.0))
    {
        return;
    }
    if degree + 1 == nodes.len() {
        polynomial(nodes, values, batch, queries, output);
        return;
    }

    let low = nodes[0].re();
    let high = nodes[nodes.len() - 1].re();
    let span = high - low;
    let mut left = None;
    let mut right = None;
    for (&query, row) in queries.iter().zip(output.chunks_exact_mut(batch)) {
        if !query.is_finite() || query.im() != 0.0 {
            continue;
        }
        let x = query.re();
        if low - x > span {
            left.get_or_insert_with(|| ExteriorBlend::new(nodes, values, batch, degree, false))
                .evaluate(query, low, high, row);
        } else if x - high > span {
            right
                .get_or_insert_with(|| ExteriorBlend::new(nodes, values, batch, degree, true))
                .evaluate(query, high, low, row);
        }
    }
}

struct Newton<'a, T> {
    nodes: &'a [T],
    coefficients: Vec<T>,
    batch: usize,
    scale: T,
}

impl<'a, T: Scalar> Newton<'a, T> {
    fn new(nodes: &'a [T], values: &[T], batch: usize) -> Self {
        let extent = nodes
            .iter()
            .map(|&node| (node - nodes[0]).abs())
            .fold(0.0, f64::max);
        // A power-of-two change of coordinates avoids overflow or underflow
        // in higher-order differences on very small or very large windows.
        let exponent = (((extent.to_bits() >> 52) & 0x7ff) as i32 - 1023).clamp(-1023, 1023);
        let mut polynomial = Self {
            nodes,
            coefficients: values.to_vec(),
            batch,
            scale: T::from_real(power_of_two(-exponent)),
        };
        let scale = polynomial.scale;
        let coefficients = &mut polynomial.coefficients;
        // INVARIANT: the quadratic divided-difference table is constructed
        // only for a distant extrapolation, then reused for its entire batch.
        for order in 1..nodes.len() {
            for i in (order..nodes.len()).rev() {
                let width = scaled_difference(nodes[i], nodes[i - order], scale);
                for b in 0..batch {
                    let index = i * batch + b;
                    coefficients[index] =
                        (coefficients[index] - coefficients[index - batch]).fdiv(width);
                }
            }
        }
        polynomial
    }

    fn accumulate(&self, query: T, weight: f64, output: &mut [T]) {
        let weight = T::from_real(weight);
        for (b, total) in output.iter_mut().enumerate() {
            let mut value = T::zero();
            for i in (0..self.nodes.len()).rev() {
                if value != T::zero() {
                    let node = self.nodes[i];
                    let delta = scaled_difference(query, node, self.scale);
                    value = if delta.is_finite() {
                        value * delta
                    } else {
                        // For a tiny node interval, a distant difference
                        // may overflow only after scaling. Multiply by the
                        // unscaled difference first in that case.
                        (value * (query - node)) * self.scale
                    };
                }
                // Put the weight inside Horner evaluation so a tiny blend
                // contribution stays finite even if the unweighted polynomial
                // would overflow.
                value = value + self.coefficients[i * self.batch + b] * weight;
            }
            *total = *total + value;
        }
    }
}

fn scaled_difference<T: Scalar>(left: T, right: T, scale: T) -> T {
    let delta = left - right;
    if delta.is_finite() {
        delta * scale
    } else {
        left * scale - right * scale
    }
}

struct BlendTerm<'a, T> {
    polynomial: Newton<'a, T>,
    near_window: &'a [T],
    exclusive_far: Option<(f64, f64)>,
}

struct ExteriorBlend<'a, T> {
    terms: Vec<BlendTerm<'a, T>>,
    weights: Vec<f64>,
    has_unpaired_window: bool,
}

impl<'a, T: Scalar> ExteriorBlend<'a, T> {
    fn new(nodes: &'a [T], values: &[T], batch: usize, degree: usize, from_right: bool) -> Self {
        let window_count = nodes.len() - degree;
        let has_unpaired_window = !window_count.is_multiple_of(2);
        let mut terms = Vec::with_capacity(window_count.div_ceil(2));
        let index = |offset| {
            if from_right {
                offset
            } else {
                window_count - 1 - offset
            }
        };
        let build = |start, end| {
            Newton::new(
                &nodes[start..end],
                &values[start * batch..end * batch],
                batch,
            )
        };
        // Iterate from the farthest window to the nearest. If the count is
        // odd, the first window and the near terms of each pair share a sign.
        if has_unpaired_window {
            let start = index(0);
            let end = start + degree + 1;
            terms.push(BlendTerm {
                polynomial: build(start, end),
                near_window: &nodes[start..end],
                exclusive_far: None,
            });
        }
        for offset in (usize::from(has_unpaired_window)..window_count).step_by(2) {
            let far = index(offset);
            let near = index(offset + 1);
            let start = far.min(near);
            let end = start + degree + 2;
            let (low, high) = (nodes[start].re(), nodes[end - 1].re());
            terms.push(BlendTerm {
                polynomial: build(start, end),
                near_window: &nodes[near..near + degree + 1],
                exclusive_far: Some((if from_right { low } else { high }, high - low)),
            });
        }
        let weights = Vec::with_capacity(terms.len());
        Self {
            terms,
            weights,
            has_unpaired_window,
        }
    }

    fn evaluate(&mut self, query: T, nearest: f64, farthest: f64, output: &mut [T]) {
        let x = query.re();
        let scale = if (x - farthest).is_finite() { 1.0 } else { 0.5 };
        let distance = |node: f64| (x * scale - node * scale).abs();
        let anchor = distance(nearest);
        let span = (nearest - farthest).abs();
        self.weights.clear();
        for term in &self.terms {
            let near_weight = term
                .near_window
                .iter()
                .map(|node| anchor / distance(node.re()))
                .product::<f64>();
            let weight = if let Some((far, gap)) = term.exclusive_far {
                // A_near - A_far = A_near * gap / |x - exclusive_far|.
                // For an even window count the common span / distance scale
                // cancels out, so the pair weights cannot vanish just because
                // the query is far from the data.
                let pair_factor = if self.has_unpaired_window {
                    (gap * scale) / distance(far)
                } else {
                    (gap / span) * (anchor / distance(far))
                };
                near_weight * pair_factor
            } else {
                near_weight
            };
            self.weights.push(weight);
        }
        let denominator: f64 = self.weights.iter().sum();
        if denominator == 0.0 || !denominator.is_finite() {
            return;
        }

        output.fill(T::zero());
        // contraction-kernel-ok: the weight must be folded into each local
        // Horner evaluation before its potentially overflowing powers.
        for (term, &weight) in self.terms.iter().zip(&self.weights) {
            if weight != 0.0 {
                term.polynomial
                    .accumulate(query, weight / denominator, output);
            }
        }
    }
}
