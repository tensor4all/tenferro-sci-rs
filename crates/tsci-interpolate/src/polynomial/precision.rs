//! Compensated Newton interpolation for real nodes flagged by the weight spread.

use std::sync::{Arc, OnceLock};

use xprec::Df64;

use crate::{scalar::power_of_two, Scalar};

#[derive(Clone, Debug)]
pub(super) struct Precision(Option<Arc<OnceLock<Option<Newton>>>>);

impl PartialEq for Precision {
    fn eq(&self, other: &Self) -> bool {
        // Cache population is invisible to interpolator equality.
        self.0.is_some() == other.0.is_some()
    }
}

impl Precision {
    pub(super) fn new<T: Scalar>(nodes: &[T], weights: &[T]) -> Self {
        // A spread of 2^13 can consume 13 bits in the nodal differentiation
        // matrix alone. Use the same conservative geometry check for values
        // so near-boundary cancellation can take the wider path as well.
        const MIN_RELATIVE_WEIGHT: f64 = 1.0 / 8192.0;
        // The public weights already have unit maximum magnitude.
        let wide = weights.iter().any(|w| w.abs() < MIN_RELATIVE_WEIGHT)
            && (!T::IS_COMPLEX || nodes.iter().all(|node| node.im() == 0.0));
        Self(wide.then(|| Arc::new(OnceLock::new())))
    }

    pub(super) fn invalidate(&mut self) {
        if self.0.is_some() {
            self.0 = Some(Arc::new(OnceLock::new()));
        }
    }

    pub(super) fn evaluate<T: Scalar>(
        &self,
        nodes: &[T],
        values: &[T],
        batch: usize,
        queries: &[T],
        first: usize,
        count: usize,
    ) -> Option<(Vec<T>, bool)> {
        let cache = self.0.as_ref()?;
        if batch == 0 || queries.is_empty() || count == 0 {
            return None;
        }
        let polynomial = cache
            .get_or_init(|| Newton::new(nodes, values, batch))
            .as_ref()?;
        Some(polynomial.evaluate(queries, values, batch, first, count))
    }
}

#[derive(Debug)]
struct Newton {
    /// Knots in increasing order and their original sample indices.
    knots: Vec<(f64, usize)>,
    scaled: Vec<Df64>,
    coefficients: Vec<Df64>,
    scale: f64,
}

impl Newton {
    fn new<T: Scalar>(nodes: &[T], values: &[T], batch: usize) -> Option<Self> {
        if !values.iter().all(|value| value.is_finite()) {
            return None;
        }
        let mut knots: Vec<_> = nodes.iter().enumerate().map(|(i, x)| (x.re(), i)).collect();
        knots.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let (low, high) = (knots[0].0, knots[knots.len() - 1].0);
        let extent = high - low;
        // Normalizing by a power of two preserves each input significand
        // while keeping the divided-difference products in range.
        let exponent = (((extent.to_bits() >> 52) & 0x7ff) as i32 - 1023).clamp(-1023, 1023);
        let scale = power_of_two(-exponent);
        let scaled: Vec<_> = knots.iter().map(|&(x, _)| Df64::new(x * scale)).collect();
        if knots
            .iter()
            .zip(&scaled)
            .any(|(&(x, _), y)| x != 0.0 && !y.hi().is_normal())
        {
            return None;
        }
        let components = if T::IS_COMPLEX { 2 } else { 1 };
        let width = batch.checked_mul(components)?;
        let mut coefficients = Vec::with_capacity(nodes.len().checked_mul(width)?);
        for &(_, i) in &knots {
            for value in &values[i * batch..(i + 1) * batch] {
                coefficients.push(Df64::new(value.re()));
                if T::IS_COMPLEX {
                    coefficients.push(Df64::new(value.im()));
                }
            }
        }
        // INVARIANT: the quadratic table is built only for the selected
        // geometry and is shared by batches of queries, orders and clones.
        for order in 1..nodes.len() {
            for i in (order..nodes.len()).rev() {
                let delta = scaled[i] - scaled[i - order];
                for b in 0..width {
                    let index = i * width + b;
                    let difference = coefficients[index] - coefficients[index - width];
                    // Correct the quotient from its residual. Multiplication
                    // by a rounded reciprocal can introduce a nonzero low
                    // part even when the quotient is exact. Later divided
                    // differences can amplify that artifact far from the nodes.
                    let quotient = difference.hi() / delta.hi();
                    let residual = difference - delta * quotient;
                    coefficients[index] = Df64::new(quotient) + residual.hi() / delta.hi();
                }
            }
        }
        if !coefficients.iter().all(|value| value.is_finite()) {
            return None;
        }
        Some(Self {
            knots,
            scaled,
            coefficients,
            scale,
        })
    }

    /// The boolean indicates whether every output could be computed in
    /// extended precision. NaN slots are filled by the regular evaluator.
    fn evaluate<T: Scalar>(
        &self,
        queries: &[T],
        values: &[T],
        batch: usize,
        first: usize,
        count: usize,
    ) -> (Vec<T>, bool) {
        let n = self.knots.len();
        let orders = (first + count).min(n);
        let size = queries.len() * batch;
        let mut output = vec![T::from_real(f64::NAN); (orders - first) * size];
        output.resize(count * size, T::zero());
        let mut complete = true;
        let zero = Df64::new(0.0);
        let unit = Df64::new(1.0);
        let mut factors = vec![unit; orders];
        for k in 1..orders {
            factors[k] = (factors[k - 1] * self.scale) * k as f64;
        }
        let parts = if T::IS_COMPLEX { 2 } else { 1 };
        let width = batch * parts;
        let mut scratch = vec![zero; orders * parts];
        for (row, &query) in queries.iter().enumerate() {
            let x = query.re();
            let scaled_query = x * self.scale;
            if !query.is_finite() || query.im() != 0.0 || (x != 0.0 && !scaled_query.is_normal()) {
                complete = false;
                continue;
            }
            let exact = self
                .knots
                .binary_search_by(|node| {
                    node.0.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Equal)
                })
                .ok()
                .map(|i| self.knots[i].1);
            let base = row * batch;
            if first == 0
                && let Some(i) = exact
            {
                output[base..base + batch].copy_from_slice(&values[i * batch..(i + 1) * batch]);
                if orders == 1 {
                    continue;
                }
            }
            let x = Df64::new(scaled_query);
            for b in 0..batch {
                for (part, current) in scratch.chunks_exact_mut(orders).enumerate() {
                    current.fill(zero);
                    let channel = b * parts + part;
                    current[0] = self.coefficients[(n - 1) * width + channel];
                    for i in (0..n - 1).rev() {
                        let offset = x - self.scaled[i];
                        // current[k] contains the kth derivative divided by k!.
                        for k in (1..orders.min(n - i)).rev() {
                            current[k] = offset.mul_add(current[k], current[k - 1]);
                        }
                        current[0] =
                            offset.mul_add(current[0], self.coefficients[i * width + channel]);
                    }
                }
                for k in first..orders {
                    if k == 0 && exact.is_some() {
                        continue;
                    }
                    let factor = factors[k];
                    let real = (scratch[k] * factor).hi();
                    let imaginary = if T::IS_COMPLEX {
                        (scratch[orders + k] * factor).hi()
                    } else {
                        0.0
                    };
                    if real.is_finite() && imaginary.is_finite() && factor.hi().is_normal() {
                        output[(k - first) * size + base + b] = T::from_parts(real, imaginary);
                    } else {
                        complete = false;
                    }
                }
            }
        }
        (output, complete)
    }
}
