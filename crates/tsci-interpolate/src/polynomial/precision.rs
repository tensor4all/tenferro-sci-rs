//! Compensated Newton interpolation on real nodes.
//!
//! Node sets with a wide weight spread use it at every finite real query.
//! Other real node sets use it only outside the node hull, where the second
//! barycentric form is not forward stable (Higham, IMA J. Numer. Anal. 24,
//! 2004, doi:10.1093/imanum/24.4.547) and where extrapolating nodal
//! derivatives amplifies their rounding errors. Queries right of the hull use
//! the Newton form in decreasing node order, so the nodes nearest to the query
//! come first; the increasing order loses more than double-double precision
//! there for a few hundred Chebyshev nodes.

use std::sync::{Arc, OnceLock};

use xprec::Df64;

use crate::{scalar::power_of_two, Scalar};

#[derive(Clone, Debug)]
pub(crate) struct Precision(Option<Selection>);

#[derive(Clone, Debug)]
struct Selection {
    /// Newton tables in increasing and decreasing node order.
    increasing: Arc<OnceLock<Option<Newton>>>,
    decreasing: Arc<OnceLock<Option<Newton>>>,
    hull: (f64, f64),
    /// Whether interior queries take this path as well.
    wide: bool,
}

impl PartialEq for Precision {
    fn eq(&self, other: &Self) -> bool {
        // Cache population is invisible to interpolator equality.
        match (&self.0, &other.0) {
            (Some(a), Some(b)) => a.hull == b.hull && a.wide == b.wide,
            (a, b) => a.is_none() == b.is_none(),
        }
    }
}

impl Precision {
    /// Select the compensated path for polynomial interpolation on these nodes.
    pub(crate) fn new<T: Scalar>(nodes: &[T], weights: &[T]) -> Self {
        // A spread of 2^13 can consume 13 bits in the nodal differentiation
        // matrix alone. Use the same conservative geometry check for values
        // so near-boundary cancellation can take the wider path as well.
        const MIN_RELATIVE_WEIGHT: f64 = 1.0 / 8192.0;
        if nodes.len() < 2 || (T::IS_COMPLEX && nodes.iter().any(|node| node.im() != 0.0)) {
            return Self(None);
        }
        let largest = weights.iter().map(|w| w.abs()).fold(0.0, f64::max);
        let wide = weights
            .iter()
            .any(|w| w.abs() < MIN_RELATIVE_WEIGHT * largest);
        let hull = nodes
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), node| {
                (low.min(node.re()), high.max(node.re()))
            });
        Self(Some(Selection {
            increasing: Arc::new(OnceLock::new()),
            decreasing: Arc::new(OnceLock::new()),
            hull,
            wide,
        }))
    }

    /// No compensated evaluation.
    pub(crate) fn none() -> Self {
        Self(None)
    }

    pub(crate) fn invalidate(&mut self) {
        if let Some(selection) = &mut self.0 {
            selection.increasing = Arc::new(OnceLock::new());
            selection.decreasing = Arc::new(OnceLock::new());
        }
    }

    /// Evaluate orders first..first + count where this path applies. The
    /// boolean is false when some outputs are left NaN for the regular
    /// evaluator; a None result leaves every output to it.
    pub(crate) fn evaluate<T: Scalar>(
        &self,
        nodes: &[T],
        values: &[T],
        batch: usize,
        queries: &[T],
        first: usize,
        count: usize,
    ) -> Option<(Vec<T>, bool)> {
        let selection = self.0.as_ref()?;
        if batch == 0 || queries.is_empty() || count == 0 {
            return None;
        }
        let (low, high) = selection.hull;
        let right = |query: &T| query.im() == 0.0 && query.re() > high;
        let other = |query: &T| {
            let x = query.re();
            query.im() == 0.0 && (selection.wide || x < low) && x <= high
        };
        // Queries inside the hull of a narrow-spread set never build a table.
        // This inlined scan is the only cost such queries pay.
        let (mut any_other, mut any_right) = (false, false);
        for query in queries {
            if query.im() != 0.0 {
                continue;
            }
            let x = query.re();
            if x > high {
                any_right = true;
            } else if selection.wide || x < low {
                any_other = true;
            }
            if any_other && any_right {
                break;
            }
        }
        let mut output: Option<Vec<T>> = None;
        for (table, decreasing, selected) in [
            (&selection.increasing, false, &other as &dyn Fn(&T) -> bool),
            (&selection.decreasing, true, &right),
        ] {
            if !(if decreasing { any_right } else { any_other }) {
                continue;
            }
            let Some(polynomial) = table
                .get_or_init(|| Newton::new(nodes, values, batch, decreasing))
                .as_ref()
            else {
                continue;
            };
            // Outputs this table cannot represent stay NaN for the regular path.
            let (part, _) = polynomial.evaluate(queries, values, batch, first, count, selected);
            match &mut output {
                None => output = Some(part),
                Some(output) => {
                    for (value, computed) in output.iter_mut().zip(part) {
                        if value.is_nan() {
                            *value = computed;
                        }
                    }
                }
            }
        }
        let output = output?;
        let complete = !output.iter().any(|value| value.is_nan());
        Some((output, complete))
    }
}

/// Horner states above `RENORMALIZE_LIMIT` are divided by 2^`RENORMALIZE_STEP`.
const RENORMALIZE_LIMIT: f64 = 1.0e60;
const RENORMALIZE_STEP: i32 = 200;

#[derive(Debug)]
struct Newton {
    /// Knots in Newton order and their original sample indices.
    knots: Vec<(f64, usize)>,
    decreasing: bool,
    scaled: Vec<Df64>,
    coefficients: Vec<Df64>,
    scale: f64,
    restore_ordinates: f64,
}

impl Newton {
    fn new<T: Scalar>(nodes: &[T], values: &[T], batch: usize, decreasing: bool) -> Option<Self> {
        if !values.iter().all(|value| value.is_finite()) {
            return None;
        }
        let mut knots: Vec<_> = nodes.iter().enumerate().map(|(i, x)| (x.re(), i)).collect();
        knots.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let extent = knots[knots.len() - 1].0 - knots[0].0;
        if decreasing {
            knots.reverse();
        }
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
        // Opposite ordinates near MAX can overflow before their divided
        // difference is formed. A binary rescale leaves headroom there.
        let ordinate_scale = if values
            .iter()
            .any(|value| value.re().abs().max(value.im().abs()) > f64::MAX * 0.5)
        {
            0.125
        } else {
            1.0
        };
        let restore_ordinates = ordinate_scale.recip();
        let convert = |value: f64| {
            let scaled = value * ordinate_scale;
            (scaled * restore_ordinates == value).then(|| Df64::new(scaled))
        };
        let mut coefficients = Vec::with_capacity(nodes.len().checked_mul(width)?);
        for &(_, i) in &knots {
            for value in &values[i * batch..(i + 1) * batch] {
                coefficients.push(convert(value.re())?);
                if T::IS_COMPLEX {
                    coefficients.push(convert(value.im())?);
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
            decreasing,
            scaled,
            coefficients,
            scale,
            restore_ordinates,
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
        selected: impl Fn(&T) -> bool,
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
            if query.im() == 0.0 && x.is_infinite() && selected(&query) {
                for k in first..orders {
                    let base = (k - first) * size + row * batch;
                    for (b, value) in output[base..base + batch].iter_mut().enumerate() {
                        let limit = |channel| self.limit(channel, width, k, x.is_sign_negative());
                        *value = T::from_parts(
                            limit(b * parts),
                            if T::IS_COMPLEX {
                                limit(b * parts + 1)
                            } else {
                                0.0
                            },
                        );
                    }
                }
                continue;
            }
            let scaled_query = x * self.scale;
            if !query.is_finite()
                || !selected(&query)
                || query.im() != 0.0
                || (x != 0.0 && !scaled_query.is_normal())
            {
                complete = false;
                continue;
            }
            let exact = self
                .knots
                .binary_search_by(|node| {
                    let order = node.0.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Equal);
                    if self.decreasing {
                        order.reverse()
                    } else {
                        order
                    }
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
                // Each channel keeps its own binary exponent: the Horner
                // state is stored divided by 2^(RENORMALIZE_STEP * shift), so
                // an overflowing derivative keeps its sign and magnitude.
                let mut shifts = [0_u32; 2];
                for (part, current) in scratch.chunks_exact_mut(orders).enumerate() {
                    current.fill(zero);
                    let channel = b * parts + part;
                    let mut shift = 0_u32;
                    let mut restore = 1.0;
                    current[0] = self.coefficients[(n - 1) * width + channel];
                    for i in (0..n - 1).rev() {
                        let offset = x - self.scaled[i];
                        let active = orders.min(n - i);
                        // current[k] contains the kth derivative divided by k!.
                        for k in (1..active).rev() {
                            current[k] = offset.mul_add(current[k], current[k - 1]);
                        }
                        current[0] = offset
                            .mul_add(current[0], self.coefficients[i * width + channel] * restore);
                        if current[..active]
                            .iter()
                            .any(|value| value.hi().abs() > RENORMALIZE_LIMIT)
                        {
                            let down = power_of_two(-RENORMALIZE_STEP);
                            for value in &mut current[..active] {
                                *value *= down;
                            }
                            restore *= down;
                            shift += 1;
                        }
                    }
                    shifts[part] = shift;
                }
                for k in first..orders {
                    if k == 0 && exact.is_some() {
                        continue;
                    }
                    let factor = factors[k];
                    let part_value = |part: usize| {
                        let mut value = (scratch[part * orders + k] * factor).hi();
                        value *= self.restore_ordinates;
                        for _ in 0..shifts[part] {
                            if value != 0.0 {
                                value *= power_of_two(RENORMALIZE_STEP);
                            }
                        }
                        value
                    };
                    let real = part_value(0);
                    let imaginary = if T::IS_COMPLEX { part_value(1) } else { 0.0 };
                    // A shifted channel that overflows on restoration is a
                    // true overflow of that component and keeps its sign.
                    let representable = |value: f64, part: usize| {
                        value.is_finite() || (shifts[part] > 0 && value.is_infinite())
                    };
                    if representable(real, 0)
                        && (!T::IS_COMPLEX || representable(imaginary, 1))
                        && factor.is_finite()
                        && factor.hi() != 0.0
                    {
                        output[(k - first) * size + base + b] = T::from_parts(real, imaginary);
                    } else {
                        complete = false;
                    }
                }
            }
        }
        (output, complete)
    }

    fn limit(&self, channel: usize, width: usize, order: usize, negative: bool) -> f64 {
        let coefficients = self.coefficients.chunks_exact(width);
        let Some((degree, leading)) = coefficients
            .enumerate()
            .rev()
            .map(|(degree, row)| (degree, row[channel]))
            .find(|&(_, coefficient)| coefficient.hi() != 0.0)
        else {
            return 0.0;
        };
        match degree.cmp(&order) {
            std::cmp::Ordering::Less => 0.0,
            std::cmp::Ordering::Equal => {
                (1..=order)
                    .fold(leading, |value, k| (value * self.scale) * k as f64)
                    .hi()
                    * self.restore_ordinates
            }
            std::cmp::Ordering::Greater => {
                let negative = leading.hi().is_sign_negative()
                    ^ (negative && !(degree - order).is_multiple_of(2));
                f64::INFINITY.copysign(if negative { -1.0 } else { 1.0 })
            }
        }
    }
}
