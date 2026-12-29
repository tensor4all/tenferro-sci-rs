//! Local power bases, with the interval conventions of SciPy's `PPoly`.
//! See the parent module for the reference revision and eigenvalue backend.

use std::sync::OnceLock;

use num_complex::Complex;

use super::{batch_len, validate_knots, Extrapolate, PiecewiseError};
use crate::linalg::RealEigenvalues;
use crate::scalar::{c64, cdiv};
use crate::Scalar;

/// A piecewise polynomial in local power bases.
///
/// On interval `i`, the polynomial is evaluated in powers of `(x - knots[i])`.
/// Coefficients are ordered from highest power to constant and flattened in
/// row-major `[power, interval, batch...]` order. Values and evaluation results
/// use `[sample, batch...]` order. Repeated knots are allowed; queries at a
/// repeated knot use the interval to its right in traversal order.
///
/// ```
/// use tsci_interpolate::{Extrapolate, PPoly};
///
/// // 2*x + 1 on [0, 1], then 3*(x - 1) + 3 on [1, 2].
/// let p = PPoly::new(vec![2.0, 3.0, 1.0, 3.0], 1, vec![0.0, 1.0, 2.0], &[], Extrapolate::Enabled).unwrap();
/// assert_eq!(p.eval(&[0.5, 1.5]), vec![2.0, 4.5]);
/// ```
#[derive(Clone, Debug)]
pub struct PPoly<T: Scalar> {
    coefficients: Vec<T>,
    packed_coefficients: OnceLock<Vec<T>>,
    knots: Vec<f64>,
    degree: usize,
    batch_shape: Vec<usize>,
    batch_len: usize,
    ascending: bool,
    extrapolate: Extrapolate,
}

impl<T: Scalar> PartialEq for PPoly<T> {
    fn eq(&self, other: &Self) -> bool {
        self.coefficients == other.coefficients
            && self.knots == other.knots
            && self.degree == other.degree
            && self.batch_shape == other.batch_shape
            && self.batch_len == other.batch_len
            && self.ascending == other.ascending
            && self.extrapolate == other.extrapolate
    }
}

impl<T: Scalar> PPoly<T> {
    /// Builds a piecewise polynomial from flattened coefficients, knots, batch shape and extrapolation policy.
    ///
    /// `coefficients` has shape `(degree + 1, knots.len() - 1, batch_shape...)` in row-major order. `batch_shape = &[]`
    /// represents one scalar-valued polynomial.
    ///
    /// # Errors
    ///
    /// Returns [`PiecewiseError::TooFewKnots`], [`PiecewiseError::NonFiniteKnot`], [`PiecewiseError::NonMonotoneKnots`],
    /// [`PiecewiseError::BatchShapeTooLarge`], [`PiecewiseError::SizeOverflow`] or
    /// [`PiecewiseError::CoefficientLength`] when the declared shape is invalid.
    ///
    /// ```
    /// use tsci_interpolate::{Extrapolate, PPoly};
    ///
    /// let p = PPoly::new(vec![1.0, 2.0, 3.0, 4.0], 0, vec![0.0, 1.0, 2.0], &[2], Extrapolate::Disabled).unwrap();
    /// assert_eq!(p.eval(&[0.5, 1.5]), vec![1.0, 2.0, 3.0, 4.0]);
    /// ```
    pub fn new(
        coefficients: Vec<T>,
        degree: usize,
        knots: Vec<f64>,
        batch_shape: &[usize],
        extrapolate: Extrapolate,
    ) -> Result<Self, PiecewiseError> {
        let ascending = validate_knots(&knots, false)?;
        let batch_len = batch_len(batch_shape)?;
        let intervals = knots.len() - 1;
        let rows = degree
            .checked_add(1)
            .ok_or(PiecewiseError::SizeOverflow("coefficient"))?;
        let expected = rows
            .checked_mul(intervals)
            .and_then(|n| n.checked_mul(batch_len))
            .ok_or(PiecewiseError::SizeOverflow("coefficient"))?;
        if coefficients.len() != expected {
            return Err(PiecewiseError::CoefficientLength {
                actual: coefficients.len(),
                expected,
            });
        }
        Ok(Self {
            coefficients,
            packed_coefficients: OnceLock::new(),
            knots,
            degree,
            batch_shape: batch_shape.to_vec(),
            batch_len,
            ascending,
            extrapolate,
        })
    }

    /// Coefficients in row-major `[power, interval, batch...]` order.
    ///
    /// ```
    /// use tsci_interpolate::{Extrapolate, PPoly};
    ///
    /// let p = PPoly::new(vec![2.0, 1.0], 1, vec![0.0, 1.0], &[], Extrapolate::Enabled).unwrap();
    /// assert_eq!(p.coefficients(), &[2.0, 1.0]);
    /// ```
    pub fn coefficients(&self) -> &[T] {
        &self.coefficients
    }

    /// Breakpoints in traversal order; they may be increasing, decreasing or repeated.
    ///
    /// ```
    /// use tsci_interpolate::{Extrapolate, PPoly};
    ///
    /// let p = PPoly::new(vec![1.0], 0, vec![2.0, 1.0], &[], Extrapolate::Enabled).unwrap();
    /// assert_eq!(p.knots(), &[2.0, 1.0]);
    /// ```
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// Polynomial degree, with constants represented as degree zero.
    ///
    /// ```
    /// use tsci_interpolate::{Extrapolate, PPoly};
    ///
    /// let p = PPoly::new(vec![1.0, 2.0], 0, vec![0.0, 1.0, 2.0], &[], Extrapolate::Enabled).unwrap();
    /// assert_eq!(p.degree(), 0);
    /// ```
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Trailing value axes. Coefficients and values use the same batch shape.
    ///
    /// ```
    /// use tsci_interpolate::{Extrapolate, PPoly};
    ///
    /// let p = PPoly::new(vec![1.0, 2.0], 0, vec![0.0, 1.0], &[2], Extrapolate::Enabled).unwrap();
    /// assert_eq!(p.batch_shape(), &[2]);
    /// ```
    pub fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    /// Extrapolation policy used by evaluation and integration.
    ///
    /// ```
    /// use tsci_interpolate::{Extrapolate, PPoly};
    ///
    /// let p = PPoly::new(vec![1.0], 0, vec![0.0, 1.0], &[], Extrapolate::Disabled).unwrap();
    /// assert_eq!(p.extrapolate(), Extrapolate::Disabled);
    /// ```
    pub fn extrapolate(&self) -> Extrapolate {
        self.extrapolate
    }

    /// Evaluates each query point and returns values in row-major `[query, batch...]` order.
    ///
    /// For a disabled extrapolation policy, out-of-range queries return NaN. For periodic extrapolation, every query is wrapped
    /// into the full knot interval before interval lookup.
    ///
    /// Large evaluations (`query.len() >= 16` with at least 8 intervals) lazily populate an internal per-instance cache of
    /// interval-contiguous coefficients (`coefficients.len() * size_of::<T>()` bytes) owned by `self` and dropped with it.
    ///
    /// ```
    /// use tsci_interpolate::{Extrapolate, PPoly};
    ///
    /// let p = PPoly::new(vec![2.0, 1.0], 1, vec![0.0, 1.0], &[], Extrapolate::Enabled).unwrap();
    /// assert_eq!(p.eval(&[0.0, 0.5, 1.0]), vec![1.0, 2.0, 3.0]);
    /// ```
    pub fn eval(&self, query: &[f64]) -> Vec<T> {
        let output_len = query.len().saturating_mul(self.batch_len);
        if self.batch_len == 0 || query.is_empty() {
            return vec![T::zero(); output_len];
        }
        let mut output = Vec::with_capacity(output_len);
        let intervals = self.knots.len() - 1;
        let use_packed =
            self.packed_coefficients.get().is_some() || (query.len() >= 16 && intervals >= 8);
        let packed = if use_packed {
            Some(self.packed_coefficients())
        } else {
            None
        };
        if let Some(packed) = packed
            && self.ascending
            && self.batch_len == 1
            && self.extrapolate != Extrapolate::Periodic
        {
            match (self.extrapolate == Extrapolate::Disabled, self.degree == 3) {
                (false, true) => self.eval_fast_asc::<false, true>(query, packed, &mut output),
                (false, false) => self.eval_fast_asc::<false, false>(query, packed, &mut output),
                (true, true) => self.eval_fast_asc::<true, true>(query, packed, &mut output),
                (true, false) => self.eval_fast_asc::<true, false>(query, packed, &mut output),
            }
            if output.iter().any(|value| !value.is_finite()) {
                self.recover_eval_overflow(query, &mut output);
            }
            return output;
        }
        let mut prev_interval = 0usize;
        let mut misses = 0u8;
        let mut probe = 0u8;
        for &value in query {
            let x = if self.extrapolate == Extrapolate::Periodic {
                self.prepare_query(value)
            } else {
                value
            };
            let try_hint = misses < 8 || (probe & 31) == 0;
            probe = probe.wrapping_add(1);
            let Some((interval, hit)) = self.interval_index_hint(x, prev_interval, try_hint) else {
                output.extend(std::iter::repeat_n(T::from_real(f64::NAN), self.batch_len));
                continue;
            };
            misses = if hit { 0 } else { misses.saturating_add(1) };
            prev_interval = interval;
            let dx = x - self.knots[interval];
            if let Some(packed) = packed {
                if self.batch_len == 1 {
                    let k = self.degree + 1;
                    let base = interval * k;
                    output.push(Self::eval_packed_poly(&packed[base..base + k], dx));
                } else {
                    self.eval_interval_packed(packed, interval, dx, &mut output);
                }
            } else {
                for batch in 0..self.batch_len {
                    output.push(self.eval_interval(interval, batch, dx));
                }
            }
        }
        if output.iter().any(|value| !value.is_finite()) {
            self.recover_eval_overflow(query, &mut output);
        }
        output
    }

    /// Returns the piecewise derivative of the requested order; orders above the degree produce the zero polynomial.
    ///
    /// ```
    /// use tsci_interpolate::{Extrapolate, PPoly};
    ///
    /// let p = PPoly::new(vec![3.0, 2.0, 1.0], 2, vec![0.0, 1.0], &[], Extrapolate::Enabled).unwrap();
    /// assert_eq!(p.derivative(1).eval(&[0.0, 0.5]), vec![2.0, 5.0]);
    /// assert_eq!(p.derivative(3).eval(&[0.0]), vec![0.0]);
    /// ```
    pub fn derivative(&self, order: usize) -> Self {
        if order == 0 {
            return self.clone();
        }
        let intervals = self.knots.len() - 1;
        let stride = intervals * self.batch_len;
        let new_degree = self.degree.saturating_sub(order);
        let rows = new_degree + 1;
        let mut coefficients = vec![T::zero(); rows * stride];
        if order <= self.degree {
            for row in 0..rows {
                let exponent = self.degree - row;
                let factor = (0..order).fold(1.0, |value, index| value * (exponent - index) as f64);
                for i in 0..intervals {
                    for batch in 0..self.batch_len {
                        let index = row * stride + i * self.batch_len + batch;
                        coefficients[index] = self.coefficients[index] * T::from_real(factor);
                    }
                }
            }
        }
        Self {
            coefficients,
            packed_coefficients: OnceLock::new(),
            knots: self.knots.clone(),
            degree: new_degree,
            batch_shape: self.batch_shape.clone(),
            batch_len: self.batch_len,
            ascending: self.ascending,
            extrapolate: self.extrapolate,
        }
    }

    /// Returns a continuous antiderivative with value zero at the first knot in traversal order.
    ///
    /// The constants are accumulated from one interval to the next. A periodic polynomial's antiderivative uses disabled
    /// extrapolation because the integral is generally not periodic.
    ///
    /// # Errors
    ///
    /// Returns [`PiecewiseError::SizeOverflow`] if the increased coefficient shape cannot be represented.
    ///
    /// ```
    /// use tsci_interpolate::{Extrapolate, PPoly};
    ///
    /// let p = PPoly::new(vec![0.0, 0.0, 2.0, 2.0], 1, vec![0.0, 1.0, 2.0], &[], Extrapolate::Enabled).unwrap();
    /// let integral = p.antiderivative().unwrap();
    /// assert!((integral.eval(&[0.0, 1.0, 2.0])[2] - 4.0).abs() < 1e-14);
    /// ```
    pub fn antiderivative(&self) -> Result<Self, PiecewiseError> {
        let new_degree = self
            .degree
            .checked_add(1)
            .ok_or(PiecewiseError::SizeOverflow("antiderivative"))?;
        let rows = new_degree
            .checked_add(1)
            .ok_or(PiecewiseError::SizeOverflow("antiderivative"))?;
        let intervals = self.knots.len() - 1;
        let stride = intervals
            .checked_mul(self.batch_len)
            .ok_or(PiecewiseError::SizeOverflow("antiderivative"))?;
        let size = rows
            .checked_mul(stride)
            .ok_or(PiecewiseError::SizeOverflow("antiderivative"))?;
        let mut coefficients = vec![T::zero(); size];
        for batch in 0..self.batch_len {
            let mut offset = T::zero();
            for interval in 0..intervals {
                for row in 0..=self.degree {
                    let exponent = self.degree - row;
                    let old_index = row * stride + interval * self.batch_len + batch;
                    let new_index = row * stride + interval * self.batch_len + batch;
                    coefficients[new_index] =
                        self.coefficients[old_index].fdiv(T::from_real((exponent + 1) as f64));
                }
                coefficients[new_degree * stride + interval * self.batch_len + batch] = offset;
                let width = self.knots[interval + 1] - self.knots[interval];
                offset = offset + self.integral_interval(interval, batch, width);
            }
        }
        Ok(Self {
            coefficients,
            packed_coefficients: OnceLock::new(),
            knots: self.knots.clone(),
            degree: new_degree,
            batch_shape: self.batch_shape.clone(),
            batch_len: self.batch_len,
            ascending: self.ascending,
            extrapolate: if self.extrapolate == Extrapolate::Periodic {
                Extrapolate::Disabled
            } else {
                self.extrapolate
            },
        })
    }

    /// Integrates from `a` to `b`, returning one value per batch entry; reversing the bounds negates the result.
    ///
    /// Disabled extrapolation returns NaN if either bound is outside the knot interval. Periodic extrapolation accumulates
    /// complete periods and the remaining segment.
    ///
    /// ```
    /// use tsci_interpolate::{Extrapolate, PPoly};
    ///
    /// let p = PPoly::new(vec![2.0, 0.0], 1, vec![0.0, 1.0], &[], Extrapolate::Enabled).unwrap();
    /// assert!((p.integrate(0.0, 1.0)[0] - 1.0).abs() < 1e-14);
    /// assert!((p.integrate(1.0, 0.0)[0] + 1.0).abs() < 1e-14);
    /// ```
    pub fn integrate(&self, a: f64, b: f64) -> Vec<T> {
        if a.is_nan() || b.is_nan() {
            return std::iter::repeat_n(T::from_real(f64::NAN), self.batch_len).collect();
        }
        if self.extrapolate == Extrapolate::Periodic {
            return self.integrate_periodic(a, b);
        }
        self.integrate_nonperiodic(a, b)
    }

    fn prepare_query(&self, query: f64) -> f64 {
        if query.is_nan() || self.extrapolate != Extrapolate::Periodic {
            return query;
        }
        let first = self.knots[0];
        let last = self.knots[self.knots.len() - 1];
        if query == first {
            return first;
        }
        if query == last {
            return first;
        }
        if query >= first.min(last) && query <= first.max(last) {
            return query;
        }
        let period = (last - first).abs();
        if period == 0.0 || !period.is_finite() {
            return f64::NAN;
        }
        let first_residue = first.rem_euclid(period);
        let query_residue = query.rem_euclid(period);
        let offset = if self.ascending {
            (query_residue - first_residue).rem_euclid(period)
        } else {
            (first_residue - query_residue).rem_euclid(period)
        };
        if self.ascending {
            first + offset
        } else {
            first - offset
        }
    }

    fn packed_coefficients(&self) -> &[T] {
        self.packed_coefficients.get_or_init(|| {
            let intervals = self.knots.len() - 1;
            let k = self.degree + 1;
            let stride = intervals * self.batch_len;
            let mut packed = vec![T::zero(); self.coefficients.len()];
            if self.batch_len == 1 {
                for interval in 0..intervals {
                    let dst = &mut packed[interval * k..(interval + 1) * k];
                    for (row, entry) in dst.iter_mut().enumerate() {
                        *entry = self.coefficients[row * intervals + interval];
                    }
                }
            } else {
                for interval in 0..intervals {
                    for batch in 0..self.batch_len {
                        let base = (interval * self.batch_len + batch) * k;
                        let dst = &mut packed[base..base + k];
                        for (row, entry) in dst.iter_mut().enumerate() {
                            *entry =
                                self.coefficients[row * stride + interval * self.batch_len + batch];
                        }
                    }
                }
            }
            packed
        })
    }

    fn eval_fast_asc<const DISABLED: bool, const CUBIC: bool>(
        &self,
        query: &[f64],
        packed: &[T],
        output: &mut Vec<T>,
    ) {
        let knots = &self.knots;
        let intervals = knots.len() - 1;
        let k_first = knots[0];
        let k_last = knots[intervals];
        let k = if CUBIC { 4 } else { self.degree + 1 };
        let nan = T::from_real(f64::NAN);
        let mut prev = 0usize;
        let mut misses = 0u8;
        let mut probe = 0u8;
        for &x in query {
            if DISABLED {
                if !(x >= k_first && x <= k_last) {
                    output.push(nan);
                    continue;
                }
            } else if x.is_nan() {
                output.push(nan);
                continue;
            }
            let try_hint = misses < 8 || (probe & 31) == 0;
            probe = probe.wrapping_add(1);
            let mut interval = if try_hint {
                Self::hint_interval_asc(knots, intervals, x, prev)
            } else {
                None
            };
            if interval.is_some() {
                misses = 0;
            } else {
                misses = misses.saturating_add(1);
                let insertion = knots.partition_point(|&knot| knot <= x);
                interval = Some(insertion.saturating_sub(1).min(intervals - 1));
            }
            let interval = interval.unwrap_or(0);
            prev = interval;
            let dx_scalar = T::from_real(x - knots[interval]);
            let base = interval * k;
            let coefs = &packed[base..base + k];
            let value = if CUBIC {
                ((coefs[0] * dx_scalar + coefs[1]) * dx_scalar + coefs[2]) * dx_scalar + coefs[3]
            } else {
                let mut acc = coefs[0];
                for &coef in &coefs[1..] {
                    acc = acc * dx_scalar + coef;
                }
                acc
            };
            output.push(value);
        }
    }

    #[inline(always)]
    fn hint_interval_asc(
        knots: &[f64],
        intervals: usize,
        query: f64,
        prev: usize,
    ) -> Option<usize> {
        if prev + 1 < intervals {
            let k0 = knots[prev];
            let k2 = knots[prev + 2];
            if (query >= k0) & (query < k2) {
                let k1 = knots[prev + 1];
                if query < k1 {
                    return Some(prev);
                } else if k1 < k2 {
                    return Some(prev + 1);
                }
            }
        } else if (query >= knots[prev]) & (query < knots[prev + 1]) {
            return Some(prev);
        }
        None
    }

    #[inline]
    fn interval_index_hint(
        &self,
        query: f64,
        prev: usize,
        try_hint: bool,
    ) -> Option<(usize, bool)> {
        if query.is_nan() {
            return None;
        }
        let intervals = self.knots.len() - 1;
        if self.ascending {
            if self.extrapolate == Extrapolate::Disabled
                && (query < self.knots[0] || query > self.knots[intervals])
            {
                return None;
            }
            if try_hint
                && let Some(interval) = Self::hint_interval_asc(&self.knots, intervals, query, prev)
            {
                return Some((interval, true));
            }
            let insertion = self.knots.partition_point(|&knot| knot <= query);
            Some((insertion.saturating_sub(1).min(intervals - 1), false))
        } else {
            if self.extrapolate == Extrapolate::Disabled
                && (query > self.knots[0] || query < self.knots[intervals])
            {
                return None;
            }
            if try_hint {
                if prev + 1 < intervals {
                    let k0 = self.knots[prev];
                    let k2 = self.knots[prev + 2];
                    if (query <= k0) & (query > k2) {
                        let k1 = self.knots[prev + 1];
                        if query > k1 {
                            return Some((prev, true));
                        } else if k1 > k2 {
                            return Some((prev + 1, true));
                        }
                    }
                } else if (query <= self.knots[prev]) & (query > self.knots[prev + 1]) {
                    return Some((prev, true));
                }
            }
            let insertion = self.knots.partition_point(|&knot| knot >= query);
            Some((insertion.saturating_sub(1).min(intervals - 1), false))
        }
    }

    #[inline(always)]
    fn eval_packed_poly(coefs: &[T], dx: f64) -> T {
        let dx_scalar = T::from_real(dx);
        if coefs.len() == 4 {
            ((coefs[0] * dx_scalar + coefs[1]) * dx_scalar + coefs[2]) * dx_scalar + coefs[3]
        } else {
            let mut acc = coefs[0];
            for &coef in &coefs[1..] {
                acc = acc * dx_scalar + coef;
            }
            acc
        }
    }

    #[inline]
    fn eval_interval_packed(&self, packed: &[T], interval: usize, dx: f64, output: &mut Vec<T>) {
        let k = self.degree + 1;
        let mut base = interval * self.batch_len * k;
        for _ in 0..self.batch_len {
            output.push(Self::eval_packed_poly(&packed[base..base + k], dx));
            base += k;
        }
    }

    fn interval_index(&self, query: f64) -> Option<usize> {
        if query.is_nan() {
            return None;
        }
        let intervals = self.knots.len() - 1;
        if self.extrapolate == Extrapolate::Disabled
            && (query < self.knots[0].min(self.knots[self.knots.len() - 1])
                || query > self.knots[0].max(self.knots[self.knots.len() - 1]))
        {
            return None;
        }
        let insertion = if self.ascending {
            self.knots.partition_point(|&knot| knot <= query)
        } else {
            self.knots.partition_point(|&knot| knot >= query)
        };
        Some(insertion.saturating_sub(1).min(intervals - 1))
    }

    fn eval_interval(&self, interval: usize, batch: usize, dx: f64) -> T {
        let stride = (self.knots.len() - 1) * self.batch_len;
        let mut value = self.coefficients[interval * self.batch_len + batch];
        for row in 1..=self.degree {
            let coefficient = self.coefficients[row * stride + interval * self.batch_len + batch];
            value = value * T::from_real(dx) + coefficient;
        }
        value
    }

    #[cold]
    #[inline(never)]
    fn recover_eval_overflow(&self, query: &[f64], output: &mut [T]) {
        for (&query, row) in query.iter().zip(output.chunks_exact_mut(self.batch_len)) {
            if row.iter().all(|value| value.is_finite()) {
                continue;
            }
            let x = self.prepare_query(query);
            if !x.is_finite() {
                continue;
            }
            let Some(interval) = self.interval_index(x) else {
                continue;
            };
            for (batch, value) in row.iter_mut().enumerate() {
                if !value.is_finite() {
                    let recovered = self.eval_interval_fused(interval, batch, x);
                    if recovered.is_finite() {
                        *value = recovered;
                    }
                }
            }
        }
    }

    fn eval_interval_fused(&self, interval: usize, batch: usize, x: f64) -> T {
        let stride = (self.knots.len() - 1) * self.batch_len;
        let index = interval * self.batch_len + batch;
        let dx = x - self.knots[interval];
        let (distance, scale) = if dx.is_finite() {
            (dx, T::from_real(1.0))
        } else {
            // If subtraction overflowed, double the accumulator and use
            // half the distance. FMA also avoids overflow of the product
            // when the subsequent addition brings it back into range.
            (x * 0.5 - self.knots[interval] * 0.5, T::from_real(2.0))
        };
        let mut value = self.coefficients[index];
        for row in 1..=self.degree {
            value = (value * scale).mul_add_real(distance, self.coefficients[row * stride + index]);
        }
        value
    }

    fn integral_interval(&self, interval: usize, batch: usize, dx: f64) -> T {
        let stride = (self.knots.len() - 1) * self.batch_len;
        let mut value = self.coefficients[interval * self.batch_len + batch]
            .fdiv(T::from_real((self.degree + 1) as f64));
        for row in 1..=self.degree {
            let exponent = self.degree - row + 1;
            let coefficient = self.coefficients[row * stride + interval * self.batch_len + batch]
                .fdiv(T::from_real(exponent as f64));
            value = value * T::from_real(dx) + coefficient;
        }
        value * T::from_real(dx)
    }

    fn integral_interval_between(&self, interval: usize, batch: usize, left: f64, right: f64) -> T {
        let stride = (self.knots.len() - 1) * self.batch_len;
        // Coupled Horner evaluates the antiderivative divided difference without subtracting two large primitive values.
        let mut divided_difference = T::zero();
        let mut value_at_left = T::zero();
        for row in 0..=self.degree {
            divided_difference = divided_difference * T::from_real(right) + value_at_left;
            let coefficient = self.coefficients[row * stride + interval * self.batch_len + batch];
            let exponent = self.degree - row + 1;
            value_at_left = value_at_left * T::from_real(left)
                + coefficient.fdiv(T::from_real(exponent as f64));
        }
        divided_difference = divided_difference * T::from_real(right) + value_at_left;
        divided_difference * T::from_real(right - left)
    }

    fn integrate_nonperiodic(&self, a: f64, b: f64) -> Vec<T> {
        if b < a {
            return self
                .integrate_nonperiodic(b, a)
                .into_iter()
                .map(|value| -value)
                .collect();
        }
        let first = self.knots[0];
        let last = self.knots[self.knots.len() - 1];
        if self.extrapolate == Extrapolate::Disabled && (a < first.min(last) || b > first.max(last))
        {
            return vec![T::from_real(f64::NAN); self.batch_len];
        }
        if a == b {
            return vec![T::zero(); self.batch_len];
        }

        if self.ascending {
            let start = self.knots.partition_point(|&knot| knot <= a);
            let end = self.knots.partition_point(|&knot| knot < b);
            self.integrate_segments(a, self.knots[start..end].iter().copied(), b)
        } else {
            let start = self.knots.partition_point(|&knot| knot >= b);
            let end = self.knots.partition_point(|&knot| knot > a);
            self.integrate_segments(a, self.knots[start..end].iter().rev().copied(), b)
        }
    }

    fn integrate_segments(
        &self,
        mut left: f64,
        interior: impl IntoIterator<Item = f64>,
        end: f64,
    ) -> Vec<T> {
        let mut result = vec![T::zero(); self.batch_len];
        for right in interior.into_iter().chain(std::iter::once(end)) {
            if left == right {
                continue;
            }
            let probe = if self.ascending || (!right.is_finite() && left.is_finite()) {
                left
            } else {
                right
            };
            let Some(interval) = self.interval_index(probe) else {
                return vec![T::from_real(f64::NAN); self.batch_len];
            };
            let origin = self.knots[interval];
            for (batch, value) in result.iter_mut().enumerate() {
                *value = *value
                    + self.integral_interval_between(
                        interval,
                        batch,
                        left - origin,
                        right - origin,
                    );
            }
            left = right;
        }
        result
    }

    fn integrate_periodic(&self, a: f64, b: f64) -> Vec<T> {
        if a == b {
            return vec![T::zero(); self.batch_len];
        }
        if b < a {
            return self
                .integrate_periodic(b, a)
                .into_iter()
                .map(|value| -value)
                .collect();
        }
        let period = (self.knots[self.knots.len() - 1] - self.knots[0]).abs();
        let length = b - a;
        if period == 0.0 || !period.is_finite() || !length.is_finite() {
            return std::iter::repeat_n(T::from_real(f64::NAN), self.batch_len).collect();
        }
        let remainder = length % period;
        // Division can round up to an integer even when the exact remainder
        // is nearly a full period. Derive both parts from the same remainder.
        let whole_length = length - remainder;
        let cycles = (whole_length / period).round();
        let lower = self.knots[0].min(self.knots[self.knots.len() - 1]);
        let upper = self.knots[0].max(self.knots[self.knots.len() - 1]);
        let start = self.prepare_query(a);
        let distance_to_upper = upper - start;
        let partial = if remainder <= distance_to_upper {
            self.integrate_nonperiodic(start, start + remainder)
        } else {
            let mut first = self.integrate_nonperiodic(start, upper);
            let second = self.integrate_nonperiodic(lower, lower + (remainder - distance_to_upper));
            for (a, b) in first.iter_mut().zip(second) {
                *a = *a + b;
            }
            first
        };
        if cycles == 0.0 {
            return partial;
        }
        self.integrate_nonperiodic(lower, upper)
            .into_iter()
            .zip(partial)
            .map(|(whole, part)| {
                if cycles.is_finite() {
                    T::from_real(cycles) * whole + part
                } else {
                    (whole.fdiv(T::from_real(period))) * T::from_real(whole_length) + part
                }
            })
            .collect()
    }
}

impl PPoly<f64> {
    /// Finds real roots in traversal order, including SciPy's NaN marker for a zero polynomial on a nonzero-width interval.
    ///
    /// Linear and quadratic pieces use direct formulas. Higher-degree pieces use the eigenvalues of their companion matrices
    /// through `colmat`, then one Newton polishing step. Roots duplicated at a shared boundary are reported once.
    ///
    /// # Errors
    ///
    /// Returns [`PiecewiseError::BatchedRootsUnsupported`] for trailing batch axes, [`PiecewiseError::SizeOverflow`] if a
    /// companion matrix cannot be represented, or [`PiecewiseError::Linalg`] if the eigenvalue solve fails.
    ///
    /// ```
    /// use tsci_interpolate::{Extrapolate, PPoly};
    ///
    /// let p = PPoly::new(vec![1.0, -1.0, 0.16], 2, vec![0.0, 1.0], &[], Extrapolate::Disabled).unwrap();
    /// let roots = p.roots().unwrap();
    /// assert!((roots[0] - 0.2).abs() < 1e-14);
    /// assert!((roots[1] - 0.8).abs() < 1e-14);
    /// ```
    pub fn roots(&self) -> Result<Vec<f64>, PiecewiseError> {
        if !self.batch_shape.is_empty() {
            return Err(PiecewiseError::BatchedRootsUnsupported(
                self.batch_shape.clone(),
            ));
        }
        self.roots_for_batch(0)
    }

    /// Finds roots separately for every flattened batch entry, in traversal order.
    ///
    /// The output has one root vector for each entry of [`batch_shape`](PPoly::batch_shape), flattened in row-major order.
    /// For an unbatched polynomial it contains one vector, matching [`roots`](Self::roots).
    ///
    /// # Errors
    ///
    /// Returns [`PiecewiseError::SizeOverflow`] if a companion matrix cannot be represented, or
    /// [`PiecewiseError::Linalg`] if an eigenvalue solve fails.
    ///
    /// ```
    /// use tsci_interpolate::{Extrapolate, PPoly};
    ///
    /// // x^2 - 1 and x^2 - 4, with batch shape [2].
    /// let p = PPoly::new(vec![1.0, 1.0, 0.0, 0.0, -1.0, -4.0], 2, vec![0.0, 6.0], &[2], Extrapolate::Enabled).unwrap();
    /// let roots = p.roots_batched().unwrap();
    /// assert_eq!(roots.len(), 2);
    /// assert_eq!(roots[0], vec![-1.0, 1.0]);
    /// assert_eq!(roots[1], vec![-2.0, 2.0]);
    /// ```
    pub fn roots_batched(&self) -> Result<Vec<Vec<f64>>, PiecewiseError> {
        (0..self.batch_len)
            .map(|batch| self.roots_for_batch(batch))
            .collect()
    }

    fn roots_for_batch(&self, batch: usize) -> Result<Vec<f64>, PiecewiseError> {
        let intervals = self.knots.len() - 1;
        let stride = intervals * self.batch_len;
        let mut roots = Vec::new();
        let mut coefficients = Vec::with_capacity(self.degree + 1);
        let mut local_roots = Vec::new();
        let mut in_interval = Vec::new();
        let mut companion = Vec::new();
        let mut solver = None;
        for interval in 0..intervals {
            coefficients.clear();
            coefficients
                .extend((0..=self.degree).map(|row| {
                    self.coefficients[row * stride + interval * self.batch_len + batch]
                }));
            let width = self.knots[interval + 1] - self.knots[interval];
            let first_nonzero = coefficients.iter().position(|&value| value != 0.0);
            if first_nonzero.is_none() {
                let start = self.knots[interval];
                if roots.last() != Some(&start) {
                    roots.push(start);
                }
                if width != 0.0 {
                    roots.push(f64::NAN);
                }
            } else {
                polynomial_roots(
                    &coefficients[first_nonzero.unwrap_or(0)..],
                    &mut local_roots,
                    &mut companion,
                    &mut solver,
                )?;
                let (mut low, mut high) = (width.min(0.0), width.max(0.0));
                if width != 0.0 && self.extrapolate == Extrapolate::Enabled {
                    if intervals == 1 {
                        low = f64::NEG_INFINITY;
                        high = f64::INFINITY;
                    } else {
                        if interval == 0 {
                            if width > 0.0 {
                                low = f64::NEG_INFINITY;
                            } else {
                                high = f64::INFINITY;
                            }
                        }
                        if interval + 1 == intervals {
                            if width > 0.0 {
                                high = f64::INFINITY;
                            } else {
                                low = f64::NEG_INFINITY;
                            }
                        }
                    }
                }
                in_interval.clear();
                in_interval.extend(
                    local_roots
                        .iter()
                        .filter(|root| root.re.is_finite() && root.im.is_finite())
                        .filter(|root| root.im == 0.0)
                        .filter_map(|root| {
                            if root.re < low || root.re > high {
                                None
                            } else {
                                Some(self.knots[interval] + root.re)
                            }
                        }),
                );
                in_interval.sort_by(f64::total_cmp);
                if !self.ascending {
                    in_interval.reverse();
                }
                for &root in &in_interval {
                    if roots
                        .last()
                        .is_some_and(|previous: &f64| previous.is_finite() && *previous == root)
                    {
                        continue;
                    }
                    roots.push(root);
                }
            }

            let mut next = interval + 1;
            while next < intervals && self.knots[next + 1] == self.knots[next] {
                next += 1;
            }
            if width != 0.0 && next < intervals && self.knots[interval + 1] == self.knots[next] {
                let left = self.eval_interval(interval, batch, width);
                let right = self.eval_interval(next, batch, 0.0);
                if (left > 0.0 && right < 0.0) || (left < 0.0 && right > 0.0) {
                    let knot = self.knots[interval + 1];
                    if !roots.last().is_some_and(|previous| *previous == knot) {
                        roots.push(knot);
                    }
                }
            }
        }
        Ok(roots)
    }
}

fn polynomial_roots(
    descending: &[f64],
    roots: &mut Vec<c64>,
    companion: &mut Vec<f64>,
    solver: &mut Option<RealEigenvalues>,
) -> Result<(), PiecewiseError> {
    let degree = descending.len() - 1;
    roots.clear();
    match degree {
        0 => {}
        1 => roots.push(Complex::new(-descending[1] / descending[0], 0.0)),
        2 => quadratic_roots(descending[0], descending[1], descending[2], roots),
        _ => {
            let size = degree
                .checked_mul(degree)
                .ok_or(PiecewiseError::SizeOverflow("companion matrix"))?;
            companion.resize(size, 0.0);
            companion.fill(0.0);
            for (column, &coefficient) in companion.chunks_exact_mut(degree).zip(&descending[1..]) {
                column[0] = -coefficient / descending[0];
            }
            for column in 0..degree - 1 {
                companion[column * degree + column + 1] = 1.0;
            }
            if solver
                .as_ref()
                .is_some_and(|workspace| workspace.order() != degree)
            {
                *solver = None;
            }
            solver
                .get_or_insert_with(|| RealEigenvalues::new(degree))
                .compute(companion, roots)?;
            for root in roots {
                let value = evaluate_complex(descending, *root);
                let derivative = evaluate_derivative_complex(descending, *root);
                if value.is_finite()
                    && derivative.is_finite()
                    && derivative != Complex::new(0.0, 0.0)
                {
                    let polished = *root - cdiv(value, derivative);
                    if polished.is_finite() {
                        *root = polished;
                    }
                }
            }
        }
    }
    Ok(())
}

fn quadratic_roots(a: f64, b: f64, c: f64, roots: &mut Vec<c64>) {
    let scale = a.abs().max(b.abs()).max(c.abs());
    if scale == 0.0 {
        return;
    }
    let (a, b, c) = (a / scale, b / scale, c / scale);
    let discriminant = b.mul_add(b, -4.0 * a * c);
    if discriminant < 0.0 {
        return;
    }
    let root = discriminant.sqrt();
    let q = -0.5 * (b + b.signum() * root);
    if q == 0.0 {
        roots.push(Complex::new(-b / (2.0 * a), 0.0));
    } else {
        roots.extend([Complex::new(q / a, 0.0), Complex::new(c / q, 0.0)]);
    }
}

fn evaluate_complex(coefficients: &[f64], x: c64) -> c64 {
    let mut value = Complex::new(coefficients[0], 0.0);
    for &coefficient in &coefficients[1..] {
        value = value * x + coefficient;
    }
    value
}

fn evaluate_derivative_complex(coefficients: &[f64], x: c64) -> c64 {
    let degree = coefficients.len() - 1;
    let mut value = Complex::new(coefficients[0] * degree as f64, 0.0);
    for (row, &coefficient) in coefficients[1..degree].iter().enumerate() {
        value = value * x + coefficient * (degree - row - 1) as f64;
    }
    value
}
