//! Derivative, antiderivative and definite integral of a series.
//!
//! The recurrences are those of chebfun's `@chebtech/diff.m`, `cumsum.m` and `sum.m` (BSD-3-Clause,
//! `LICENSE-BSD-3-Clause-chebfun`, commit `7574c77680d7e82b79626300bf255498271a72df`), with the factor `(b - a)/2` of the interval.

use super::grid::{checked_byte_len, finite};
use super::{ChebyshevError, ChebyshevSeries};
use crate::Scalar;

impl<T: Scalar> ChebyshevSeries<T> {
    /// The derivative of the given order as a new series; order 0 is a copy.
    ///
    /// An order above the degree gives the zero series of degree 0. Each order multiplies the error of the coefficients by up
    /// to `degree^2`, most of it near the ends of the interval.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::NonFiniteResult`] if a coefficient overflows, which needs a very short interval or very
    /// large values, and [`ChebyshevError::SizeOverflow`] if the output buffer exceeds the host allocation limit.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeries;
    ///
    /// let cube = ChebyshevSeries::interpolate(|x: f64| x.powi(3), 0.0, 2.0, 3).unwrap();
    /// let second = cube.derivative(2).unwrap(); // 6 x
    /// assert_eq!(second.degree(), 1);
    /// assert!((second.eval(&[1.5]).unwrap()[0] - 9.0).abs() < 1e-13);
    /// ```
    pub fn derivative(&self, order: usize) -> Result<Self, ChebyshevError> {
        if order > self.degree() {
            return Ok(self.with_coefficients(vec![T::zero(); self.batch]));
        }
        let mut c = self.coefficients.clone();
        for _ in 0..order {
            let (batch, n) = (self.batch, c.len() / self.batch - 1);
            // c'_{k-1} = c'_{k+1} + 2 k c_k, with c'_0 halved immediately to avoid (c_1 / 2) * 4 overflowing before halving;
            // the interval adds the factor 2 / (b - a) = 1 / half_width
            let len = checked_byte_len::<T>(
                n.checked_mul(batch).ok_or(ChebyshevError::SizeOverflow {
                    subject: "derivative coefficients",
                    max_bytes: isize::MAX as usize,
                })?,
                "derivative coefficients",
            )?;
            let mut d = vec![T::zero(); len];
            for k in (2..=n).rev() {
                for i in 0..batch {
                    let step = self.interval.over_half_width(c[k * batch + i]);
                    let mut value = step * T::from_real(2.0 * k as f64);
                    if k + 1 < n {
                        value = value + d[(k + 1) * batch + i];
                    }
                    d[(k - 1) * batch + i] = value;
                }
            }
            for i in 0..batch {
                let mut value = self.interval.over_half_width(c[batch + i]);
                if 2 < n {
                    value = value + d[2 * batch + i] * T::from_real(0.5);
                }
                d[i] = value;
            }
            c = finite(d, "derivative")?;
        }
        Ok(self.with_coefficients(c))
    }

    /// The antiderivative that is zero at the left end `a`, as a new series of one degree more.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::NonFiniteResult`] if a coefficient overflows, and [`ChebyshevError::SizeOverflow`] if the
    /// output buffer exceeds the host allocation limit.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeries;
    ///
    /// let f = ChebyshevSeries::interpolate(|x: f64| 3.0 * x * x, 1.0, 2.0, 2).unwrap();
    /// let integral = f.antiderivative().unwrap(); // x^3 - 1
    /// let y = integral.eval(&[1.0, 1.5, 2.0]).unwrap();
    /// for (got, want) in y.iter().zip([0.0, 2.375, 7.0]) {
    ///     assert!((got - want).abs() < 1e-14);
    /// }
    /// ```
    pub fn antiderivative(&self) -> Result<Self, ChebyshevError> {
        let (batch, n) = (self.batch, self.degree());
        let rows = n.checked_add(2).ok_or(ChebyshevError::SizeOverflow {
            subject: "antiderivative coefficients",
            max_bytes: isize::MAX as usize,
        })?;
        let total = rows
            .checked_mul(batch)
            .ok_or(ChebyshevError::SizeOverflow {
                subject: "antiderivative coefficients",
                max_bytes: isize::MAX as usize,
            })?;
        let len = checked_byte_len::<T>(total, "antiderivative coefficients")?;
        let c = |k: usize, i: usize| {
            if k <= n {
                self.coefficients[k * batch + i]
            } else {
                T::zero()
            }
        };
        let mut out = vec![T::zero(); len];
        for i in 0..batch {
            let mut at_left_end = T::zero();
            for k in 1..=n + 1 {
                // b_k = (c_{k-1} - c_{k+1}) / (2 k), with c_0 counted twice, times (b - a) / 2
                let doubled = if k == 1 { 2.0 } else { 1.0 };
                let difference = c(k - 1, i) * T::from_real(doubled) - c(k + 1, i);
                let b = self
                    .interval
                    .times_width(difference * T::from_real(0.25 / k as f64));
                out[k * batch + i] = b;
                at_left_end = if k % 2 == 0 {
                    at_left_end + b
                } else {
                    at_left_end - b
                };
            }
            out[i] = -at_left_end;
        }
        Ok(self.with_coefficients(finite(out, "antiderivative")?))
    }

    /// The definite integral over `[a, b]`, one value per batch entry.
    ///
    /// For a series from [`interpolate`](Self::interpolate) or [`from_values`](Self::from_values) this is Clenshaw-Curtis
    /// quadrature on its points.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::NonFiniteResult`] if the integral overflows.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeries;
    ///
    /// let f = ChebyshevSeries::interpolate(f64::exp, 0.0, 1.0, 16).unwrap();
    /// assert!((f.integral().unwrap()[0] - (1.0_f64.exp() - 1.0)).abs() < 1e-15);
    /// ```
    pub fn integral(&self) -> Result<Vec<T>, ChebyshevError> {
        // the integral of T_k over [-1, 1] is 2 / (1 - k^2) for even k; the interval adds (b - a) / 2
        let weights: Vec<T> = (0..=self.degree())
            .map(|k| {
                let k2 = (k as f64) * (k as f64);
                T::from_real(if k % 2 == 0 { 1.0 / (1.0 - k2) } else { 0.0 })
            })
            .collect();
        let sums = T::matmul(&self.coefficients, self.batch, weights.len(), &weights, 1);
        let scaled = sums.into_iter().map(|v| self.interval.times_width(v));
        finite(scaled.collect(), "integral")
    }
}
