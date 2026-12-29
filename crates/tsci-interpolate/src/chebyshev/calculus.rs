//! Derivative, antiderivative and definite integral of a series.
//!
//! The recurrences are those of chebfun's `@chebtech/diff.m`, `cumsum.m` and `sum.m` (BSD-3-Clause,
//! `LICENSE-BSD-3-Clause-chebfun`, commit `7574c77680d7e82b79626300bf255498271a72df`), with the factor `(b - a)/2` of the interval.

use super::grid::{checked_byte_len, finite};
use super::scaled::Scaled;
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
        if order == 0 {
            return Ok(self.with_coefficients(self.coefficients.clone()));
        }
        let _ = checked_byte_len::<Scaled<T>>(self.coefficients.len(), "derivative work buffer")?;
        let hw = self.interval.half_width_scaled();
        let mut c: Vec<Scaled<T>> = self
            .coefficients
            .iter()
            .copied()
            .map(Scaled::from_scalar)
            .collect();
        for _ in 0..order {
            let (batch, n) = (self.batch, c.len() / self.batch - 1);
            // c'_{k-1} = c'_{k+1} + 2 k c_k, with c'_0 halved immediately to avoid (c_1 / 2) * 4 overflowing before halving;
            // the interval adds the factor 2 / (b - a) = 1 / half_width
            let count = n.checked_mul(batch).ok_or(ChebyshevError::SizeOverflow {
                subject: "derivative coefficients",
                max_bytes: isize::MAX as usize,
            })?;
            let _ = checked_byte_len::<T>(count, "derivative coefficients")?;
            let len = checked_byte_len::<Scaled<T>>(count, "derivative coefficients")?;
            let mut d = vec![Scaled::<T>::ZERO; len];
            for k in (2..=n).rev() {
                for i in 0..batch {
                    let step = c[k * batch + i].div_scaled(hw);
                    let mut value = step.mul_real(2.0 * k as f64);
                    if k + 1 < n {
                        value = value.add(d[(k + 1) * batch + i]);
                    }
                    d[(k - 1) * batch + i] = value;
                }
            }
            for i in 0..batch {
                let mut value = c[batch + i].div_scaled(hw);
                if 2 < n {
                    value = value.add(d[2 * batch + i].mul_real(0.5));
                }
                d[i] = value;
            }
            c = d;
        }
        let out: Vec<T> = c.into_iter().map(Scaled::to_scalar).collect();
        Ok(self.with_coefficients(finite(out, "derivative")?))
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
        let work_len = checked_byte_len::<Scaled<T>>(total, "antiderivative coefficients")?;
        let width = self.interval.width_scaled();
        let c = |k: usize, i: usize| {
            if k <= n {
                Scaled::<T>::from_scalar(self.coefficients[k * batch + i])
            } else {
                Scaled::<T>::ZERO
            }
        };
        let mut work = vec![Scaled::<T>::ZERO; work_len];
        for i in 0..batch {
            let mut at_left_end = Scaled::<T>::ZERO;
            for k in 1..=n + 1 {
                // b_k = (c_{k-1} - c_{k+1}) / (2 k), with c_0 counted twice, times (b - a) / 2
                let doubled = if k == 1 { 2.0 } else { 1.0 };
                let difference = c(k - 1, i).mul_real(doubled).sub(c(k + 1, i));
                let b = difference.mul_real(0.25 / k as f64).mul_scaled(width);
                work[k * batch + i] = b;
                at_left_end = if k % 2 == 0 {
                    at_left_end.add(b)
                } else {
                    at_left_end.sub(b)
                };
            }
            work[i] = at_left_end.neg();
        }
        let mut out = Vec::with_capacity(len);
        out.extend(work.into_iter().map(Scaled::to_scalar));
        Ok(self.with_coefficients(finite(out, "antiderivative")?))
    }

    /// The definite integral over `[a, b]`, one value per batch entry.
    ///
    /// For a series from [`interpolate`](Self::interpolate) or [`from_values`](Self::from_values) this is Clenshaw-Curtis
    /// quadrature on its points.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::NonFiniteResult`] if the integral overflows, and
    /// [`ChebyshevError::SizeOverflow`] if the work buffer exceeds the host allocation limit.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeries;
    ///
    /// let f = ChebyshevSeries::interpolate(f64::exp, 0.0, 1.0, 16).unwrap();
    /// assert!((f.integral().unwrap()[0] - (1.0_f64.exp() - 1.0)).abs() < 1e-15);
    /// ```
    pub fn integral(&self) -> Result<Vec<T>, ChebyshevError> {
        let sum_len = checked_byte_len::<Scaled<T>>(self.batch, "integral work buffer")?;
        // the integral of T_k over [-1, 1] is 2 / (1 - k^2) for even k; the interval adds (b - a) / 2
        let width = self.interval.width_scaled();
        let mut sums = vec![Scaled::<T>::ZERO; sum_len];
        // contraction-kernel-ok: Clenshaw-Curtis weight accumulation uses Scaled<T> extended-exponent arithmetic to avoid
        // subnormal underflow and intermediate overflow before interval-width scaling; colmat's matmul operates only on f64/c64.
        for k in (0..=self.degree()).step_by(2) {
            let k2 = (k as f64) * (k as f64);
            let weight = 1.0 / (1.0 - k2);
            let row = &self.coefficients[k * self.batch..(k + 1) * self.batch];
            for (acc, &c) in sums.iter_mut().zip(row) {
                *acc = acc.add(Scaled::<T>::from_scalar(c).mul_real(weight));
            }
        }
        let scaled: Vec<T> = sums
            .into_iter()
            .map(|v| v.mul_scaled(width).to_scalar())
            .collect();
        finite(scaled, "integral")
    }
}
