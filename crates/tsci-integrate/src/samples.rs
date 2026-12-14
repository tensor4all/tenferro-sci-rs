//! Sample-based numerical integration routines ported from SciPy.
//!
//! Ported from SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/integrate/_quadrature.py` (`trapezoid`, `cumulative_trapezoid`,
//! `_basic_simpson`, `simpson`, `_cumulatively_sum_simpson_integrals`,
//! `_cumulative_simpson_equal_intervals`, `_cumulative_simpson_unequal_intervals`,
//! `cumulative_simpson`, `romb`).
//!
//! Even-`N` `simpson` and `cumulative_simpson` follow Kenneth V. Cartwright,
//! "Simpson's Rule Cumulative Integration with MS Excel and Irregularly-spaced
//! Data," *Journal of Mathematical Sciences and Mathematics Education* 12(2), 1–9
//! (2017), equations (8) and (10).

use crate::IntegrateError;

/// Sample spacing along the 1-D integration axis.
///
/// Matches SciPy's mutually exclusive `dx` (uniform step, default `1.0`) and
/// `x` (explicit sample coordinates) arguments.
///
/// ```
/// use tsci_integrate::{trapezoid, SampleSpacing};
///
/// assert_eq!(SampleSpacing::default(), SampleSpacing::Uniform(1.0));
/// let area = trapezoid(&[1.0, 2.0, 3.0], SampleSpacing::Uniform(2.0)).unwrap();
/// assert!((area - 8.0).abs() < 1e-14);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SampleSpacing<'a> {
    /// Uniform spacing `dx` between consecutive samples.
    Uniform(f64),
    /// Explicit sample coordinates `x` with `x.len() == y.len()`.
    Points(&'a [f64]),
}

impl Default for SampleSpacing<'_> {
    fn default() -> Self {
        Self::Uniform(1.0)
    }
}

fn validate_spacing_len(y_len: usize, spacing: SampleSpacing<'_>) -> Result<(), IntegrateError> {
    if let SampleSpacing::Points(x) = spacing
        && x.len() != y_len
    {
        return Err(IntegrateError::LengthMismatch {
            y_len,
            x_len: x.len(),
        });
    }
    Ok(())
}

/// Integrate `y` along 1-D samples using the composite trapezoidal rule.
///
/// If [`SampleSpacing::Points`] is given, integration follows the elements of `x`
/// in sequence without sorting (allowing decreasing or parametric curves). For
/// fewer than two samples (`y.len() < 2`), the integral is `0.0`.
///
/// # Errors
///
/// Returns [`IntegrateError::LengthMismatch`] if [`SampleSpacing::Points`] is
/// given with `x.len() != y.len()`.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{trapezoid, SampleSpacing};
///
/// let integral = trapezoid(&[1.0, 2.0, 3.0], SampleSpacing::Points(&[4.0, 6.0, 8.0])).unwrap();
/// assert!((integral - 8.0).abs() < 1e-14);
/// ```
pub fn trapezoid(y: &[f64], spacing: SampleSpacing<'_>) -> Result<f64, IntegrateError> {
    validate_spacing_len(y.len(), spacing)?;
    if y.len() < 2 {
        return Ok(0.0);
    }

    let mut sum = 0.0;
    match spacing {
        SampleSpacing::Uniform(dx) => {
            // contraction-kernel-ok: 1-D elementwise trapezoidal stencil reduction; not a matrix contraction or linear solve.
            for pair in y.windows(2) {
                sum += dx * (pair[1] + pair[0]) / 2.0;
            }
        }
        SampleSpacing::Points(x) => {
            // contraction-kernel-ok: 1-D elementwise trapezoidal stencil reduction; not a matrix contraction or linear solve.
            for (y_pair, x_pair) in y.windows(2).zip(x.windows(2)) {
                sum += (x_pair[1] - x_pair[0]) * (y_pair[1] + y_pair[0]) / 2.0;
            }
        }
    }
    Ok(sum)
}

/// Cumulatively integrate `y` using the composite trapezoidal rule.
///
/// When `initial` is `None`, the returned vector has length `y.len() - 1`.
/// When `initial` is `Some(0.0)`, `0.0` is prepended and the returned vector has
/// length `y.len()`.
///
/// # Errors
///
/// - [`IntegrateError::EmptyInput`] if `y` is empty.
/// - [`IntegrateError::LengthMismatch`] if [`SampleSpacing::Points`] is given
///   with `x.len() != y.len()`.
/// - [`IntegrateError::InvalidInitial`] if `initial` is `Some(v)` with `v != 0.0`
///   (including `NaN`), matching SciPy's restriction.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{cumulative_trapezoid, SampleSpacing};
///
/// let x = [-2.0, -1.0, 0.0, 1.0, 2.0];
/// let res = cumulative_trapezoid(&x, SampleSpacing::Points(&x), Some(0.0)).unwrap();
/// assert_eq!(res, vec![0.0, -1.5, -2.0, -1.5, 0.0]);
/// ```
pub fn cumulative_trapezoid(
    y: &[f64],
    spacing: SampleSpacing<'_>,
    initial: Option<f64>,
) -> Result<Vec<f64>, IntegrateError> {
    if y.is_empty() {
        return Err(IntegrateError::EmptyInput);
    }
    validate_spacing_len(y.len(), spacing)?;
    if let Some(value) = initial
        && value != 0.0
    {
        return Err(IntegrateError::InvalidInitial { value });
    }

    let capacity = if initial.is_some() {
        y.len()
    } else {
        y.len() - 1
    };
    let mut out = Vec::with_capacity(capacity);
    if let Some(init) = initial {
        out.push(init);
    }

    let mut acc = 0.0;
    match spacing {
        SampleSpacing::Uniform(dx) => {
            for pair in y.windows(2) {
                acc += dx * (pair[1] + pair[0]) / 2.0;
                out.push(acc);
            }
        }
        SampleSpacing::Points(x) => {
            for (y_pair, x_pair) in y.windows(2).zip(x.windows(2)) {
                acc += (x_pair[1] - x_pair[0]) * (y_pair[1] + y_pair[0]) / 2.0;
                out.push(acc);
            }
        }
    }
    Ok(out)
}

/// Composite Simpson's 1/3 rule over an odd number of points `y[0..count]` (`count >= 3`).
fn basic_simpson(y: &[f64], count: usize, spacing: SampleSpacing<'_>) -> f64 {
    debug_assert!(count >= 3 && count % 2 == 1 && count <= y.len());
    let mut sum = 0.0;
    let mut i = 0;
    match spacing {
        SampleSpacing::Uniform(dx) => {
            // contraction-kernel-ok: 1-D elementwise Simpson 3-point stencil reduction; not a matrix contraction or linear solve.
            while i + 2 < count {
                sum += y[i] + 4.0 * y[i + 1] + y[i + 2];
                i += 2;
            }
            sum * (dx / 3.0)
        }
        SampleSpacing::Points(x) => {
            // contraction-kernel-ok: 1-D elementwise non-uniform Simpson 3-point stencil reduction; not a matrix contraction or linear solve.
            while i + 2 < count {
                let h0 = x[i + 1] - x[i];
                let h1 = x[i + 2] - x[i + 1];
                let hsum = h0 + h1;
                let hprod = h0 * h1;
                let h0divh1 = if h1 != 0.0 { h0 / h1 } else { 0.0 };
                let inv_h0divh1 = if h0divh1 != 0.0 { 1.0 / h0divh1 } else { 0.0 };
                let hsum_div_hprod = if hprod != 0.0 { hsum / hprod } else { 0.0 };
                let term = (hsum / 6.0)
                    * (y[i] * (2.0 - inv_h0divh1)
                        + y[i + 1] * (hsum * hsum_div_hprod)
                        + y[i + 2] * (2.0 - h0divh1));
                sum += term;
                i += 2;
            }
            sum
        }
    }
}

/// Integrate `y` using the composite Simpson's rule with Cartwright's even-`N`
/// correction.
///
/// - For `N = 1`, returns `0.0`.
/// - For `N = 2`, falls back to a single trapezoid.
/// - For odd `N >= 3`, applies composite Simpson's 1/3 rule (exact for polynomials
///   of degree at most 3 on uniform spacing, and degree at most 2 on non-uniform
///   spacing).
/// - For even `N >= 4`, applies composite Simpson's rule on the first `N - 1`
///   points plus Cartwright's parabolic correction on the final subinterval,
///   matching SciPy 1.11+ / 1.16.3.
///
/// # Errors
///
/// - [`IntegrateError::EmptyInput`] if `y` is empty.
/// - [`IntegrateError::LengthMismatch`] if [`SampleSpacing::Points`] is given
///   with `x.len() != y.len()`.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{simpson, SampleSpacing};
///
/// let x = [1.0, 2.0, 4.0, 8.0];
/// let y: Vec<f64> = x.iter().map(|&t| t * t).collect();
/// let integral = simpson(&y, SampleSpacing::Points(&x)).unwrap();
/// assert!((integral - (511.0 / 3.0)).abs() < 1e-13);
/// ```
pub fn simpson(y: &[f64], spacing: SampleSpacing<'_>) -> Result<f64, IntegrateError> {
    if y.is_empty() {
        return Err(IntegrateError::EmptyInput);
    }
    validate_spacing_len(y.len(), spacing)?;

    let n = y.len();
    if n == 1 {
        return Ok(0.0);
    }
    if n == 2 {
        let d = match spacing {
            SampleSpacing::Uniform(dx) => dx,
            SampleSpacing::Points(x) => x[1] - x[0],
        };
        return Ok(0.5 * d * (y[1] + y[0]));
    }
    if n % 2 == 1 {
        return Ok(basic_simpson(y, n, spacing));
    }

    // Even N >= 4: composite Simpson on the first N - 1 points plus Cartwright's
    // correction for the final interval [x_{N-2}, x_{N-1}] using {x_{N-3}, x_{N-2}, x_{N-1}}.
    let mut result = basic_simpson(y, n - 1, spacing);
    let (h0, h1) = match spacing {
        SampleSpacing::Uniform(dx) => (dx, dx),
        SampleSpacing::Points(x) => (x[n - 2] - x[n - 3], x[n - 1] - x[n - 2]),
    };

    let den_alpha = 6.0 * (h1 + h0);
    let alpha = if den_alpha != 0.0 {
        (2.0 * h1 * h1 + 3.0 * h0 * h1) / den_alpha
    } else {
        0.0
    };

    let den_beta = 6.0 * h0;
    let beta = if den_beta != 0.0 {
        (h1 * h1 + 3.0 * h0 * h1) / den_beta
    } else {
        0.0
    };

    let den_eta = 6.0 * h0 * (h0 + h1);
    let eta = if den_eta != 0.0 {
        (h1 * h1 * h1) / den_eta
    } else {
        0.0
    };

    result += alpha * y[n - 1] + beta * y[n - 2] - eta * y[n - 3];
    Ok(result)
}

#[inline]
fn simpson_subinterval_equal(f1: f64, f2: f64, f3: f64, d: f64) -> f64 {
    // Cartwright (2017), equation (10).
    d / 3.0 * (5.0 * f1 / 4.0 + 2.0 * f2 - f3 / 4.0)
}

#[inline]
fn simpson_subinterval_unequal(f1: f64, f2: f64, f3: f64, x21: f64, x32: f64) -> f64 {
    // Cartwright (2017), equation (8).
    let x31 = x21 + x32;
    let x21_x31 = x21 / x31;
    let x21_x32 = x21 / x32;
    let x21x21_x31x32 = x21_x31 * x21_x32;
    let coeff1 = 3.0 - x21_x31;
    let coeff2 = 3.0 + x21x21_x31x32 + x21_x31;
    let coeff3 = -x21x21_x31x32;
    (x21 / 6.0) * (coeff1 * f1 + coeff2 * f2 + coeff3 * f3)
}

/// Cumulatively integrate `y` using the composite Simpson's 1/3 rule.
///
/// For `y.len() < 3`, Simpson's rule is not defined and the subintervals are
/// computed with [`cumulative_trapezoid`]. When `initial` is `Some(v)`, `v` is
/// added to every cumulative integral and prepended to the output (giving length
/// `y.len()`); when `initial` is `None`, the output has length `y.len() - 1`.
///
/// # Errors
///
/// - [`IntegrateError::EmptyInput`] if `y` is empty.
/// - [`IntegrateError::LengthMismatch`] if [`SampleSpacing::Points`] is given
///   with `x.len() != y.len()`.
/// - [`IntegrateError::NotStrictlyIncreasing`] if `y.len() >= 3` and
///   [`SampleSpacing::Points`] has any adjacent pair with `!(x[i + 1] - x[i] > 0.0)`.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{cumulative_simpson, SampleSpacing};
///
/// let x = [0.0, 1.0, 2.0, 3.0];
/// let y: Vec<f64> = x.iter().map(|&t| t * t).collect();
/// let res = cumulative_simpson(&y, SampleSpacing::Points(&x), Some(0.0)).unwrap();
/// assert!((res[3] - 9.0).abs() < 1e-13);
/// ```
pub fn cumulative_simpson(
    y: &[f64],
    spacing: SampleSpacing<'_>,
    initial: Option<f64>,
) -> Result<Vec<f64>, IntegrateError> {
    if y.is_empty() {
        return Err(IntegrateError::EmptyInput);
    }
    validate_spacing_len(y.len(), spacing)?;

    let n = y.len();
    if n < 3 {
        let mut res = cumulative_trapezoid(y, spacing, None)?;
        if let Some(init) = initial {
            let mut out = Vec::with_capacity(n);
            out.push(init);
            for v in res.drain(..) {
                out.push(v + init);
            }
            return Ok(out);
        }
        return Ok(res);
    }

    if let SampleSpacing::Points(x) = spacing {
        for i in 0..n - 1 {
            let d = x[i + 1] - x[i];
            if d <= 0.0 || d.is_nan() {
                return Err(IntegrateError::NotStrictlyIncreasing {
                    index: i + 1,
                    previous: x[i],
                    current: x[i + 1],
                });
            }
        }
    }

    let capacity = if initial.is_some() { n } else { n - 1 };
    let mut out = Vec::with_capacity(capacity);
    if let Some(init) = initial {
        out.push(init);
    }

    let push_value = |out: &mut Vec<f64>, acc: f64| match initial {
        Some(init) => out.push(acc + init),
        None => out.push(acc),
    };

    let mut acc = 0.0;
    let mut k = 0;
    match spacing {
        SampleSpacing::Uniform(dx) => {
            while k + 2 < n {
                let left = simpson_subinterval_equal(y[k], y[k + 1], y[k + 2], dx);
                acc += left;
                push_value(&mut out, acc);

                let right = simpson_subinterval_equal(y[k + 2], y[k + 1], y[k], dx);
                acc += right;
                push_value(&mut out, acc);

                k += 2;
            }
            if n.is_multiple_of(2) {
                let last = simpson_subinterval_equal(y[n - 1], y[n - 2], y[n - 3], dx);
                acc += last;
                push_value(&mut out, acc);
            }
        }
        SampleSpacing::Points(x) => {
            while k + 2 < n {
                let d0 = x[k + 1] - x[k];
                let d1 = x[k + 2] - x[k + 1];

                let left = simpson_subinterval_unequal(y[k], y[k + 1], y[k + 2], d0, d1);
                acc += left;
                push_value(&mut out, acc);

                let right = simpson_subinterval_unequal(y[k + 2], y[k + 1], y[k], d1, d0);
                acc += right;
                push_value(&mut out, acc);

                k += 2;
            }
            if n.is_multiple_of(2) {
                let d0 = x[n - 2] - x[n - 3];
                let d1 = x[n - 1] - x[n - 2];
                let last = simpson_subinterval_unequal(y[n - 1], y[n - 2], y[n - 3], d1, d0);
                acc += last;
                push_value(&mut out, acc);
            }
        }
    }

    Ok(out)
}

/// Integrate `2^k + 1` equally spaced samples (`k >= 0`) using Romberg
/// integration (Richardson extrapolation of composite trapezoidal estimates).
///
/// # Errors
///
/// Returns [`IntegrateError::InvalidRombergSampleCount`] if `y.len() < 2` or
/// `y.len() - 1` is not a power of two.
///
/// # Examples
///
/// ```
/// use tsci_integrate::romb;
///
/// let y: Vec<f64> = (0..17).map(|i| i as f64).collect();
/// let integral = romb(&y, 1.0).unwrap();
/// assert!((integral - 128.0).abs() < 1e-14);
/// ```
pub fn romb(y: &[f64], dx: f64) -> Result<f64, IntegrateError> {
    let n_samps = y.len();
    if n_samps < 2 || !(n_samps - 1).is_power_of_two() {
        return Err(IntegrateError::InvalidRombergSampleCount { len: n_samps });
    }
    let n_interv = n_samps - 1;
    let k = n_interv.trailing_zeros() as usize;

    let mut h = (n_interv as f64) * dx;
    let mut prev_row = Vec::with_capacity(k + 1);
    let mut curr_row = Vec::with_capacity(k + 1);
    prev_row.push((y[0] + y[n_samps - 1]) / 2.0 * h);

    let mut start = n_interv;
    let mut step = n_interv;
    for i in 1..=k {
        start >>= 1;
        let mut sum = 0.0;
        let mut idx = start;
        // contraction-kernel-ok: 1-D strided Romberg midpoint sum; not a matrix contraction or linear solve.
        while idx < n_interv {
            sum += y[idx];
            idx += step;
        }
        step >>= 1;

        curr_row.clear();
        let mut prev = 0.5 * (prev_row[0] + h * sum);
        curr_row.push(prev);
        for j in 1..=i {
            let denom = if j < 32 {
                ((1u64 << (2 * j)) - 1) as f64
            } else {
                4.0_f64.powi(j as i32) - 1.0
            };
            let next = prev + (prev - prev_row[j - 1]) / denom;
            curr_row.push(next);
            prev = next;
        }
        std::mem::swap(&mut prev_row, &mut curr_row);
        h /= 2.0;
    }

    Ok(prev_row[k])
}
