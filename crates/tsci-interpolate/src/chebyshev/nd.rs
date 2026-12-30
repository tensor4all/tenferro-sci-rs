//! Multi-dimensional fixed-degree tensor-product Chebyshev interpolation on a box.
//!
//! Construction transforms along one axis at a time using the dense DCT-I matrix of [`super::grid`].
//! The combined value-and-gradient pass (`eval_grad_rec`) is ported from `Jevaluate` in FastChebInterp.jl
//! (MIT, `LICENSE-MIT-FastChebInterp`, commit `abe101db7c8ada972a720b34b39dbbbdec9f2926`), adapted from
//! column-major order to row-major `[n_1 + 1, ..., n_d + 1, batch...]` order and using overflow-safe
//! interval scaling.

use super::grid::{
    check_degree, checked_byte_len, checked_grid_elements, checked_mul, coefficients_to_values,
    finite, values_to_coefficients, Interval,
};
use super::scaled::{Scaled, ScaledF64};
use super::{batch_size, ChebyshevError};
use crate::Scalar;

/// A tensor-product Chebyshev series on a box `[a_1, b_1] x ... x [a_d, b_d]`, with real or complex values.
///
/// The degree along each axis is supplied by the caller. Coefficients are stored row-major as
/// `[n_1 + 1, ..., n_d + 1, batch...]`, with `batch_shape = &[]` for a scalar function. Values returned by
/// [`eval`](Self::eval) have shape `[point, batch...]`, and gradients returned by
/// [`eval_with_gradient`](Self::eval_with_gradient) have shape `[point, batch..., d]`.
///
/// Because the number of samples is the product of all `n_i + 1`, this representation is suited to a few dimensions.
///
/// ```
/// use tsci_interpolate::ChebyshevSeriesNd;
///
/// let f = ChebyshevSeriesNd::interpolate(
///     |x: &[f64]| x[0] * x[0] + 2.0 * x[1],
///     &[(-1.0, 1.0), (0.0, 3.0)],
///     &[2, 1],
/// )?;
/// let (values, grads) = f.eval_with_gradient(&[&[0.5, 1.5]])?;
/// assert!((values[0] - 3.25).abs() < 1e-14);
/// assert!((grads[0] - 1.0).abs() < 1e-14 && (grads[1] - 2.0).abs() < 1e-14);
/// # Ok::<(), tsci_interpolate::ChebyshevError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct ChebyshevSeriesNd<T: Scalar> {
    intervals: Vec<Interval>,
    degrees: Vec<usize>,
    coefficients: Vec<T>,
    batch_shape: Vec<usize>,
    batch: usize,
}

fn validate_domain(
    intervals: &[(f64, f64)],
    degrees: &[usize],
) -> Result<Vec<Interval>, ChebyshevError> {
    if intervals.is_empty() {
        return Err(ChebyshevError::EmptyBox);
    }
    if intervals.len() != degrees.len() {
        return Err(ChebyshevError::AxisCountMismatch {
            intervals: intervals.len(),
            degrees: degrees.len(),
        });
    }
    intervals
        .iter()
        .map(|&(a, b)| Interval::new(a, b))
        .collect()
}

/// Transform all spatial axes `[n_0 + 1, ..., n_{d-1} + 1, batch]` in place by applying the 1-D transform
/// along the leading axis and rotating it behind the remaining spatial axes.
fn transform_axes<T: Scalar>(
    data: &[T],
    degrees: &[usize],
    batch: usize,
    forward: bool,
) -> Result<Vec<T>, ChebyshevError> {
    for &degree in degrees {
        check_degree(degree)?;
    }
    let _total = checked_grid_elements::<T>(degrees, batch)?;
    let mut current = data.to_vec();
    let active_count = degrees.iter().filter(|&&d| d > 0).count();
    if active_count == 0 {
        return Ok(current);
    }
    if active_count == 1 {
        let degree = *degrees.iter().find(|&&d| d > 0).unwrap();
        return if forward {
            values_to_coefficients(&current, degree)
        } else {
            coefficients_to_values(&current, degree)
        };
    }
    let mut rotated = vec![T::zero(); current.len()];
    for &degree in degrees {
        if degree == 0 {
            continue;
        }
        let transformed = if forward {
            values_to_coefficients(&current, degree)?
        } else {
            coefficients_to_values(&current, degree)?
        };
        rotate_front_to_last_axis(&transformed, degree + 1, batch, &mut rotated);
        core::mem::swap(&mut current, &mut rotated);
    }
    Ok(current)
}

/// Permutes `[leading, rest, batch]` to `[rest, leading, batch]`.
fn rotate_front_to_last_axis<T: Scalar>(
    source: &[T],
    leading: usize,
    batch: usize,
    target: &mut [T],
) {
    let rest = source.len() / leading / batch;
    for (r, row) in target.chunks_exact_mut(leading * batch).enumerate() {
        for (i, entry) in row.chunks_exact_mut(batch).enumerate() {
            let start = (i * rest + r) * batch;
            entry.copy_from_slice(&source[start..start + batch]);
        }
    }
}

/// Row-major strides for `[n_0 + 1, ..., n_{d-1} + 1, batch]`, measured in elements of `T`.
fn axis_strides(degrees: &[usize], batch: usize) -> Vec<usize> {
    let mut strides = vec![batch; degrees.len()];
    for ax in (0..degrees.len().saturating_sub(1)).rev() {
        strides[ax] = strides[ax + 1] * (degrees[ax + 1] + 1);
    }
    strides
}

/// Workspace length (in `T`) needed by [`eval_value_rec`].
pub(super) fn value_work_elements(ndim: usize, batch: usize) -> Result<usize, ChebyshevError> {
    let per_axis = checked_mul(3, batch, "work buffer")?;
    checked_mul(ndim, per_axis, "work buffer")
}

/// Workspace length (in `Scaled<T>`) needed by [`eval_grad_rec`] plus the top-level `[1 + ndim, batch]` output buffer.
pub(super) fn gradient_work_elements(ndim: usize, batch: usize) -> Result<usize, ChebyshevError> {
    if ndim == 0 {
        return Ok(0);
    }
    // Top-level output buffer: (1 + ndim) * batch
    let top_out = checked_mul(ndim + 1, batch, "work buffer")?;
    // Per recursion level r = 1..=ndim:
    // b1 (r * batch) + b2 (r * batch) + d1 (batch) + d2 (batch) + child_out (r * batch when r > 1)
    let tri = ndim
        .checked_mul(ndim + 1)
        .map(|v| v / 2)
        .ok_or(ChebyshevError::SizeOverflow {
            subject: "work buffer",
            max_bytes: isize::MAX as usize,
        })?;
    let per_level = checked_mul(3, tri, "work buffer")?
        .checked_add(checked_mul(2, ndim, "work buffer")?)
        .ok_or(ChebyshevError::SizeOverflow {
            subject: "work buffer",
            max_bytes: isize::MAX as usize,
        })?;
    let rec_work = checked_mul(per_level, batch, "work buffer")?;
    top_out
        .checked_add(rec_work)
        .ok_or(ChebyshevError::SizeOverflow {
            subject: "work buffer",
            max_bytes: isize::MAX as usize,
        })
}

struct EvalPoint<'a> {
    degrees: &'a [usize],
    strides: &'a [usize],
    t: &'a [ScaledF64],
    batch: usize,
}

fn eval_value_rec<T: Scalar>(
    axis: usize,
    point: &EvalPoint<'_>,
    coeffs: &[T],
    out: &mut [Scaled<T>],
    work: &mut [Scaled<T>],
) {
    let n = point.degrees[axis];
    let stride = point.strides[axis];
    let batch = point.batch;
    let one_t = point.t[axis];
    let two_t = one_t.with_exp_shift(1);
    let (b1, rest) = work.split_at_mut(batch);
    let (b2, rest) = rest.split_at_mut(batch);
    b1.fill(Scaled::<T>::ZERO);
    b2.fill(Scaled::<T>::ZERO);

    if axis + 1 == point.degrees.len() {
        for k in (1..=n).rev() {
            let row = &coeffs[k * stride..k * stride + batch];
            for i in 0..batch {
                let old = b1[i];
                b1[i] = Scaled::from_scalar(row[i])
                    .add(old.mul_scaled(two_t))
                    .sub(b2[i]);
                b2[i] = old;
            }
        }
        let row0 = &coeffs[..batch];
        for i in 0..batch {
            out[i] = Scaled::from_scalar(row0[i])
                .add(b1[i].mul_scaled(one_t))
                .sub(b2[i]);
        }
    } else {
        let (child_out, child_work) = rest.split_at_mut(batch);
        for k in (1..=n).rev() {
            eval_value_rec(
                axis + 1,
                point,
                &coeffs[k * stride..(k + 1) * stride],
                child_out,
                child_work,
            );
            for i in 0..batch {
                let old = b1[i];
                b1[i] = child_out[i].add(old.mul_scaled(two_t)).sub(b2[i]);
                b2[i] = old;
            }
        }
        eval_value_rec(axis + 1, point, &coeffs[..stride], child_out, child_work);
        for i in 0..batch {
            out[i] = child_out[i].add(b1[i].mul_scaled(one_t)).sub(b2[i]);
        }
    }
}

/// Ported from `Jevaluate` in FastChebInterp.jl (MIT, `abe101db7c8ada972a720b34b39dbbbdec9f2926`).
///
/// Writes `[val (batch), d/dt_axis (batch), d/dt_{axis+1..} ((rem - 1) * batch)]` into `out` (`(1 + rem) * batch`),
/// keeping extended base-2 exponents so normalized derivatives neither overflow `2 * c` nor underflow before scaling.
fn eval_grad_rec<T: Scalar>(
    axis: usize,
    point: &EvalPoint<'_>,
    coeffs: &[T],
    out: &mut [Scaled<T>],
    work: &mut [Scaled<T>],
) {
    let rem = point.degrees.len() - axis;
    let batch = point.batch;
    let state_len = rem * batch;
    let n = point.degrees[axis];
    let stride = point.strides[axis];
    let one_t = point.t[axis];
    let two_t = one_t.with_exp_shift(1);

    let (b1, rest) = work.split_at_mut(state_len);
    let (b2, rest) = rest.split_at_mut(state_len);
    let (d1, rest) = rest.split_at_mut(batch);
    let (d2, rest) = rest.split_at_mut(batch);
    b1.fill(Scaled::<T>::ZERO);
    b2.fill(Scaled::<T>::ZERO);
    d1.fill(Scaled::<T>::ZERO);
    d2.fill(Scaled::<T>::ZERO);

    if rem == 1 {
        for k in (1..=n).rev() {
            let row = &coeffs[k * stride..k * stride + batch];
            for i in 0..batch {
                let old_b1 = b1[i];
                let old_d1 = d1[i];
                b1[i] = Scaled::from_scalar(row[i])
                    .add(old_b1.mul_scaled(two_t))
                    .sub(b2[i]);
                b2[i] = old_b1;
                d1[i] = old_b1
                    .mul_real(2.0)
                    .add(old_d1.mul_scaled(two_t))
                    .sub(d2[i]);
                d2[i] = old_d1;
            }
        }
        let row0 = &coeffs[..batch];
        for i in 0..batch {
            out[i] = Scaled::from_scalar(row0[i])
                .add(b1[i].mul_scaled(one_t))
                .sub(b2[i]);
            out[batch + i] = b1[i].add(d1[i].mul_scaled(one_t)).sub(d2[i]);
        }
    } else {
        let (child_out, child_work) = rest.split_at_mut(state_len);
        for k in (1..=n).rev() {
            eval_grad_rec(
                axis + 1,
                point,
                &coeffs[k * stride..(k + 1) * stride],
                child_out,
                child_work,
            );
            for i in 0..batch {
                let old_b1 = b1[i];
                let old_d1 = d1[i];
                b1[i] = child_out[i].add(old_b1.mul_scaled(two_t)).sub(b2[i]);
                b2[i] = old_b1;
                d1[i] = old_b1
                    .mul_real(2.0)
                    .add(old_d1.mul_scaled(two_t))
                    .sub(d2[i]);
                d2[i] = old_d1;
            }
            for i in batch..state_len {
                let old_b1 = b1[i];
                b1[i] = child_out[i].add(old_b1.mul_scaled(two_t)).sub(b2[i]);
                b2[i] = old_b1;
            }
        }
        eval_grad_rec(axis + 1, point, &coeffs[..stride], child_out, child_work);
        for i in 0..batch {
            out[i] = child_out[i].add(b1[i].mul_scaled(one_t)).sub(b2[i]);
            out[batch + i] = b1[i].add(d1[i].mul_scaled(one_t)).sub(d2[i]);
        }
        for i in batch..state_len {
            out[batch + i] = child_out[i].add(b1[i].mul_scaled(one_t)).sub(b2[i]);
        }
    }
}

impl<T: Scalar> ChebyshevSeriesNd<T> {
    /// Interpolates `f` on the tensor-product grid of [`chebyshev_lobatto_points`](crate::chebyshev_lobatto_points)
    /// with the given degree along each axis.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::EmptyBox`], [`ChebyshevError::AxisCountMismatch`],
    /// [`ChebyshevError::InvalidInterval`], [`ChebyshevError::DegreeTooLarge`],
    /// [`ChebyshevError::SizeOverflow`] (including when the sample buffer exceeds `isize::MAX` bytes),
    /// [`ChebyshevError::NodesNotDistinct`], [`ChebyshevError::NonFiniteSampleNd`], or
    /// [`ChebyshevError::NonFiniteResult`] if a coefficient overflows.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeriesNd;
    ///
    /// let s = ChebyshevSeriesNd::interpolate(
    ///     |x: &[f64]| x[0].sin() * x[1].cos(),
    ///     &[(0.0, 1.0), (-1.0, 1.0)],
    ///     &[12, 12],
    /// )?;
    /// let v = s.eval(&[&[0.4, 0.2]])?;
    /// assert!((v[0] - 0.4_f64.sin() * 0.2_f64.cos()).abs() < 1e-12);
    /// # Ok::<(), tsci_interpolate::ChebyshevError>(())
    /// ```
    pub fn interpolate(
        mut f: impl FnMut(&[f64]) -> T,
        intervals: &[(f64, f64)],
        degrees: &[usize],
    ) -> Result<Self, ChebyshevError> {
        Self::interpolate_batch(|x, out: &mut [T]| out[0] = f(x), intervals, degrees, &[])
    }

    /// [`interpolate`](Self::interpolate) for several functions at once: `f(x, out)` writes one value per batch entry.
    ///
    /// # Errors
    ///
    /// Those of [`interpolate`](Self::interpolate), and [`ChebyshevError::InvalidBatchShape`].
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeriesNd;
    ///
    /// let s = ChebyshevSeriesNd::interpolate_batch(
    ///     |x: &[f64], out: &mut [f64]| {
    ///         out[0] = x[0] + x[1];
    ///         out[1] = x[0] * x[1];
    ///     },
    ///     &[(-1.0, 1.0), (0.0, 2.0)],
    ///     &[1, 1],
    ///     &[2],
    /// )?;
    /// assert_eq!(s.eval(&[&[0.5, 1.5]])?, [2.0, 0.75]);
    /// # Ok::<(), tsci_interpolate::ChebyshevError>(())
    /// ```
    pub fn interpolate_batch(
        mut f: impl FnMut(&[f64], &mut [T]),
        intervals: &[(f64, f64)],
        degrees: &[usize],
        batch_shape: &[usize],
    ) -> Result<Self, ChebyshevError> {
        let validated_intervals = validate_domain(intervals, degrees)?;
        for &degree in degrees {
            check_degree(degree)?;
        }
        let batch = batch_size::<T>(batch_shape)?;
        let total = checked_grid_elements::<T>(degrees, batch)?;
        let axes: Vec<Vec<f64>> = validated_intervals
            .iter()
            .zip(degrees)
            .map(|(iv, &deg)| iv.nodes(deg))
            .collect::<Result<_, _>>()?;

        let mut values = vec![T::zero(); total];
        let ndim = degrees.len();
        let mut index = vec![0usize; ndim];
        let mut coords = vec![0.0_f64; ndim];
        for row in values.chunks_exact_mut(batch) {
            for ax in 0..ndim {
                coords[ax] = axes[ax][index[ax]];
            }
            f(&coords, row);
            if let Some(component) = row.iter().position(|v| !v.is_finite()) {
                return Err(ChebyshevError::NonFiniteSampleNd {
                    point: coords,
                    component,
                });
            }
            for ax in (0..ndim).rev() {
                index[ax] += 1;
                if index[ax] <= degrees[ax] {
                    break;
                }
                index[ax] = 0;
            }
        }
        let coefficients = transform_axes(&values, degrees, batch, true)?;
        Ok(Self {
            intervals: validated_intervals,
            degrees: degrees.to_vec(),
            coefficients,
            batch_shape: batch_shape.to_vec(),
            batch,
        })
    }

    /// The interpolant through given values on the tensor grid of [`chebyshev_lobatto_points`](crate::chebyshev_lobatto_points),
    /// stored row-major as `[n_1 + 1, ..., n_d + 1, batch...]`.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::EmptyBox`], [`ChebyshevError::AxisCountMismatch`],
    /// [`ChebyshevError::InvalidInterval`], [`ChebyshevError::DegreeTooLarge`],
    /// [`ChebyshevError::InvalidBatchShape`], [`ChebyshevError::SizeOverflow`],
    /// [`ChebyshevError::ShapeLengthMismatch`], [`ChebyshevError::NonFiniteInput`], or
    /// [`ChebyshevError::NonFiniteResult`] if a coefficient overflows.
    ///
    /// ```
    /// use tsci_interpolate::{chebyshev_lobatto_points, ChebyshevSeriesNd};
    ///
    /// let xs = chebyshev_lobatto_points(0.0, 2.0, 2).unwrap();
    /// let ys = chebyshev_lobatto_points(-1.0, 1.0, 1).unwrap();
    /// let vals: Vec<f64> = xs.iter().flat_map(|&x| ys.iter().map(move |&y| x * x + y)).collect();
    /// let s = ChebyshevSeriesNd::from_values(&[(0.0, 2.0), (-1.0, 1.0)], &vals, &[2, 1], &[])?;
    /// assert!((s.eval(&[&[1.5, -0.5]])?[0] - 1.75).abs() < 1e-14);
    /// # Ok::<(), tsci_interpolate::ChebyshevError>(())
    /// ```
    pub fn from_values(
        intervals: &[(f64, f64)],
        values: &[T],
        degrees: &[usize],
        batch_shape: &[usize],
    ) -> Result<Self, ChebyshevError> {
        let validated_intervals = validate_domain(intervals, degrees)?;
        for &degree in degrees {
            check_degree(degree)?;
        }
        let batch = batch_size::<T>(batch_shape)?;
        let expected = checked_grid_elements::<T>(degrees, batch)?;
        if values.len() != expected {
            return Err(ChebyshevError::ShapeLengthMismatch {
                actual: values.len(),
                expected,
            });
        }
        if let Some(index) = values.iter().position(|v| !v.is_finite()) {
            return Err(ChebyshevError::NonFiniteInput { index });
        }
        let coefficients = transform_axes(values, degrees, batch, true)?;
        Ok(Self {
            intervals: validated_intervals,
            degrees: degrees.to_vec(),
            coefficients,
            batch_shape: batch_shape.to_vec(),
            batch,
        })
    }

    /// The series with the given Chebyshev coefficients, stored row-major as `[n_1 + 1, ..., n_d + 1, batch...]`.
    /// There is no limit on the degrees.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::EmptyBox`], [`ChebyshevError::AxisCountMismatch`],
    /// [`ChebyshevError::InvalidInterval`], [`ChebyshevError::InvalidBatchShape`],
    /// [`ChebyshevError::SizeOverflow`], [`ChebyshevError::ShapeLengthMismatch`], or
    /// [`ChebyshevError::NonFiniteInput`].
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeriesNd;
    ///
    /// // 2.0 * T_0(t_0) * T_1(t_1) + 3.0 * T_1(t_0) * T_0(t_1) on [-1, 1]^2
    /// let s = ChebyshevSeriesNd::from_coefficients(
    ///     &[(-1.0, 1.0), (-1.0, 1.0)],
    ///     &[0.0, 2.0, 3.0, 0.0],
    ///     &[1, 1],
    ///     &[],
    /// )?;
    /// let (v, g) = s.eval_with_gradient(&[&[0.5, -0.5]])?;
    /// assert_eq!(v, [0.5]);
    /// assert_eq!(g, [3.0, 2.0]);
    /// # Ok::<(), tsci_interpolate::ChebyshevError>(())
    /// ```
    pub fn from_coefficients(
        intervals: &[(f64, f64)],
        coefficients: &[T],
        degrees: &[usize],
        batch_shape: &[usize],
    ) -> Result<Self, ChebyshevError> {
        let validated_intervals = validate_domain(intervals, degrees)?;
        let batch = batch_size::<T>(batch_shape)?;
        let expected = checked_grid_elements::<T>(degrees, batch)?;
        if coefficients.len() != expected {
            return Err(ChebyshevError::ShapeLengthMismatch {
                actual: coefficients.len(),
                expected,
            });
        }
        if let Some(index) = coefficients.iter().position(|v| !v.is_finite()) {
            return Err(ChebyshevError::NonFiniteInput { index });
        }
        Ok(Self {
            intervals: validated_intervals,
            degrees: degrees.to_vec(),
            coefficients: coefficients.to_vec(),
            batch_shape: batch_shape.to_vec(),
            batch,
        })
    }

    /// Number of spatial axes.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeriesNd;
    ///
    /// let s = ChebyshevSeriesNd::from_coefficients(&[(-1.0, 1.0), (0.0, 2.0)], &[1.0], &[0, 0], &[]).unwrap();
    /// assert_eq!(s.ndim(), 2);
    /// ```
    pub fn ndim(&self) -> usize {
        self.degrees.len()
    }

    /// The box intervals `(a_i, b_i)` along each axis.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeriesNd;
    ///
    /// let s = ChebyshevSeriesNd::from_coefficients(&[(-1.0, 1.0), (0.0, 2.0)], &[1.0], &[0, 0], &[]).unwrap();
    /// assert_eq!(s.intervals(), [(-1.0, 1.0), (0.0, 2.0)]);
    /// ```
    pub fn intervals(&self) -> Vec<(f64, f64)> {
        self.intervals.iter().map(|iv| (iv.a, iv.b)).collect()
    }

    /// The polynomial degree along each axis.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeriesNd;
    ///
    /// let s = ChebyshevSeriesNd::from_coefficients(&[(-1.0, 1.0), (0.0, 2.0)], &[1.0; 6], &[1, 2], &[]).unwrap();
    /// assert_eq!(s.degrees(), [1, 2]);
    /// ```
    pub fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    /// The Chebyshev coefficients, stored row-major as `[n_1 + 1, ..., n_d + 1, batch...]`.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeriesNd;
    ///
    /// let s = ChebyshevSeriesNd::from_coefficients(&[(-1.0, 1.0)], &[1.0, 2.0], &[1], &[]).unwrap();
    /// assert_eq!(s.coefficients(), [1.0, 2.0]);
    /// ```
    pub fn coefficients(&self) -> &[T] {
        &self.coefficients
    }

    /// The batch shape; empty for a scalar function.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeriesNd;
    ///
    /// let s = ChebyshevSeriesNd::from_coefficients(&[(-1.0, 1.0)], &[1.0, 2.0], &[0], &[2]).unwrap();
    /// assert_eq!(s.batch_shape(), [2]);
    /// ```
    pub fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    /// One batch entry, by its flattened index, as a scalar multi-dimensional series.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::ComponentOutOfRange`] if there is no such entry.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeriesNd;
    ///
    /// let s = ChebyshevSeriesNd::from_coefficients(&[(-1.0, 1.0)], &[1.0, 2.0, 3.0, 4.0], &[1], &[2]).unwrap();
    /// assert_eq!(s.component(1).unwrap().coefficients(), [2.0, 4.0]);
    /// ```
    pub fn component(&self, component: usize) -> Result<Self, ChebyshevError> {
        if component >= self.batch {
            return Err(ChebyshevError::ComponentOutOfRange {
                component,
                batch_len: self.batch,
            });
        }
        let coefficients = self
            .coefficients
            .iter()
            .skip(component)
            .step_by(self.batch)
            .copied()
            .collect();
        Ok(Self {
            intervals: self.intervals.clone(),
            degrees: self.degrees.clone(),
            coefficients,
            batch_shape: Vec::new(),
            batch: 1,
        })
    }

    /// The values on the tensor grid of [`chebyshev_lobatto_points`](crate::chebyshev_lobatto_points),
    /// stored row-major as `[n_1 + 1, ..., n_d + 1, batch...]`: the inverse of [`from_values`](Self::from_values).
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::DegreeTooLarge`] if any axis degree exceeds [`ChebyshevConfig::DEGREE_LIMIT`](crate::ChebyshevConfig::DEGREE_LIMIT),
    /// [`ChebyshevError::SizeOverflow`] if the buffer exceeds the host limit, and [`ChebyshevError::NonFiniteResult`] if a value overflows.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeriesNd;
    ///
    /// let s = ChebyshevSeriesNd::from_coefficients(&[(-1.0, 1.0), (-1.0, 1.0)], &[0.0, 0.0, 1.0, 0.0], &[1, 1], &[]).unwrap();
    /// assert_eq!(s.lobatto_values().unwrap(), [-1.0, -1.0, 1.0, 1.0]);
    /// ```
    pub fn lobatto_values(&self) -> Result<Vec<T>, ChebyshevError> {
        transform_axes(&self.coefficients, &self.degrees, self.batch, false)
    }

    fn active_axes(&self) -> Vec<usize> {
        self.degrees
            .iter()
            .enumerate()
            .filter_map(|(ax, &deg)| (deg > 0).then_some(ax))
            .collect()
    }

    fn validate_points_for_axes(
        &self,
        points: &[&[f64]],
        active_axes: &[usize],
    ) -> Result<Vec<ScaledF64>, ChebyshevError> {
        let ndim = self.ndim();
        let t_len = checked_byte_len::<ScaledF64>(
            checked_mul(points.len(), active_axes.len(), "point coordinates")?,
            "point coordinates",
        )?;
        for (point_index, point) in points.iter().enumerate() {
            if point.len() != ndim {
                return Err(ChebyshevError::PointDimensionMismatch {
                    point: point_index,
                    expected: ndim,
                    actual: point.len(),
                });
            }
            for (axis, (&x, iv)) in point.iter().zip(&self.intervals).enumerate() {
                if !(iv.a <= x && x <= iv.b) {
                    return Err(ChebyshevError::OutsideBox {
                        point: point_index,
                        axis,
                        x,
                        a: iv.a,
                        b: iv.b,
                    });
                }
            }
        }
        let mut unit_coords = Vec::with_capacity(t_len);
        for point in points {
            for &ax in active_axes {
                unit_coords.push(self.intervals[ax].to_unit_scaled(point[ax])?);
            }
        }
        Ok(unit_coords)
    }

    /// Evaluates the series at `points`, returning values in row-major `[point, batch...]` order.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::PointDimensionMismatch`] if a point has the wrong number of coordinates,
    /// [`ChebyshevError::OutsideBox`] if a coordinate is NaN or outside its box interval,
    /// [`ChebyshevError::SizeOverflow`] if the output or work buffer exceeds the host allocation limit, and
    /// [`ChebyshevError::NonFiniteResult`] if a value overflows.
    ///
    /// ```
    /// use tsci_interpolate::{ChebyshevError, ChebyshevSeriesNd};
    ///
    /// let s = ChebyshevSeriesNd::interpolate(
    ///     |x: &[f64]| x[0] * x[1],
    ///     &[(0.0, 2.0), (1.0, 3.0)],
    ///     &[1, 1],
    /// )?;
    /// assert_eq!(s.eval(&[&[1.0, 2.0], &[2.0, 3.0]])?, [2.0, 6.0]);
    /// assert!(matches!(s.eval(&[&[3.0, 2.0]]), Err(ChebyshevError::OutsideBox { axis: 0, .. })));
    /// # Ok::<(), tsci_interpolate::ChebyshevError>(())
    /// ```
    pub fn eval(&self, points: &[&[f64]]) -> Result<Vec<T>, ChebyshevError> {
        let out_len = checked_byte_len::<T>(
            checked_mul(points.len(), self.batch, "evaluation output")?,
            "evaluation output",
        )?;
        let active_axes = self.active_axes();
        let active_ndim = active_axes.len();
        let work_len = checked_byte_len::<Scaled<T>>(
            value_work_elements(active_ndim, self.batch)?,
            "work buffer",
        )?;
        let unit_coords = self.validate_points_for_axes(points, &active_axes)?;
        if points.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = vec![T::zero(); out_len];
        if active_ndim == 0 {
            for p in 0..points.len() {
                out[p * self.batch..(p + 1) * self.batch]
                    .copy_from_slice(&self.coefficients[..self.batch]);
            }
            return finite(out, "value of the series");
        }
        let strides = axis_strides(&self.degrees, self.batch);
        let active_degrees: Vec<usize> = active_axes.iter().map(|&ax| self.degrees[ax]).collect();
        let active_strides: Vec<usize> = active_axes.iter().map(|&ax| strides[ax]).collect();
        let scaled_out_len = checked_byte_len::<Scaled<T>>(self.batch, "work buffer")?;
        let mut scaled_out = vec![Scaled::<T>::ZERO; scaled_out_len];
        let mut work = vec![Scaled::<T>::ZERO; work_len];
        for (p, t) in unit_coords.chunks_exact(active_ndim).enumerate() {
            let pt = EvalPoint {
                degrees: &active_degrees,
                strides: &active_strides,
                t,
                batch: self.batch,
            };
            eval_value_rec(0, &pt, &self.coefficients, &mut scaled_out, &mut work);
            let slot = &mut out[p * self.batch..(p + 1) * self.batch];
            for (dst, &src) in slot.iter_mut().zip(&scaled_out) {
                *dst = src.to_scalar();
            }
        }
        finite(out, "value of the series")
    }

    /// Evaluates both the values and the gradient with respect to `x` at `points` in one pass.
    ///
    /// Values are returned row-major as `[point, batch...]` and gradients as `[point, batch..., d]`.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::PointDimensionMismatch`], [`ChebyshevError::OutsideBox`],
    /// [`ChebyshevError::SizeOverflow`] if the value output, gradient output or work buffer exceeds the host
    /// allocation limit, and [`ChebyshevError::NonFiniteResult`] if a value or derivative overflows.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeriesNd;
    ///
    /// let s = ChebyshevSeriesNd::interpolate(
    ///     |x: &[f64]| x[0] * x[0] * x[1],
    ///     &[(-1.0, 2.0), (0.0, 3.0)],
    ///     &[2, 1],
    /// )?;
    /// let (vals, grads) = s.eval_with_gradient(&[&[1.5, 2.0]])?;
    /// assert!((vals[0] - 4.5).abs() < 1e-13);
    /// assert!((grads[0] - 6.0).abs() < 1e-13 && (grads[1] - 2.25).abs() < 1e-13);
    /// # Ok::<(), tsci_interpolate::ChebyshevError>(())
    /// ```
    pub fn eval_with_gradient(
        &self,
        points: &[&[f64]],
    ) -> Result<(Vec<T>, Vec<T>), ChebyshevError> {
        let ndim = self.ndim();
        let val_len = checked_byte_len::<T>(
            checked_mul(points.len(), self.batch, "evaluation output")?,
            "evaluation output",
        )?;
        let grad_len = checked_byte_len::<T>(
            checked_mul(val_len, ndim, "gradient output")?,
            "gradient output",
        )?;
        let active_axes = self.active_axes();
        let active_ndim = active_axes.len();
        let work_len = checked_byte_len::<Scaled<T>>(
            gradient_work_elements(active_ndim, self.batch)?,
            "work buffer",
        )?;
        let unit_coords = self.validate_points_for_axes(points, &active_axes)?;
        if points.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut values = vec![T::zero(); val_len];
        let mut gradients = vec![T::zero(); grad_len];
        if active_ndim == 0 {
            for p in 0..points.len() {
                values[p * self.batch..(p + 1) * self.batch]
                    .copy_from_slice(&self.coefficients[..self.batch]);
            }
            return Ok((finite(values, "value of the series")?, gradients));
        }
        let strides = axis_strides(&self.degrees, self.batch);
        let active_degrees: Vec<usize> = active_axes.iter().map(|&ax| self.degrees[ax]).collect();
        let active_strides: Vec<usize> = active_axes.iter().map(|&ax| strides[ax]).collect();
        let half_widths: Vec<_> = active_axes
            .iter()
            .map(|&ax| self.intervals[ax].half_width_scaled())
            .collect();
        let mut work = vec![Scaled::<T>::ZERO; work_len];
        let (top_out, rec_work) = work.split_at_mut((active_ndim + 1) * self.batch);
        for (p, t) in unit_coords.chunks_exact(active_ndim).enumerate() {
            let pt = EvalPoint {
                degrees: &active_degrees,
                strides: &active_strides,
                t,
                batch: self.batch,
            };
            eval_grad_rec(0, &pt, &self.coefficients, top_out, rec_work);
            for b in 0..self.batch {
                values[p * self.batch + b] = top_out[b].to_scalar();
            }
            let grad_point = &mut gradients[p * self.batch * ndim..(p + 1) * self.batch * ndim];
            for (active_idx, (&orig_ax, &hw)) in active_axes.iter().zip(&half_widths).enumerate() {
                for b in 0..self.batch {
                    grad_point[b * ndim + orig_ax] = top_out[(1 + active_idx) * self.batch + b]
                        .div_scaled(hw)
                        .to_scalar();
                }
            }
        }
        let values = finite(values, "value of the series")?;
        let gradients = finite(gradients, "gradient of the series")?;
        Ok((values, gradients))
    }
}
