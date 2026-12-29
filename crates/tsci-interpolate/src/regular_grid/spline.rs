//! The spline methods of the regular-grid interpolator: `cubic`, `quintic`, `pchip`, `cubic_legacy` and `quintic_legacy`.
//!
//! Follows SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`), BSD-3-Clause (the license text ships with the
//! crate as `LICENSE-BSD-3-Clause-scipy`):
//!
//! - `scipy/interpolate/_ndbspline.py` (`make_ndbspl`, `NdBSpline`): `cubic` and `quintic` are the tensor-product spline with
//!   not-a-knot knots on every axis. SciPy solves the whole collocation system with `gcrotmk`; that matrix is the Kronecker
//!   product of the one-dimensional collocation matrices, so here it is solved exactly, one axis at a time, by
//!   [`make_interp_spline`]'s banded LU.
//! - `scipy/interpolate/_rgi.py` (`_evaluate_spline`, `_do_spline_fit`, `_do_pchip`): `pchip` and the `*_legacy` methods
//!   interpolate along one axis at a time, from the last to the first.

use super::{GridInterpolationError, GridInterpolationMethod};
use crate::bspline::kernel::{de_boor, find_interval};
use crate::{make_interp_spline, BSpline, InterpBc, PchipInterpolator, Scalar};

/// The fitted form of a spline method. All axes are ascending, as SciPy makes them.
#[derive(Clone, Debug)]
pub(super) enum SplineModel<T: Scalar> {
    /// A batch without components: there is nothing to fit or to evaluate.
    Empty,
    /// Tensor-product B-spline: `coefficients` has the row-major shape `[n_0, ..., n_{N-1}, components]`.
    Tensor {
        degree: usize,
        knots: Vec<Vec<f64>>,
        coefficients: Vec<T>,
    },
    /// Axis-by-axis interpolation. `first` is the fit along the last axis, the only one that does not depend on the query.
    Recursive {
        method: GridInterpolationMethod,
        axes: Vec<Vec<f64>>,
        first: Fit<T>,
    },
}

/// A one-dimensional interpolant of `[sample, batch]` data.
#[derive(Clone, Debug)]
pub(super) enum Fit<T: Scalar> {
    Spline(BSpline<T>),
    Pchip(PchipInterpolator),
}

impl<T: Scalar> Fit<T> {
    /// `data` is `[x.len(), batch]` row-major with `batch >= 1`.
    fn new(
        method: GridInterpolationMethod,
        axis: usize,
        x: &[f64],
        data: &[T],
    ) -> Result<Self, GridInterpolationError> {
        let batch = data.len() / x.len();
        match method {
            GridInterpolationMethod::Pchip => {
                // complex values were rejected on construction
                let real: Vec<f64> = data.iter().map(|value| value.re()).collect();
                PchipInterpolator::with_options(x, &real, &[batch], true)
                    .map(Self::Pchip)
                    .map_err(|source| GridInterpolationError::PchipFit { axis, source })
            }
            _ => make_interp_spline(x, data, &[batch], degree(method), None, &InterpBc::NotAKnot)
                .map(Self::Spline)
                .map_err(|source| GridInterpolationError::SplineFit { axis, source }),
        }
    }

    fn eval(&self, x: f64) -> Vec<T> {
        match self {
            Self::Spline(spline) => spline.eval(&[x]),
            Self::Pchip(pchip) => pchip.eval(&[x]).into_iter().map(T::from_real).collect(),
        }
    }
}

/// The spline degree of a spline method (`pchip` is a cubic), SciPy's `_SPLINE_DEGREE_MAP`.
pub(super) fn degree(method: GridInterpolationMethod) -> usize {
    match method {
        GridInterpolationMethod::Quintic | GridInterpolationMethod::QuinticLegacy => 5,
        _ => 3,
    }
}

/// Fit a spline method to validated data: `axes` are strictly monotone, finite and long enough, `values` is finite and has
/// the row-major shape `[axes[0].len(), ..., components]`.
pub(super) fn fit<T: Scalar>(
    method: GridInterpolationMethod,
    axes: &[Vec<f64>],
    values: &[T],
    components: usize,
) -> Result<SplineModel<T>, GridInterpolationError> {
    if values.is_empty() {
        return Ok(SplineModel::Empty);
    }
    let mut data = values.to_vec();
    let mut ascending = axes.to_vec();
    let mut stride = data.len();
    for axis in &mut ascending {
        let block = stride / axis.len();
        if axis[0] > axis[axis.len() - 1] {
            axis.reverse();
            // SciPy's `np.flip` of the values along the same axis
            for chunk in data.chunks_exact_mut(stride) {
                for i in 0..axis.len() / 2 {
                    let (head, tail) = chunk.split_at_mut((axis.len() - 1 - i) * block);
                    head[i * block..(i + 1) * block].swap_with_slice(&mut tail[..block]);
                }
            }
        }
        stride = block;
    }

    match method {
        GridInterpolationMethod::Cubic | GridInterpolationMethod::Quintic => {
            let degree = degree(method);
            let mut knots = Vec::with_capacity(ascending.len());
            // Solve along the leading axis, then move that axis behind the other grid axes. After one round per axis the
            // order is the original one again.
            for (axis_index, axis) in ascending.iter().enumerate() {
                let batch = data.len() / axis.len();
                let spline =
                    make_interp_spline(axis, &data, &[batch], degree, None, &InterpBc::NotAKnot)
                        .map_err(|source| GridInterpolationError::SplineFit {
                            axis: axis_index,
                            source,
                        })?;
                knots.push(spline.knots().to_vec());
                rotate(spline.coefficients(), axis.len(), components, &mut data);
            }
            Ok(SplineModel::Tensor {
                degree,
                knots,
                coefficients: data,
            })
        }
        _ => {
            let reversed = reverse_axes(&data, &ascending, components);
            let last = ascending.len() - 1;
            let first = Fit::new(method, last, &ascending[last], &reversed)?;
            Ok(SplineModel::Recursive {
                method,
                axes: ascending,
                first,
            })
        }
    }
}

/// `source` has the shape `[n, rest, components]`; write it to `target` with the shape `[rest, n, components]`.
fn rotate<T: Scalar>(source: &[T], n: usize, components: usize, target: &mut [T]) {
    let rest = source.len() / n / components;
    for (r, row) in target.chunks_exact_mut(n * components).enumerate() {
        for (i, entry) in row.chunks_exact_mut(components).enumerate() {
            let start = (i * rest + r) * components;
            entry.copy_from_slice(&source[start..start + components]);
        }
    }
}

/// The values with the grid axes in reverse order, `[n_{N-1}, ..., n_0, components]`, so that every fold of the recursive
/// methods runs along the leading axis.
fn reverse_axes<T: Scalar>(data: &[T], axes: &[Vec<f64>], components: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(data.len());
    let mut index = vec![0; axes.len()];
    for _ in 0..data.len() / components {
        // `index[d]` counts axis d; axis 0 varies fastest in the output
        let offset = index
            .iter()
            .zip(axes)
            .fold(0, |offset, (&i, axis)| offset * axis.len() + i);
        out.extend_from_slice(&data[offset * components..(offset + 1) * components]);
        for (i, axis) in index.iter_mut().zip(axes) {
            *i += 1;
            if *i < axis.len() {
                break;
            }
            *i = 0;
        }
    }
    out
}

impl<T: Scalar> SplineModel<T> {
    pub(super) fn new_eval_scratch(&self, components: usize) -> Option<TensorEvalScratch<T>> {
        match self {
            Self::Tensor {
                degree,
                knots,
                coefficients: _,
            } => Some(TensorEvalScratch::new(*degree, knots, components)),
            Self::Empty | Self::Recursive { .. } => None,
        }
    }

    /// Write the value, or for `orders` the partial derivative, at a finite point into `output`.
    ///
    /// `orders` is empty or has one entry per axis, and is only non-empty for a tensor-product model.
    pub(super) fn evaluate_point(
        &self,
        point_index: usize,
        point: &[f64],
        orders: &[usize],
        scratch: Option<&mut TensorEvalScratch<T>>,
        output: &mut [T],
    ) -> Result<(), GridInterpolationError> {
        match self {
            Self::Empty => Ok(()),
            Self::Tensor {
                degree,
                knots,
                coefficients,
            } => {
                if let Some(scratch) = scratch {
                    evaluate_tensor(*degree, knots, coefficients, point, orders, scratch, output);
                } else {
                    let mut local = TensorEvalScratch::new(*degree, knots, output.len());
                    evaluate_tensor(
                        *degree,
                        knots,
                        coefficients,
                        point,
                        orders,
                        &mut local,
                        output,
                    );
                }
                Ok(())
            }
            Self::Recursive {
                method,
                axes,
                first,
            } => {
                let last = axes.len() - 1;
                let mut folded = first.eval(point[last]);
                for axis in (0..last).rev() {
                    if folded.iter().any(|value| !value.is_finite()) {
                        return Err(GridInterpolationError::NonFiniteIntermediate {
                            point: point_index,
                            axis: axis + 1,
                        });
                    }
                    folded = Fit::new(*method, axis, &axes[axis], &folded)?.eval(point[axis]);
                }
                output.copy_from_slice(&folded);
                Ok(())
            }
        }
    }
}

/// Reusable workspace for [`SplineModel::Tensor`] evaluation across all query points of a call.
pub(super) struct TensorEvalScratch<T: Scalar> {
    work: Vec<f64>,
    weights: Vec<T>,
    starts: Vec<usize>,
    strides: Vec<usize>,
    prev_intervals: Vec<usize>,
    index: Vec<usize>,
    buf_a: Vec<T>,
    buf_b: Vec<T>,
}

impl<T: Scalar> TensorEvalScratch<T> {
    fn new(degree: usize, knots: &[Vec<f64>], components: usize) -> Self {
        let rank = knots.len();
        let support = degree + 1;
        let mut strides = vec![0usize; rank];
        let mut stride = components;
        for (axis, t) in knots.iter().enumerate().rev() {
            strides[axis] = stride;
            stride *= t.len() - support;
        }
        let total = support
            .checked_pow(rank as u32)
            .and_then(|n| n.checked_mul(components))
            .unwrap_or(0);
        let first_contract = total / support;
        Self {
            work: vec![0.0; 2 * degree + 2],
            weights: vec![T::zero(); rank * support],
            starts: vec![0usize; rank],
            strides,
            prev_intervals: knots.iter().map(|_| degree).collect(),
            index: vec![0usize; rank.saturating_sub(1)],
            buf_a: Vec::with_capacity(total),
            buf_b: vec![T::zero(); first_contract],
        }
    }
}

#[inline]
fn find_interval_hint(t: &[f64], k: usize, x: f64, prev: usize) -> Option<usize> {
    if x.is_nan() {
        return None;
    }
    let n = t.len() - k - 1;
    if prev >= k && prev < n {
        if x >= t[prev] && x < t[prev + 1] {
            return Some(prev);
        }
        if prev + 1 < n && x >= t[prev + 1] && x < t[prev + 2] {
            return Some(prev + 1);
        }
    }
    find_interval(t, k, x, true)
}

/// `sum_{i_0..i_{N-1}} c[i_0, ..., i_{N-1}] prod_d B_{i_d}(x_d)`: gather the `(k + 1)^N` coefficients that are nonzero at
/// the point, then contract one axis at a time with colmat.
fn evaluate_tensor<T: Scalar>(
    degree: usize,
    knots: &[Vec<f64>],
    coefficients: &[T],
    point: &[f64],
    orders: &[usize],
    scratch: &mut TensorEvalScratch<T>,
    output: &mut [T],
) {
    let support = degree + 1;
    let rank = knots.len();
    let components = output.len();
    for (axis, (t, &x)) in knots.iter().zip(point).enumerate() {
        let nu = orders.get(axis).copied().unwrap_or(0);
        // a finite point always has an interval when extrapolating
        let interval = find_interval_hint(t, degree, x, scratch.prev_intervals[axis]);
        let (Some(interval), true) = (interval, nu <= degree) else {
            output.fill(T::zero());
            return;
        };
        scratch.prev_intervals[axis] = interval;
        de_boor(t, x, degree, interval, nu, &mut scratch.work);
        let dst = &mut scratch.weights[axis * support..(axis + 1) * support];
        for (slot, &w) in dst.iter_mut().zip(&scratch.work[..support]) {
            *slot = T::from_real(w);
        }
        scratch.starts[axis] = interval - degree;
    }

    let base_offset = scratch
        .starts
        .iter()
        .zip(&scratch.strides)
        .fold(0, |offset, (&start, &stride)| offset + start * stride);
    let inner_len = support * components;
    scratch.buf_a.clear();
    if rank == 1 {
        scratch
            .buf_a
            .extend_from_slice(&coefficients[base_offset..base_offset + inner_len]);
    } else {
        scratch.index.fill(0);
        'gather: loop {
            let extra = scratch
                .index
                .iter()
                .zip(&scratch.strides[..rank - 1])
                .fold(0, |offset, (&i, &stride)| offset + i * stride);
            let offset = base_offset + extra;
            scratch
                .buf_a
                .extend_from_slice(&coefficients[offset..offset + inner_len]);
            for i in scratch.index.iter_mut().rev() {
                *i += 1;
                if *i < support {
                    continue 'gather;
                }
                *i = 0;
            }
            break;
        }
    }

    // Row-major `[support, rest]` is column-major `rest x support`, so contracting the leading axis is one product.
    let mut cur_len = scratch.buf_a.len();
    let mut src_is_a = true;
    for axis in 0..rank {
        let rest = cur_len / support;
        let weight = &scratch.weights[axis * support..(axis + 1) * support];
        if axis + 1 == rank {
            let src = if src_is_a {
                &scratch.buf_a[..cur_len]
            } else {
                &scratch.buf_b[..cur_len]
            };
            T::matmul_into(src, rest, support, weight, 1, output);
        } else {
            if src_is_a {
                T::matmul_into(
                    &scratch.buf_a[..cur_len],
                    rest,
                    support,
                    weight,
                    1,
                    &mut scratch.buf_b[..rest],
                );
            } else {
                T::matmul_into(
                    &scratch.buf_b[..cur_len],
                    rest,
                    support,
                    weight,
                    1,
                    &mut scratch.buf_a[..rest],
                );
            }
            src_is_a = !src_is_a;
            cur_len = rest;
        }
    }
}
