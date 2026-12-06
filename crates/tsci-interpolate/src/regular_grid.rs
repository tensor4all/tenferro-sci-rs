//! Rectilinear-grid interpolation with a batch of points and trailing value components.
//!
//! Behavior and API conventions follow SciPy v1.16.3 (commit
//! b9105ccc2237f57acb1060202cd77f6dd264fb34),
//! scipy/interpolate/_rgi.py and _rgi_cython.pyx. This implementation is
//! written from the tensor-product interpolation formula. Slinear is the
//! degree-one tensor-product spline, which is the same multilinear function
//! and needs no spline solve.

use crate::scalar::difference_tail;
use crate::Scalar;

/// A method supported by RegularGridInterpolator and interpn.
///
/// ```
/// use tsci_interpolate::GridInterpolationMethod;
///
/// let method = GridInterpolationMethod::Nearest;
/// assert_eq!(method, GridInterpolationMethod::Nearest);
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GridInterpolationMethod {
    /// Tensor-product piecewise multilinear interpolation and extrapolation.
    Linear,
    /// Nearest grid value, with exact midpoint ties choosing the smaller axis coordinate.
    Nearest,
    /// Degree-one tensor-product spline. It agrees mathematically with Linear, requires at least two points per axis, and requires finite knots.
    Slinear,
}

/// Boundary and method options for grid interpolation.
///
/// Defaults match SciPy: linear interpolation, bounds errors enabled, and a
/// NaN fill value when bounds errors are disabled. Set fill_value to None to
/// extrapolate for linear and slinear methods; nearest interpolation then
/// extends with the nearest endpoint.
///
/// ```
/// use tsci_interpolate::{GridInterpolationMethod, GridInterpolationOptions};
///
/// let options = GridInterpolationOptions::<f64> {
///     method: GridInterpolationMethod::Nearest,
///     bounds_error: false,
///     fill_value: None,
/// };
/// assert_eq!(options.method, GridInterpolationMethod::Nearest);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct GridInterpolationOptions<T: Scalar = f64> {
    /// Interpolation method. Slinear requires at least two finite knots on every axis.
    pub method: GridInterpolationMethod,
    /// Return OutOfBounds if a coordinate is outside its axis bounds. This takes precedence over fill_value.
    pub bounds_error: bool,
    /// Value used outside the grid when bounds_error is false. Some(NaN) fills out-of-bounds queries with NaN; None extrapolates, or extends to the nearest endpoint for Nearest.
    pub fill_value: Option<T>,
}

impl<T: Scalar> Default for GridInterpolationOptions<T> {
    fn default() -> Self {
        Self {
            method: GridInterpolationMethod::Linear,
            bounds_error: true,
            fill_value: Some(T::from_real(f64::NAN)),
        }
    }
}

/// A validated regular-grid interpolator over f64 axes and f64 or complex values.
///
/// points contains one strictly monotone axis per grid dimension. Axes may
/// increase or decrease and may have length one for Linear and Nearest.
/// Slinear requires at least two finite knots per axis. Linear and Nearest
/// accept infinite knots when they remain strictly monotone; NaN knots are
/// rejected.
/// values_shape is the full data shape: its leading dimensions match the
/// axis lengths, and any remaining dimensions are value components. values
/// stores that shape in flat row-major (C) order. This explicit order matches
/// SciPy's C-order data layout and the trailing batch layout used by
/// BarycentricRational.
///
/// evaluate accepts a batch of rank-ndim points, each as one coordinate
/// slice. Its flat output is row-major with shape
/// [number_of_points, component_shape...]; component_shape returns the trailing
/// dimensions. This API accepts one point batch axis, rather than SciPy's
/// general xi.shape[:-1] of arbitrary rank.
///
/// ```
/// use tsci_interpolate::{GridInterpolationOptions, RegularGridInterpolator};
///
/// let x = [0.0, 1.0];
/// let y = [0.0, 2.0, 4.0];
/// let points = [&x[..], &y[..]];
/// let values = [0.0, 2.0, 4.0, 1.0, 3.0, 5.0]; // shape [2, 3], row-major
/// let values_shape = [2, 3];
/// let interp = RegularGridInterpolator::new(
///     &points, &values, &values_shape, GridInterpolationOptions::default(),
/// )?;
/// let query = [[0.5, 1.0], [1.0, 4.0]];
/// let query_refs: Vec<&[f64]> = query.iter().map(|point| point.as_slice()).collect();
/// assert_eq!(interp.evaluate(&query_refs)?, [1.5, 5.0]);
/// # Ok::<(), tsci_interpolate::GridInterpolationError>(())
/// ```
#[derive(Clone, Debug)]
pub struct RegularGridInterpolator<T: Scalar = f64> {
    axes: Vec<Vec<f64>>,
    values: Vec<T>,
    strides: Vec<usize>,
    active_axes: Vec<usize>,
    component_shape: Vec<usize>,
    component_count: usize,
    corner_count: usize,
    options: GridInterpolationOptions<T>,
}

/// Validation failures from RegularGridInterpolator and interpn.
///
/// ```
/// use tsci_interpolate::{GridInterpolationError, GridInterpolationOptions, RegularGridInterpolator};
///
/// let x = [0.0, 1.0, 1.0];
/// let points = [&x[..]];
/// let error = RegularGridInterpolator::new(
///     &points, &[0.0, 1.0, 2.0], &[3], GridInterpolationOptions::default(),
/// ).unwrap_err();
/// assert!(matches!(error, GridInterpolationError::NonMonotoneAxis { axis: 0, .. }));
/// ```
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum GridInterpolationError {
    /// No coordinate axes were supplied.
    #[error("at least one interpolation axis is required")]
    EmptyGrid,
    /// values_shape has fewer dimensions than the number of grid axes.
    #[error("values has rank {values_rank}, but the grid has {grid_rank} axes")]
    ValuesRankMismatch {
        /// Number of grid axes.
        grid_rank: usize,
        /// Number of dimensions in the supplied values shape.
        values_rank: usize,
    },
    /// An axis has no knots.
    #[error("axis {axis} is empty; provide at least one knot")]
    EmptyAxis {
        /// Axis number.
        axis: usize,
    },
    /// An axis is not strictly monotone, or contains NaN.
    #[error("axis {axis} is not strictly monotone at entries {index} and {next}")]
    NonMonotoneAxis {
        /// Axis number.
        axis: usize,
        /// First entry of the invalid adjacent pair, or the NaN entry.
        index: usize,
        /// Second entry of the invalid adjacent pair, or the same index for a NaN knot.
        next: usize,
    },
    /// Slinear requires at least two points on every axis.
    #[error("slinear requires at least two points on axis {axis}, got {length}; use at least two knots or choose linear/nearest")]
    SlinearAxisTooShort {
        /// Axis number.
        axis: usize,
        /// Number of knots on the axis.
        length: usize,
    },
    /// Slinear requires finite knots on every axis.
    #[error("slinear requires finite knots on axis {axis}, entry {index} is non-finite; replace it or choose linear/nearest")]
    SlinearNonFiniteAxis {
        /// Axis number.
        axis: usize,
        /// Non-finite knot index.
        index: usize,
    },
    /// The corresponding leading dimension of values_shape differs from an axis length.
    #[error("values_shape[{axis}] is {actual}, but axis {axis} has {expected} knots")]
    GridShapeMismatch {
        /// Axis number.
        axis: usize,
        /// Number of knots on the axis.
        expected: usize,
        /// Supplied leading dimension of values_shape.
        actual: usize,
    },
    /// The flat values buffer length differs from the product of values_shape.
    #[error("values has {actual} elements, but values_shape requires {expected}")]
    ValuesLengthMismatch {
        /// Required number of values.
        expected: usize,
        /// Supplied number of values.
        actual: usize,
    },
    /// A shape, stride, corner count, or output length cannot be represented by usize.
    #[error("{subject} size overflows usize")]
    ShapeProductOverflow {
        /// Shape quantity that overflowed.
        subject: &'static str,
    },
    /// Too many non-singleton axes are present to enumerate all interpolation corners.
    #[error("{active_axes} non-singleton axes exceed the supported corner-mask width")]
    TooManyInterpolationCorners {
        /// Number of axes with two or more knots.
        active_axes: usize,
    },
    /// A query point contains the wrong number of coordinates.
    #[error("query point {point} has {actual} coordinates; expected {expected}")]
    QueryRankMismatch {
        /// Index of the malformed query point.
        point: usize,
        /// Grid rank.
        expected: usize,
        /// Supplied query rank.
        actual: usize,
    },
    /// A query is outside an axis, or contains NaN while bounds errors are enabled.
    #[error("query point {point} coordinate {coordinate} is outside axis {axis} bounds [{lower}, {upper}]; disable bounds_error or keep the query within the grid")]
    OutOfBounds {
        /// Index of the query point.
        point: usize,
        /// Axis number.
        axis: usize,
        /// Query coordinate.
        coordinate: f64,
        /// Smaller endpoint of the axis.
        lower: f64,
        /// Larger endpoint of the axis.
        upper: f64,
    },
}

impl<T: Scalar> RegularGridInterpolator<T> {
    /// Validate and own a regular grid and its values.
    ///
    /// Axes may increase or decrease. The leading dimensions of values_shape
    /// must equal the axis lengths; any remaining dimensions describe trailing
    /// value components. The values buffer uses row-major order.
    ///
    /// # Errors
    ///
    /// Returns EmptyGrid, ValuesRankMismatch, EmptyAxis, NonMonotoneAxis,
    /// SlinearAxisTooShort, SlinearNonFiniteAxis, GridShapeMismatch, ValuesLengthMismatch,
    /// ShapeProductOverflow, or TooManyInterpolationCorners.
    ///
    /// ```
    /// use tsci_interpolate::{GridInterpolationOptions, RegularGridInterpolator};
    ///
    /// let x = [0.0, 2.0];
    /// let points = [&x[..]];
    /// let interp = RegularGridInterpolator::new(
    ///     &points, &[1.0, 5.0], &[2], GridInterpolationOptions::default(),
    /// )?;
    /// assert_eq!(interp.component_shape(), &[]);
    /// # Ok::<(), tsci_interpolate::GridInterpolationError>(())
    /// ```
    pub fn new(
        points: &[&[f64]],
        values: &[T],
        values_shape: &[usize],
        options: GridInterpolationOptions<T>,
    ) -> Result<Self, GridInterpolationError> {
        if points.is_empty() {
            return Err(GridInterpolationError::EmptyGrid);
        }
        if values_shape.len() < points.len() {
            return Err(GridInterpolationError::ValuesRankMismatch {
                grid_rank: points.len(),
                values_rank: values_shape.len(),
            });
        }

        let mut active_axes = Vec::new();
        for (axis_index, axis) in points.iter().enumerate() {
            if axis.is_empty() {
                return Err(GridInterpolationError::EmptyAxis { axis: axis_index });
            }
            if values_shape[axis_index] != axis.len() {
                return Err(GridInterpolationError::GridShapeMismatch {
                    axis: axis_index,
                    expected: axis.len(),
                    actual: values_shape[axis_index],
                });
            }
            validate_axis(axis, axis_index)?;
            if options.method == GridInterpolationMethod::Slinear {
                if let Some(index) = axis.iter().position(|coordinate| !coordinate.is_finite()) {
                    return Err(GridInterpolationError::SlinearNonFiniteAxis {
                        axis: axis_index,
                        index,
                    });
                }
                if axis.len() < 2 {
                    return Err(GridInterpolationError::SlinearAxisTooShort {
                        axis: axis_index,
                        length: axis.len(),
                    });
                }
            }
            if axis.len() > 1 {
                active_axes.push(axis_index);
            }
        }

        let corner_count = if options.method == GridInterpolationMethod::Nearest {
            1
        } else {
            let active = active_axes.len();
            if active >= usize::BITS as usize {
                return Err(GridInterpolationError::TooManyInterpolationCorners {
                    active_axes: active,
                });
            }
            1usize << active
        };
        let values_len = checked_product(values_shape, "values shape")?;
        if values_len != values.len() {
            return Err(GridInterpolationError::ValuesLengthMismatch {
                expected: values_len,
                actual: values.len(),
            });
        }
        let component_shape = values_shape[points.len()..].to_vec();
        let component_count = checked_product(&component_shape, "component shape")?;

        let mut strides = vec![0; points.len()];
        let mut stride = component_count;
        for axis_index in (0..points.len()).rev() {
            strides[axis_index] = stride;
            stride = stride.checked_mul(points[axis_index].len()).ok_or(
                GridInterpolationError::ShapeProductOverflow {
                    subject: "row-major grid stride",
                },
            )?;
        }

        Ok(Self {
            axes: points.iter().map(|axis| axis.to_vec()).collect(),
            values: values.to_vec(),
            strides,
            active_axes,
            component_shape,
            component_count,
            corner_count,
            options,
        })
    }

    /// Shape of trailing value components after the grid axes.
    ///
    /// For values shape `[nx, ny, channels]` on two axes, this returns
    /// `[channels]`. The flat evaluate output has logical shape
    /// [query_count, channels].
    ///
    /// ```
    /// use tsci_interpolate::{GridInterpolationOptions, RegularGridInterpolator};
    ///
    /// let x = [0.0, 1.0];
    /// let points = [&x[..]];
    /// let interp = RegularGridInterpolator::new(
    ///     &points, &[0.0, 1.0, 2.0, 3.0], &[2, 2], GridInterpolationOptions::default(),
    /// )?;
    /// assert_eq!(interp.component_shape(), &[2]);
    /// # Ok::<(), tsci_interpolate::GridInterpolationError>(())
    /// ```
    pub fn component_shape(&self) -> &[usize] {
        &self.component_shape
    }

    /// Evaluate a batch of points and return flat row-major values.
    ///
    /// Each point must have one coordinate per grid axis. For trailing
    /// component shape c, the output has logical shape
    /// [points.len(), c...]. NaN coordinates produce NaN values when
    /// bounds_error is false. Infinite query coordinates produce NaN for
    /// Linear and Slinear; Nearest selects the endpoint unless fill_value
    /// fills an out-of-bounds point.
    ///
    /// # Errors
    ///
    /// Returns QueryRankMismatch, OutOfBounds when bounds errors are enabled,
    /// or ShapeProductOverflow if the output length overflows usize.
    ///
    /// ```
    /// use tsci_interpolate::{GridInterpolationOptions, RegularGridInterpolator};
    ///
    /// let x = [0.0, 1.0];
    /// let points = [&x[..]];
    /// let interp = RegularGridInterpolator::new(
    ///     &points, &[0.0, 2.0], &[2], GridInterpolationOptions::default(),
    /// )?;
    /// let queries = [[0.25], [0.75]];
    /// let query_refs: Vec<&[f64]> = queries.iter().map(|point| point.as_slice()).collect();
    /// assert_eq!(interp.evaluate(&query_refs)?, [0.5, 1.5]);
    /// # Ok::<(), tsci_interpolate::GridInterpolationError>(())
    /// ```
    pub fn evaluate(&self, points: &[&[f64]]) -> Result<Vec<T>, GridInterpolationError> {
        let rank = self.axes.len();
        for (point_index, point) in points.iter().enumerate() {
            if point.len() != rank {
                return Err(GridInterpolationError::QueryRankMismatch {
                    point: point_index,
                    expected: rank,
                    actual: point.len(),
                });
            }
            if self.options.bounds_error {
                for (axis_index, (&coordinate, axis)) in point.iter().zip(&self.axes).enumerate() {
                    let (lower, upper) = bounds(axis);
                    if coordinate.is_nan() || coordinate < lower || coordinate > upper {
                        return Err(GridInterpolationError::OutOfBounds {
                            point: point_index,
                            axis: axis_index,
                            coordinate,
                            lower,
                            upper,
                        });
                    }
                }
            }
        }

        let output_len = points.len().checked_mul(self.component_count).ok_or(
            GridInterpolationError::ShapeProductOverflow {
                subject: "interpolation output",
            },
        )?;
        if rank == 1 && self.options.method != GridInterpolationMethod::Nearest {
            return Ok(self.evaluate_linear_1d(points, output_len));
        }
        let mut output = vec![T::zero(); output_len];
        let mut lower_indices = vec![0; rank];
        let mut axis_weights = vec![[1.0, 0.0]; rank];

        for (point_index, point) in points.iter().enumerate() {
            let output_start = point_index * self.component_count;
            let output_values = &mut output[output_start..output_start + self.component_count];

            if point.iter().any(|coordinate| coordinate.is_nan()) {
                output_values.fill(T::from_real(f64::NAN));
                continue;
            }

            let outside = point
                .iter()
                .zip(&self.axes)
                .any(|(&coordinate, axis)| is_outside(coordinate, axis));
            if outside && let Some(fill_value) = self.options.fill_value {
                output_values.fill(fill_value);
                continue;
            }

            if self.options.method != GridInterpolationMethod::Nearest
                && point
                    .iter()
                    .zip(&self.axes)
                    .any(|(&coordinate, axis)| axis.len() > 1 && coordinate.is_infinite())
            {
                output_values.fill(T::from_real(f64::NAN));
                continue;
            }

            match self.options.method {
                GridInterpolationMethod::Nearest => {
                    let mut value_offset = 0usize;
                    for (axis_index, (&coordinate, axis)) in
                        point.iter().zip(&self.axes).enumerate()
                    {
                        let index = nearest_index(axis, coordinate);
                        value_offset += index * self.strides[axis_index];
                    }
                    for (component, output_value) in output_values.iter_mut().enumerate() {
                        *output_value = self.values[value_offset + component];
                    }
                }
                GridInterpolationMethod::Linear | GridInterpolationMethod::Slinear => {
                    for (axis_index, (&coordinate, axis)) in
                        point.iter().zip(&self.axes).enumerate()
                    {
                        if axis.len() > 1 {
                            let (first, ascending) = locate(axis, coordinate);
                            let (lo, hi) = if ascending {
                                (axis[first], axis[first + 1])
                            } else {
                                (axis[first + 1], axis[first])
                            };
                            let fraction = fraction_between(coordinate, lo, hi);
                            lower_indices[axis_index] = first;
                            axis_weights[axis_index] = if ascending {
                                [1.0 - fraction, fraction]
                            } else {
                                [fraction, 1.0 - fraction]
                            };
                        }
                    }

                    // contraction-kernel-ok: each sparse corner gather contributes one scalar weight to this interpolation point; no dense matrix or solve is involved.
                    for corner in 0..self.corner_count {
                        let mut value_offset = 0usize;
                        let mut weight = 1.0;
                        for (active_index, &axis_index) in self.active_axes.iter().enumerate() {
                            let side = (corner >> active_index) & 1;
                            let index = lower_indices[axis_index] + side;
                            weight *= axis_weights[axis_index][side];
                            value_offset += index * self.strides[axis_index];
                        }
                        let scalar_weight = T::from_real(weight);
                        for (component, output_value) in output_values.iter_mut().enumerate() {
                            *output_value = *output_value
                                + self.values[value_offset + component] * scalar_weight;
                        }
                    }
                }
            }
        }
        Ok(output)
    }
    fn evaluate_linear_1d(&self, points: &[&[f64]], output_len: usize) -> Vec<T> {
        let axis = &self.axes[0];
        let batch = self.component_count;
        let (lower, upper) = bounds(axis);
        let ascending = axis[0] < axis[axis.len() - 1];
        let nan = T::from_real(f64::NAN);
        let mut output = Vec::with_capacity(output_len);
        for point in points {
            let query = point[0];
            if query.is_nan() {
                output.extend(std::iter::repeat_n(nan, batch));
            } else if let Some(fill) = self.options.fill_value
                && (query < lower || query > upper)
            {
                output.extend(std::iter::repeat_n(fill, batch));
            } else if axis.len() == 1 {
                output.extend_from_slice(&self.values);
            } else if query.is_infinite() {
                output.extend(std::iter::repeat_n(nan, batch));
            } else {
                let first = interval_start(axis, query, ascending);
                let (lo, hi) = if ascending {
                    (first, first + 1)
                } else {
                    (first + 1, first)
                };
                let fraction = fraction_between(query, axis[lo], axis[hi]);
                let low_weight = T::from_real(1.0 - fraction);
                let high_weight = T::from_real(fraction);
                let low = &self.values[lo * batch..(lo + 1) * batch];
                let high = &self.values[hi * batch..(hi + 1) * batch];
                // contraction-kernel-ok: these two grid neighbors are the
                // entire one-dimensional interpolation stencil.
                output.extend(
                    low.iter()
                        .zip(high)
                        .map(|(&a, &b)| a * low_weight + b * high_weight),
                );
            }
        }
        output
    }
}

/// Interpolate a batch of points on a regular grid in one call.
///
/// This constructs a RegularGridInterpolator and evaluates the supplied
/// points. Inputs, component layout, output order, methods, and boundary
/// semantics match that type.
///
/// # Errors
///
/// Returns any error from RegularGridInterpolator::new or evaluate.
///
/// ```
/// use tsci_interpolate::{GridInterpolationOptions, interpn};
///
/// let x = [0.0, 2.0];
/// let points = [&x[..]];
/// let values = [1.0, 5.0];
/// let values_shape = [2];
/// let xi = [[0.5], [1.5]];
/// let xi_refs: Vec<&[f64]> = xi.iter().map(|point| point.as_slice()).collect();
/// let result = interpn(
///     &points, &values, &values_shape, &xi_refs, GridInterpolationOptions::default(),
/// )?;
/// assert_eq!(result, [2.0, 4.0]);
/// # Ok::<(), tsci_interpolate::GridInterpolationError>(())
/// ```
pub fn interpn<T: Scalar>(
    points: &[&[f64]],
    values: &[T],
    values_shape: &[usize],
    xi: &[&[f64]],
    options: GridInterpolationOptions<T>,
) -> Result<Vec<T>, GridInterpolationError> {
    RegularGridInterpolator::new(points, values, values_shape, options)?.evaluate(xi)
}

fn checked_product(
    shape: &[usize],
    subject: &'static str,
) -> Result<usize, GridInterpolationError> {
    shape.iter().try_fold(1usize, |product, &dimension| {
        product
            .checked_mul(dimension)
            .ok_or(GridInterpolationError::ShapeProductOverflow { subject })
    })
}

fn validate_axis(axis: &[f64], axis_index: usize) -> Result<(), GridInterpolationError> {
    if let Some(index) = axis.iter().position(|coordinate| coordinate.is_nan()) {
        return Err(GridInterpolationError::NonMonotoneAxis {
            axis: axis_index,
            index,
            next: index,
        });
    }
    if axis.len() < 2 {
        return Ok(());
    }
    let ascending = axis[1] > axis[0];
    for (index, pair) in axis.windows(2).enumerate() {
        let monotone = if ascending {
            pair[1] > pair[0]
        } else {
            pair[1] < pair[0]
        };
        if !monotone {
            return Err(GridInterpolationError::NonMonotoneAxis {
                axis: axis_index,
                index,
                next: index + 1,
            });
        }
    }
    Ok(())
}

fn bounds(axis: &[f64]) -> (f64, f64) {
    let first = axis[0];
    let last = axis[axis.len() - 1];
    if first <= last {
        (first, last)
    } else {
        (last, first)
    }
}

fn is_outside(coordinate: f64, axis: &[f64]) -> bool {
    let (lower, upper) = bounds(axis);
    coordinate < lower || coordinate > upper
}

/// Locate an interval in the original order and report its orientation.
fn locate(axis: &[f64], coordinate: f64) -> (usize, bool) {
    let ascending = axis[0] < axis[axis.len() - 1];
    (interval_start(axis, coordinate, ascending), ascending)
}

fn interval_start(axis: &[f64], coordinate: f64, ascending: bool) -> usize {
    let insertion = if ascending {
        axis.partition_point(|&knot| knot <= coordinate)
    } else {
        axis.partition_point(|&knot| knot > coordinate)
    };
    insertion.saturating_sub(1).min(axis.len() - 2)
}

/// Compute the normalized coordinate without overflowing for a wide, finite interval.
fn fraction_between(coordinate: f64, first: f64, second: f64) -> f64 {
    let width = second - first;
    let numerator = coordinate - first;
    if (!width.is_finite() || !numerator.is_finite())
        && first.is_finite()
        && second.is_finite()
        && coordinate.is_finite()
    {
        (coordinate * 0.5 - first * 0.5) / (second * 0.5 - first * 0.5)
    } else {
        numerator / width
    }
}

fn nearest_index(axis: &[f64], coordinate: f64) -> usize {
    if axis.len() == 1 {
        return 0;
    }
    let (first, ascending) = locate(axis, coordinate);
    let (low, high) = if ascending {
        (first, first + 1)
    } else {
        (first + 1, first)
    };
    let (lo, hi) = (axis[low], axis[high]);
    let lower_is_nearest = if lo.is_finite() && hi.is_finite() {
        let midpoint = lo.midpoint(hi);
        if coordinate == midpoint {
            // The error-free subtraction needs headroom to reconstruct
            // the subtrahend. Halving preserves the distance comparison.
            let (coordinate, lo, hi) = if coordinate - lo > f64::MAX * 0.5 {
                (coordinate * 0.5, lo * 0.5, hi * 0.5)
            } else {
                (coordinate, lo, hi)
            };
            let left = coordinate - lo;
            let right = hi - coordinate;
            // An exact tie chooses the lower coordinate. If the rounded
            // midpoint hides an asymmetric interval, compare the fine parts
            // of the two differences as well.
            left < right
                || (left == right
                    && difference_tail(coordinate, lo, left)
                        <= difference_tail(hi, coordinate, right))
        } else {
            coordinate < midpoint
        }
    } else {
        fraction_between(coordinate, lo, hi) <= 0.5
    };
    if lower_is_nearest {
        low
    } else {
        high
    }
}
