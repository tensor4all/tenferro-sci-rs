//! `CubicSpline`: the C2 cubic spline through given values with SciPy's boundary conditions.
//!
//! Ported from SciPy 1.16.3, `scipy/interpolate/_cubic.py` (`CubicSpline.__init__` and
//! `CubicSpline._validate_bc`), commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`, BSD-3-Clause (the license
//! text ships with the crate as `LICENSE-BSD-3-Clause-scipy`). The knot slopes `s` solve the same tridiagonal
//! systems as SciPy; the translation differs in these ways:
//!
//! - the tridiagonal solves (`scipy.linalg.solve_banded` and, for `n = 3` with two not-a-knot ends, the dense
//!   `scipy.linalg.solve`; that 3 x 3 matrix is itself tridiagonal) go through colmat's partially pivoted
//!   tridiagonal LU, and a zero pivot is an error instead of NaN;
//! - the matrix is real, so a complex right-hand side is solved as two real columns (real and imaginary parts);
//! - the Hermite coefficients come from [`CubicHermiteSpline`], as in SciPy (where `CubicSpline` subclasses
//!   `CubicHermiteSpline`); this crate's implementation reaches the same cubic with extra overflow handling;
//! - the `axis` argument is not taken: the caller passes `[sample, batch...]` row-major data, which is `y` with
//!   SciPy's `axis` moved to the front.

use std::ops::Deref;

use super::{
    expected_samples, validate_knots, CubicHermiteSpline, Extrapolate, PPoly, PiecewiseError,
};
use crate::linalg::tridiagonal_solve;
use crate::Scalar;

/// A boundary condition at one end of a [`CubicSpline`].
///
/// The derivative values hold one entry per batch entry, in the row-major order of the batch shape (one entry for
/// scalar-valued data). They share the scalar type of the ordinates; complex derivative values need complex ordinates.
///
/// ```
/// use tsci_interpolate::{BcType, BoundaryCondition, CubicSpline};
///
/// // y(0) = 0, y(1) = 1 with y'(0) = 0 and y'(1) = 3 is x^3.
/// let bc = BcType::Ends {
///     start: BoundaryCondition::FirstDerivative(vec![0.0]),
///     end: BoundaryCondition::FirstDerivative(vec![3.0]),
/// };
/// let s = CubicSpline::with_options(&[0.0, 1.0], &[0.0, 1.0], &[], &bc, None).unwrap();
/// assert!((s.eval(&[0.5])[0] - 0.125).abs() < 1e-15);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum BoundaryCondition<T: Scalar> {
    /// The first two (last two) pieces are the same cubic. For two points it means the secant slope, and for
    /// three points with both ends not-a-knot the interpolating parabola.
    NotAKnot,
    /// The first derivative is zero (SciPy `'clamped'`).
    Clamped,
    /// The second derivative is zero (SciPy `'natural'`).
    Natural,
    /// The first derivative at this end, one value per batch entry (SciPy `(1, values)`).
    FirstDerivative(Vec<T>),
    /// The second derivative at this end, one value per batch entry (SciPy `(2, values)`).
    SecondDerivative(Vec<T>),
}

/// The boundary conditions of a [`CubicSpline`]: SciPy's `bc_type`.
///
/// `Periodic` applies to both ends and requires `y[0] == y[n - 1]` (within `1e-15` absolute plus `1e-15`
/// relative); it cannot be combined with another condition, which SciPy rejects with a `ValueError` and this type
/// makes unrepresentable. SciPy's other rejected inputs (an unknown string, a derivative order other than 1 or 2)
/// are unrepresentable here as well. The default is not-a-knot at both ends.
///
/// ```
/// use tsci_interpolate::{BcType, BoundaryCondition};
///
/// let default: BcType<f64> = BcType::default();
/// assert_eq!(
///     default,
///     BcType::Ends { start: BoundaryCondition::NotAKnot, end: BoundaryCondition::NotAKnot }
/// );
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum BcType<T: Scalar> {
    /// Periodic spline with period `x[n - 1] - x[0]`.
    Periodic,
    /// One condition at each end.
    Ends {
        /// Condition at `x[0]`.
        start: BoundaryCondition<T>,
        /// Condition at `x[n - 1]`.
        end: BoundaryCondition<T>,
    },
}

impl<T: Scalar> Default for BcType<T> {
    fn default() -> Self {
        Self::Ends {
            start: BoundaryCondition::NotAKnot,
            end: BoundaryCondition::NotAKnot,
        }
    }
}

/// An end condition after SciPy's `_validate_bc`: not-a-knot, or an order (1 or 2) with one value per batch entry.
enum Resolved<T> {
    NotAKnot,
    Derivative(u8, Vec<T>),
}

/// A twice continuously differentiable cubic spline through the given values, SciPy's `CubicSpline`.
///
/// The spline is stored as a [`PPoly`]; methods of [`PPoly`] are available through `Deref`, and
/// [`as_ppoly`](Self::as_ppoly) and [`into_ppoly`](Self::into_ppoly) give the polynomial itself. Ordinates may be
/// real (`f64`) or complex; the knot slopes come from real tridiagonal systems solved by colmat, with the real
/// and imaginary parts of a complex right-hand side as separate columns.
///
/// ```
/// use tsci_interpolate::CubicSpline;
///
/// let x = [0.0, 1.0, 2.0, 3.0, 4.0];
/// let y: Vec<f64> = x.iter().map(|t| t * t * t).collect();
/// // Not-a-knot reproduces a cubic exactly.
/// let s = CubicSpline::new(&x, &y).unwrap();
/// assert!((s.eval(&[2.5])[0] - 15.625).abs() < 1e-12);
/// assert!((s.derivative(1).eval(&[2.5])[0] - 18.75).abs() < 1e-11);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct CubicSpline<T: Scalar> {
    ppoly: PPoly<T>,
}

impl<T: Scalar> CubicSpline<T> {
    /// Builds a scalar-valued not-a-knot spline with extrapolation enabled.
    ///
    /// # Errors
    ///
    /// As [`with_options`](Self::with_options).
    ///
    /// ```
    /// use tsci_interpolate::CubicSpline;
    ///
    /// let s = CubicSpline::new(&[0.0, 1.0, 2.0, 3.0], &[0.0, 1.0, 8.0, 27.0]).unwrap();
    /// assert!((s.eval(&[1.5])[0] - 3.375).abs() < 1e-13);
    /// ```
    pub fn new(x: &[f64], y: &[T]) -> Result<Self, PiecewiseError> {
        Self::with_options(x, y, &[], &BcType::default(), None)
    }

    /// Builds a spline for flattened `[sample, batch...]` ordinates with the given boundary conditions.
    ///
    /// `y` is SciPy's `y` with `axis` moved to the front, flattened row-major; `batch_shape` is the remaining
    /// shape (`&[]` for scalar-valued data). `extrapolate = None` is SciPy's default: periodic for
    /// [`BcType::Periodic`] and enabled otherwise.
    ///
    /// As in SciPy, two points replace a not-a-knot (or periodic) end by the secant slope, and three points with
    /// not-a-knot at both ends give the parabola through them. Non-finite derivative values are not checked, and
    /// propagate as in SciPy.
    ///
    /// # Errors
    ///
    /// Returns [`PiecewiseError::TooFewKnots`], [`PiecewiseError::NonFiniteKnot`] or
    /// [`PiecewiseError::NotStrictlyIncreasing`] for invalid knots, [`PiecewiseError::BatchShapeTooLarge`],
    /// [`PiecewiseError::SampleLength`] or [`PiecewiseError::SizeOverflow`] for inconsistent shapes,
    /// [`PiecewiseError::NonFiniteValue`] for a non-finite ordinate,
    /// [`PiecewiseError::KnotSpacingOverflow`] when a knot spacing overflows (SciPy returns NaN),
    /// [`PiecewiseError::BoundaryValueLength`] when a derivative value list does not have one entry per batch entry,
    /// [`PiecewiseError::PeriodicEndpointMismatch`] when periodic data do not close, and
    /// [`PiecewiseError::SingularSystem`] if the tridiagonal system has a zero pivot (SciPy returns NaN or infinity).
    /// Returns [`PiecewiseError::UnrepresentableCoefficients`] if finite data produce non-finite power coefficients.
    ///
    /// ```
    /// use tsci_interpolate::{BcType, CubicSpline, Extrapolate};
    ///
    /// // Two columns of a periodic spline; the first and last rows agree.
    /// let x = [0.0, 1.0, 2.0, 3.0];
    /// let y = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    /// let s = CubicSpline::with_options(&x, &y, &[2], &BcType::Periodic, None).unwrap();
    /// assert_eq!(s.extrapolate(), Extrapolate::Periodic);
    /// let at_start = s.eval(&[0.0, 3.0]);
    /// assert!((at_start[0] - at_start[2]).abs() < 1e-14);
    /// ```
    pub fn with_options(
        x: &[f64],
        y: &[T],
        batch_shape: &[usize],
        bc: &BcType<T>,
        extrapolate: Option<Extrapolate>,
    ) -> Result<Self, PiecewiseError> {
        validate_knots(x, true)?;
        let batch = expected_samples(x, batch_shape, "y", y.len())?;
        if let Some(index) = y.iter().position(|value| !value.is_finite()) {
            return Err(PiecewiseError::NonFiniteValue { what: "y", index });
        }
        let dx: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        if let Some(interval) = dx.iter().position(|d| !d.is_finite()) {
            return Err(PiecewiseError::KnotSpacingOverflow { interval });
        }
        let n = x.len();
        let periodic = matches!(bc, BcType::Periodic);
        if periodic {
            // numpy.allclose(y[0], y[-1], rtol=1e-15, atol=1e-15): |a - b| <= atol + rtol * |b|.
            let (first, last) = (&y[..batch], &y[(n - 1) * batch..]);
            let close = |a: T, b: T| (a - b).abs() <= 1e-15 + 1e-15 * b.abs();
            if let Some(component) = first.iter().zip(last).position(|(&a, &b)| !close(a, b)) {
                return Err(PiecewiseError::PeriodicEndpointMismatch { component });
            }
        }
        let (mut start, mut end) = match bc {
            BcType::Periodic => (Resolved::NotAKnot, Resolved::NotAKnot),
            BcType::Ends { start, end } => {
                (resolve(start, batch, "start")?, resolve(end, batch, "end")?)
            }
        };
        let extrapolate = extrapolate.unwrap_or(if periodic {
            Extrapolate::Periodic
        } else {
            Extrapolate::Enabled
        });
        let slopes = if batch == 0 {
            Vec::new()
        } else {
            // slope[i] = (y[i + 1] - y[i]) / dx[i]
            let slope: Vec<T> = (0..(n - 1) * batch)
                .map(|k| (y[k + batch] - y[k]).fdiv(T::from_real(dx[k / batch])))
                .collect();
            if n == 2 {
                // Not-a-knot and periodic (resolved to not-a-knot above) both mean the secant slope here (SciPy: "this change is just a convention").
                if matches!(start, Resolved::NotAKnot) {
                    start = Resolved::Derivative(1, slope.clone());
                }
                if matches!(end, Resolved::NotAKnot) {
                    end = Resolved::Derivative(1, slope.clone());
                }
            }
            solve_slopes(x, &dx, y, &slope, batch, periodic && n > 2, &start, &end)?
        };
        let hermite = CubicHermiteSpline::with_options(x, y, &slopes, batch_shape, extrapolate)?;
        Ok(Self {
            ppoly: hermite.into_ppoly(),
        })
    }

    /// Borrows the shared piecewise-polynomial representation.
    ///
    /// ```
    /// use tsci_interpolate::CubicSpline;
    ///
    /// let s = CubicSpline::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
    /// assert_eq!(s.as_ppoly().degree(), 3);
    /// ```
    pub fn as_ppoly(&self) -> &PPoly<T> {
        &self.ppoly
    }

    /// Consumes the spline and returns its [`PPoly`].
    ///
    /// ```
    /// use tsci_interpolate::CubicSpline;
    ///
    /// let s = CubicSpline::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
    /// assert_eq!(s.into_ppoly().eval(&[0.5]), vec![0.5]);
    /// ```
    pub fn into_ppoly(self) -> PPoly<T> {
        self.ppoly
    }
}

impl<T: Scalar> Deref for CubicSpline<T> {
    type Target = PPoly<T>;

    fn deref(&self) -> &Self::Target {
        &self.ppoly
    }
}

/// SciPy's `_validate_bc` for one end: `clamped` and `natural` become derivative conditions with zero values.
fn resolve<T: Scalar>(
    bc: &BoundaryCondition<T>,
    batch: usize,
    side: &'static str,
) -> Result<Resolved<T>, PiecewiseError> {
    let values = |order: u8, v: &[T]| {
        if v.len() != batch {
            return Err(PiecewiseError::BoundaryValueLength {
                side,
                actual: v.len(),
                expected: batch,
            });
        }
        Ok(Resolved::Derivative(order, v.to_vec()))
    };
    match bc {
        BoundaryCondition::NotAKnot => Ok(Resolved::NotAKnot),
        BoundaryCondition::Clamped => Ok(Resolved::Derivative(1, vec![T::zero(); batch])),
        BoundaryCondition::Natural => Ok(Resolved::Derivative(2, vec![T::zero(); batch])),
        BoundaryCondition::FirstDerivative(v) => values(1, v),
        BoundaryCondition::SecondDerivative(v) => values(2, v),
    }
}

/// Packs the `rows x batch` right-hand side (row-major, `rhs[row * batch + e]`) into real columns: the real parts of
/// every batch entry, then, for complex data, the imaginary parts.
fn pack<T: Scalar>(rhs: &[T], rows: usize, batch: usize) -> Vec<f64> {
    let parts = if T::IS_COMPLEX { 2 } else { 1 };
    let mut columns = Vec::with_capacity(rows * batch * parts);
    for part in 0..parts {
        for e in 0..batch {
            columns.extend((0..rows).map(|row| {
                let v = rhs[row * batch + e];
                if part == 0 {
                    v.re()
                } else {
                    v.im()
                }
            }));
        }
    }
    columns
}

/// Inverse of [`pack`] for the first `rows x batch x parts` entries of `columns`.
fn unpack<T: Scalar>(columns: &[f64], rows: usize, batch: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(rows * batch);
    for row in 0..rows {
        for e in 0..batch {
            let re = columns[e * rows + row];
            let im = if T::IS_COMPLEX {
                columns[(batch + e) * rows + row]
            } else {
                0.0
            };
            out.push(T::from_parts(re, im));
        }
    }
    out
}

fn singular(index: usize) -> PiecewiseError {
    PiecewiseError::SingularSystem { index }
}

#[allow(clippy::too_many_arguments)]
fn solve_slopes<T: Scalar>(
    x: &[f64],
    dx: &[f64],
    y: &[T],
    slope: &[T],
    batch: usize,
    periodic: bool,
    start: &Resolved<T>,
    end: &Resolved<T>,
) -> Result<Vec<T>, PiecewiseError> {
    let n = x.len();
    let real = |v: f64| T::from_real(v);
    let sl = |i: usize, e: usize| slope[i * batch + e];
    let row_values = |f: &dyn Fn(usize) -> T| -> Vec<T> { (0..batch).map(f).collect() };

    // Both ends not-a-knot with three points: the parabola through them. The system
    // [1 1 0; dx1 2 (dx0 + dx1) dx0; 0 1 1] s = b is tridiagonal.
    if n == 3
        && matches!(start, Resolved::NotAKnot)
        && matches!(end, Resolved::NotAKnot)
        && !periodic
    {
        let (mut lower, mut diag, mut upper) = (
            vec![dx[1], 1.0],
            vec![1.0, 2.0 * (dx[0] + dx[1]), 1.0],
            vec![1.0, dx[0]],
        );
        let mut b = Vec::with_capacity(3 * batch);
        b.extend(row_values(&|e| real(2.0) * sl(0, e)));
        b.extend(row_values(&|e| {
            real(3.0) * (real(dx[0]) * sl(1, e) + real(dx[1]) * sl(0, e))
        }));
        b.extend(row_values(&|e| real(2.0) * sl(1, e)));
        let mut columns = pack(&b, 3, batch);
        let ncols = columns.len() / 3;
        tridiagonal_solve(&mut lower, &mut diag, &mut upper, &mut columns, ncols)
            .map_err(singular)?;
        return Ok(unpack(&columns, 3, batch));
    }
    // Periodic with three points: closed form (SciPy computes the derivatives manually).
    if n == 3 && periodic {
        let inverse_sum = 1.0 / dx[0] + 1.0 / dx[1];
        let mut out = Vec::with_capacity(3 * batch);
        let t: Vec<T> = (0..batch)
            .map(|e| {
                (sl(0, e).fdiv(real(dx[0])) + sl(1, e).fdiv(real(dx[1]))).fdiv(real(inverse_sum))
            })
            .collect();
        for _ in 0..3 {
            out.extend_from_slice(&t);
        }
        return Ok(out);
    }

    // The general system: row i = 1..n-2 reads
    //   dx[i] s[i-1] + 2 (dx[i-1] + dx[i]) s[i] + dx[i-1] s[i+1] = 3 (dx[i] slope[i-1] + dx[i-1] slope[i]).
    let mut lower = vec![0.0; n - 1];
    let mut diag = vec![0.0; n];
    let mut upper = vec![0.0; n - 1];
    let mut b: Vec<T> = vec![T::zero(); n * batch];
    for i in 1..n - 1 {
        diag[i] = 2.0 * (dx[i - 1] + dx[i]);
        upper[i] = dx[i - 1];
        lower[i - 1] = dx[i];
        for e in 0..batch {
            b[i * batch + e] =
                real(3.0) * (real(dx[i]) * sl(i - 1, e) + real(dx[i - 1]) * sl(i, e));
        }
    }

    if periodic {
        // n - 1 unknowns after s[n-1] = s[0]; the condensed (n - 2) x (n - 2) tridiagonal system has the
        // two right-hand sides b1 (the data) and b2 (the periodic corner coupling).
        let m = n - 2;
        diag[0] = 2.0 * (dx[n - 2] + dx[0]);
        upper[0] = dx[n - 2];
        let (a_m1_0, a_m1_m2, a_m1_m1) = (dx[n - 3], dx[n - 2], 2.0 * (dx[n - 2] + dx[n - 3]));
        for (e, value) in b[..batch].iter_mut().enumerate() {
            *value = real(3.0) * (real(dx[0]) * sl(n - 2, e) + real(dx[n - 2]) * sl(0, e));
        }
        let last: Vec<T> = (0..batch)
            .map(|e| real(3.0) * (real(dx[n - 2]) * sl(n - 3, e) + real(dx[n - 3]) * sl(n - 2, e)))
            .collect();
        let b1: Vec<T> = b[..m * batch].to_vec();
        let mut columns = pack(&b1, m, batch);
        let b1_columns = columns.len() / m;
        let mut b2 = vec![0.0; m];
        b2[0] = -dx[0];
        b2[m - 1] = -dx[n - 4];
        columns.extend_from_slice(&b2);
        let (mut lo, mut di, mut up) = (
            lower[..m - 1].to_vec(),
            diag[..m].to_vec(),
            upper[..m - 1].to_vec(),
        );
        tridiagonal_solve(&mut lo, &mut di, &mut up, &mut columns, b1_columns + 1)
            .map_err(singular)?;
        let s1: Vec<T> = unpack(&columns[..b1_columns * m], m, batch);
        let s2 = &columns[b1_columns * m..];
        let denominator = a_m1_m1 + a_m1_0 * s2[0] + a_m1_m2 * s2[m - 1];
        if denominator == 0.0 || !denominator.is_finite() {
            return Err(singular(m));
        }
        let mut s = vec![T::zero(); n * batch];
        for e in 0..batch {
            let numerator =
                last[e] - real(a_m1_0) * s1[e] - real(a_m1_m2) * s1[(m - 1) * batch + e];
            let corner = numerator.fdiv(real(denominator));
            for i in 0..m {
                s[i * batch + e] = s1[i * batch + e] + corner * real(s2[i]);
            }
            s[(n - 2) * batch + e] = corner;
            s[(n - 1) * batch + e] = s[e];
        }
        return Ok(s);
    }

    match start {
        Resolved::NotAKnot => {
            let d_start = x[2] - x[0];
            diag[0] = dx[1];
            upper[0] = d_start;
            for (e, value) in b[..batch].iter_mut().enumerate() {
                *value = ((real(dx[0] + 2.0 * d_start) * real(dx[1]) * sl(0, e))
                    + real(dx[0] * dx[0]) * sl(1, e))
                .fdiv(real(d_start));
            }
        }
        Resolved::Derivative(1, v) => {
            diag[0] = 1.0;
            upper[0] = 0.0;
            b[..batch].copy_from_slice(v);
        }
        Resolved::Derivative(_, v) => {
            diag[0] = 2.0 * dx[0];
            upper[0] = dx[0];
            for e in 0..batch {
                b[e] = real(-0.5) * v[e] * real(dx[0] * dx[0]) + real(3.0) * (y[batch + e] - y[e]);
            }
        }
    }
    let row = (n - 1) * batch;
    match end {
        Resolved::NotAKnot => {
            let d_end = x[n - 1] - x[n - 3];
            diag[n - 1] = dx[n - 3];
            lower[n - 2] = d_end;
            for e in 0..batch {
                b[row + e] = (real(dx[n - 2] * dx[n - 2]) * sl(n - 3, e)
                    + real(2.0 * d_end + dx[n - 2]) * real(dx[n - 3]) * sl(n - 2, e))
                .fdiv(real(d_end));
            }
        }
        Resolved::Derivative(1, v) => {
            diag[n - 1] = 1.0;
            lower[n - 2] = 0.0;
            b[row..row + batch].copy_from_slice(v);
        }
        Resolved::Derivative(_, v) => {
            diag[n - 1] = 2.0 * dx[n - 2];
            lower[n - 2] = dx[n - 2];
            for e in 0..batch {
                b[row + e] = real(0.5) * v[e] * real(dx[n - 2] * dx[n - 2])
                    + real(3.0) * (y[row + e] - y[row - batch + e]);
            }
        }
    }
    let mut columns = pack(&b, n, batch);
    let ncols = columns.len() / n;
    tridiagonal_solve(&mut lower, &mut diag, &mut upper, &mut columns, ncols).map_err(singular)?;
    Ok(unpack(&columns, n, batch))
}
