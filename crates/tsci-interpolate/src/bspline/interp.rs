use super::error::BSplineError;
use super::kernel::{de_boor, find_interval};
use super::periodic::{periodic_knots, periodic_spline};
use super::spline::BSpline;
use crate::linalg::banded_solve;
use crate::piecewise::{batch_len, Extrapolate};
use crate::Scalar;

/// The condition at one end of an interpolation interval, one side of SciPy's `bc_type` pair.
///
/// Derivative values hold one entry per batch entry (row-major `batch_shape`; one entry for scalar-valued data) and have the
/// scalar type of the ordinates.
///
/// ```
/// use tsci_interpolate::SplineEnd;
///
/// // first and second derivative prescribed at one end
/// let end = SplineEnd::Derivatives(vec![(1, vec![0.5]), (2, vec![-1.0])]);
/// assert_eq!(end, SplineEnd::Derivatives(vec![(1, vec![0.5]), (2, vec![-1.0])]));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum SplineEnd<T: Scalar> {
    /// No condition (`None` in SciPy's pair).
    Free,
    /// The first derivative is zero (`"clamped"`).
    Clamped,
    /// The second derivative is zero (`"natural"`).
    Natural,
    /// Prescribed derivatives, `(order, values)` pairs with `order <= k` (order 0 prescribes the value itself).
    Derivatives(Vec<(usize, Vec<T>)>),
}

/// SciPy's `bc_type` of `make_interp_spline`.
///
/// With [`NotAKnot`](Self::NotAKnot) (`None` or `"not-a-knot"`), the knots come from the abscissae (de Boor's not-a-knot
/// rule) and no conditions are prescribed; with [`Ends`](Self::Ends) the knots are `[x[0]] * k + x + [x[-1]] * k` and the
/// `k - 1` conditions of the two ends complete the system; [`Periodic`](Self::Periodic) makes the value and the first
/// `k - 1` derivatives agree at the ends. `Ends { Free, Free }` is SciPy's `(None, None)` and gives the
/// not-a-knot knots. Several conditions at one end are allowed, in any order.
///
/// ```
/// use tsci_interpolate::{make_interp_spline, InterpBc, SplineEnd};
///
/// // y = x^2 with y'(0) = 0 (clamped) and y''(1) = 2: the cubic through three points is the parabola
/// let x = [0.0, 0.5, 1.0];
/// let y = [0.0, 0.25, 1.0];
/// let bc = InterpBc::Ends { left: SplineEnd::Clamped, right: SplineEnd::Derivatives(vec![(2, vec![2.0])]) };
/// let s = make_interp_spline(&x, &y, &[], 3, None, &bc).unwrap();
/// assert!((s.eval(&[0.75])[0] - 0.5625).abs() < 1e-14);
/// ```
#[derive(Clone, Debug, PartialEq, Default)]
pub enum InterpBc<T: Scalar> {
    /// `None` or `"not-a-knot"`.
    #[default]
    NotAKnot,
    /// `"periodic"`.
    Periodic,
    /// Conditions at the two ends.
    Ends {
        /// At `x[0]`.
        left: SplineEnd<T>,
        /// At `x[-1]`.
        right: SplineEnd<T>,
    },
}

impl<T: Scalar> InterpBc<T> {
    /// `"clamped"`: zero first derivative at both ends.
    ///
    /// ```
    /// use tsci_interpolate::{InterpBc, SplineEnd};
    ///
    /// assert_eq!(
    ///     InterpBc::<f64>::clamped(),
    ///     InterpBc::Ends { left: SplineEnd::Clamped, right: SplineEnd::Clamped }
    /// );
    /// ```
    pub fn clamped() -> Self {
        Self::Ends {
            left: SplineEnd::Clamped,
            right: SplineEnd::Clamped,
        }
    }

    /// `"natural"`: zero second derivative at both ends.
    ///
    /// ```
    /// use tsci_interpolate::{InterpBc, SplineEnd};
    ///
    /// assert_eq!(
    ///     InterpBc::<f64>::natural(),
    ///     InterpBc::Ends { left: SplineEnd::Natural, right: SplineEnd::Natural }
    /// );
    /// ```
    pub fn natural() -> Self {
        Self::Ends {
            left: SplineEnd::Natural,
            right: SplineEnd::Natural,
        }
    }
}

/// SciPy's `_not_a_knot`: the knot vector of the not-a-knot interpolant (de Boor, XIII(12)); for even `k` the Greville-like
/// midpoints with the second and second-to-last omitted.
fn not_a_knot(x: &[f64], k: usize) -> Vec<f64> {
    let (half, source): (usize, Vec<f64>) = if k % 2 == 1 {
        (k.div_ceil(2), x.to_vec())
    } else {
        (k / 2, x.windows(2).map(|w| (w[1] + w[0]) / 2.0).collect())
    };
    // t[k2:-k2] with Python's clamping of the bounds
    let end = source.len().saturating_sub(half);
    let inner = if half < end { &source[half..end] } else { &[] };
    let mut t = vec![x[0]; k + 1];
    t.extend_from_slice(inner);
    t.extend(std::iter::repeat_n(x[x.len() - 1], k + 1));
    t
}

/// SciPy's `_augknt`: `k` extra copies of each end around `x`.
fn augknt(x: &[f64], k: usize) -> Vec<f64> {
    let mut t = vec![x[0]; k];
    t.extend_from_slice(x);
    t.extend(std::iter::repeat_n(x[x.len() - 1], k));
    t
}

/// A square band matrix in LAPACK general band storage (column-major, `2 kl + ku + 1` rows, `A[i, j]` at row `kl + ku + i - j`).
pub(crate) struct Band {
    pub(crate) data: Vec<f64>,
    rows: usize,
    kl: usize,
    ku: usize,
}

impl Band {
    pub(crate) fn new(n: usize, kl: usize, ku: usize) -> Self {
        let rows = 2 * kl + ku + 1;
        Self {
            data: vec![0.0; rows * n],
            rows,
            kl,
            ku,
        }
    }

    /// `A[row, column] = value`. An entry outside the band means the knots violate the Schoenberg-Whitney conditions
    /// (the system is singular); SciPy's compiled code writes out of bounds there.
    pub(crate) fn set(
        &mut self,
        row: usize,
        column: usize,
        value: f64,
    ) -> Result<(), BSplineError> {
        let slot = (self.kl + self.ku + row)
            .checked_sub(column)
            .filter(|&slot| slot < self.rows);
        match slot {
            Some(slot) => {
                self.data[column * self.rows + slot] = value;
                Ok(())
            }
            None => Err(BSplineError::SingularSystem { index: row }),
        }
    }
}

/// A column-major real right-hand side that carries each complex entry as a real and an imaginary column.
pub(crate) struct Rhs {
    pub(crate) data: Vec<f64>,
    rows: usize,
    batch: usize,
    complex: bool,
}

impl Rhs {
    pub(crate) fn new<T: Scalar>(rows: usize, batch: usize) -> Self {
        let cols = if T::IS_COMPLEX { 2 * batch } else { batch };
        Self {
            data: vec![0.0; rows * cols],
            rows,
            batch,
            complex: T::IS_COMPLEX,
        }
    }

    pub(crate) fn cols(&self) -> usize {
        if self.complex {
            2 * self.batch
        } else {
            self.batch
        }
    }

    pub(crate) fn set<T: Scalar>(&mut self, row: usize, entry: usize, value: T) {
        self.data[entry * self.rows + row] = value.re();
        if self.complex {
            self.data[(self.batch + entry) * self.rows + row] = value.im();
        }
    }

    /// The solution as `[row, batch...]` scalars.
    pub(crate) fn into_scalars<T: Scalar>(self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.rows * self.batch);
        for row in 0..self.rows {
            for entry in 0..self.batch {
                let re = self.data[entry * self.rows + row];
                let im = if self.complex {
                    self.data[(self.batch + entry) * self.rows + row]
                } else {
                    0.0
                };
                out.push(T::from_parts(re, im));
            }
        }
        out
    }
}

/// The conditions of one end after SciPy's `_convert_string_aliases` and `_process_deriv_spec`: orders and one value per batch entry.
struct Conditions<T> {
    orders: Vec<usize>,
    values: Vec<Vec<T>>,
}

fn resolve<T: Scalar>(
    end: &SplineEnd<T>,
    side: &'static str,
    k: usize,
    batch: usize,
) -> Result<Conditions<T>, BSplineError> {
    let (orders, values) = match end {
        SplineEnd::Free => (vec![], vec![]),
        SplineEnd::Clamped => (vec![1], vec![vec![T::zero(); batch]]),
        SplineEnd::Natural => (vec![2], vec![vec![T::zero(); batch]]),
        SplineEnd::Derivatives(list) => (
            list.iter().map(|(order, _)| *order).collect(),
            list.iter().map(|(_, values)| values.clone()).collect(),
        ),
    };
    if let Some(&order) = orders.iter().find(|&&order| order > k) {
        return Err(BSplineError::BadBoundaryOrder {
            side,
            order,
            degree: k,
        });
    }
    for (&order, values) in orders.iter().zip(&values) {
        if values.len() != batch {
            return Err(BSplineError::BoundaryValueLength {
                side,
                order,
                actual: values.len(),
                expected: batch,
            });
        }
    }
    Ok(Conditions { orders, values })
}

/// Builds the interpolating spline of degree `k` through `(x[i], y[i])`, SciPy's `make_interp_spline`.
///
/// `y` is `[sample, batch...]` row-major (SciPy's `y` with `axis` moved to the front) and `batch_shape` the trailing shape
/// (`&[]` for scalar-valued data). `t` are optional knots (`len(x) + k + 1` or more, see [`InterpBc`] for the number that
/// the boundary conditions need) and `bc` is SciPy's `bc_type`. Ordinates are real or complex (the system is real, so a
/// complex right-hand side is solved as separate real and imaginary columns).
///
/// The collocation system is banded (`k` sub- and super-diagonals) and is solved with colmat's partially pivoted banded
/// LU, as SciPy does with LAPACK's `gbsv`. The periodic system is solved as SciPy does, by the Woodbury formula over
/// a banded matrix (colmat's banded LU) and a dense `2 floor(k / 2)` square correction (colmat's dense LU); for `len(x) <= k`
/// SciPy solves the full `(n + k - 1)` dense system, and so does this function (colmat's dense LU).
///
/// Degrees 0 and 1 without user knots are SciPy's special cases: the coefficients are `y`, and the knots `x` (with the
/// last repeated) or `x` with both ends repeated. A periodic request with `k <= 1` returns that plain interpolant
/// (SciPy does too; it is not periodic).
///
/// # Errors
///
/// [`BSplineError::NonFiniteInput`] (`x`, `y` or `t`), [`BSplineError::TooFewPoints`],
/// [`BSplineError::SampleLength`], [`BSplineError::PeriodicEndpointMismatch`] (the test is SciPy's
/// `numpy.allclose(y[0], y[-1], rtol = 1e-5, atol = 1e-15)`), [`BSplineError::DuplicateX`],
/// [`BSplineError::XNotIncreasing`], [`BSplineError::TooMuchInfo`] (knots or conditions with `k = 0`, conditions with `k = 1`
/// and no knots), [`BSplineError::PeriodicKnotsGiven`], [`BSplineError::KnotsNotSorted`], [`BSplineError::KnotsTooFew`],
/// [`BSplineError::OutOfBounds`] (a point outside `t[k]..t[n]`), [`BSplineError::BadBoundaryOrder`],
/// [`BSplineError::DerivativeCount`] (the conditions do not number `len(t) - k - 1 - len(x)`),
/// [`BSplineError::BoundaryValueLength`] and [`BSplineError::SingularSystem`] (a zero pivot, which SciPy reports as
/// `LinAlgError`, or a row the knots place outside the band, where SciPy's compiled code writes out of bounds).
///
/// ```
/// use tsci_interpolate::{make_interp_spline, InterpBc};
///
/// // Cubic interpolation of sin on a uniform grid with SciPy's default not-a-knot ends.
/// let x: Vec<f64> = (0..9).map(|i| 0.25 * i as f64).collect();
/// let y: Vec<f64> = x.iter().map(|v| v.sin()).collect();
/// let s = make_interp_spline(&x, &y, &[], 3, None, &InterpBc::NotAKnot).unwrap();
/// assert!((s.eval(&[0.6])[0] - 0.6_f64.sin()).abs() < 1e-4);
/// // it passes through the data
/// for (xi, yi) in x.iter().zip(&y) {
///     assert!((s.eval(&[*xi])[0] - yi).abs() < 1e-13);
/// }
/// ```
pub fn make_interp_spline<T: Scalar>(
    x: &[f64],
    y: &[T],
    batch_shape: &[usize],
    k: usize,
    t: Option<&[f64]>,
    bc: &InterpBc<T>,
) -> Result<BSpline<T>, BSplineError> {
    let batch = batch_len(batch_shape)
        .map_err(|_| BSplineError::BatchShapeTooLarge(batch_shape.to_vec()))?;
    if let Some(index) = x.iter().position(|v| !v.is_finite()) {
        return Err(BSplineError::NonFiniteInput { what: "x", index });
    }
    if let Some(index) = y.iter().position(|v| !v.is_finite()) {
        return Err(BSplineError::NonFiniteInput { what: "y", index });
    }
    let n = x.len();
    if n < 2 {
        return Err(BSplineError::TooFewPoints { len: n });
    }
    let expected = n
        .checked_mul(batch)
        .ok_or_else(|| BSplineError::BatchShapeTooLarge(batch_shape.to_vec()))?;
    if y.len() != expected {
        return Err(BSplineError::SampleLength {
            what: "y",
            actual: y.len(),
            expected,
        });
    }
    let periodic = matches!(bc, InterpBc::Periodic);
    if periodic {
        // numpy.allclose(y[0], y[-1], atol=1e-15) with the default rtol = 1e-5: |a - b| <= atol + rtol * |b|
        let (first, last) = (&y[..batch], &y[(n - 1) * batch..]);
        let close = |a: T, b: T| (a - b).abs() <= 1e-15 + 1e-5 * b.abs();
        if let Some(component) = first.iter().zip(last).position(|(&a, &b)| !close(a, b)) {
            return Err(BSplineError::PeriodicEndpointMismatch { component });
        }
    }
    if let Some(index) = x.windows(2).position(|w| w[0] == w[1]) {
        return Err(BSplineError::DuplicateX { index: index + 1 });
    }
    if let Some(index) = x.windows(2).position(|w| w[1] < w[0]) {
        return Err(BSplineError::XNotIncreasing { index: index + 1 });
    }
    let (left_end, right_end) = match bc {
        InterpBc::Ends { left, right } => (left, right),
        _ => (&SplineEnd::Free, &SplineEnd::Free),
    };
    let ends_free = matches!(left_end, SplineEnd::Free) && matches!(right_end, SplineEnd::Free);
    let plain = |t: Vec<f64>| -> BSpline<T> {
        BSpline::from_parts(
            t,
            y.to_vec(),
            k,
            batch_shape.to_vec(),
            batch,
            Extrapolate::Enabled,
        )
    };
    if k == 0 {
        if t.is_some() || !ends_free {
            return Err(BSplineError::TooMuchInfo { degree: 0 });
        }
        let mut knots = x.to_vec();
        knots.push(x[n - 1]);
        return Ok(plain(knots));
    }
    if k == 1 && t.is_none() {
        if !ends_free {
            return Err(BSplineError::TooMuchInfo { degree: 1 });
        }
        let mut knots = vec![x[0]];
        knots.extend_from_slice(x);
        knots.push(x[n - 1]);
        return Ok(plain(knots));
    }
    if periodic && t.is_some() {
        return Err(BSplineError::PeriodicKnotsGiven);
    }
    let knots: Vec<f64> = match t {
        Some(t) => t.to_vec(),
        None if ends_free => {
            if periodic {
                periodic_knots(x, k)
            } else {
                not_a_knot(x, k)
            }
        }
        None => augknt(x, k),
    };
    if let Some(index) = knots.iter().position(|v| !v.is_finite()) {
        return Err(BSplineError::NonFiniteInput { what: "t", index });
    }
    if let Some(index) = knots.windows(2).position(|w| w[1] < w[0]) {
        return Err(BSplineError::KnotsNotSorted { index: index + 1 });
    }
    if knots.len() < n + k + 1 {
        return Err(BSplineError::KnotsTooFew {
            actual: knots.len(),
            needed: n + k + 1,
        });
    }
    let nt = knots.len() - k - 1;
    // SciPy tests `x[-1] > t[-k]`, which admits points between t[nt] and t[nt + 1]; its compiled code then
    // indexes outside the band. The base interval is the contract here.
    if x[0] < knots[k] {
        return Err(BSplineError::OutOfBounds { value: x[0] });
    }
    if x[n - 1] > knots[nt] {
        return Err(BSplineError::OutOfBounds { value: x[n - 1] });
    }
    if periodic {
        return periodic_spline(x, y, batch_shape, batch, &knots, k);
    }

    let left = resolve(left_end, "left", k, batch)?;
    let right = resolve(right_end, "right", k, batch)?;
    let (nleft, nright) = (left.orders.len(), right.orders.len());
    if nt - n != nleft + nright {
        return Err(BSplineError::DerivativeCount {
            expected: nt - n,
            left: nleft,
            right: nright,
        });
    }
    if batch == 0 {
        return Ok(BSpline::from_parts(
            knots,
            Vec::new(),
            k,
            batch_shape.to_vec(),
            batch,
            Extrapolate::Enabled,
        ));
    }

    // the collocation matrix plus the derivative rows, in LAPACK band storage (kl = ku = k)
    let mut band = Band::new(nt, k, k);
    let mut work = vec![0.0; 2 * k + 2];
    for (j, &xj) in x.iter().enumerate() {
        let interval =
            find_interval(&knots, k, xj, false).ok_or(BSplineError::OutOfBounds { value: xj })?;
        de_boor(&knots, xj, k, interval, 0, &mut work);
        for (a, &value) in work[..=k].iter().enumerate() {
            band.set(nleft + j, interval - k + a, value)?;
        }
    }
    for (xv, orders, offset) in [
        (x[0], &left.orders, 0),
        (x[n - 1], &right.orders, nt - nright),
    ] {
        let interval =
            find_interval(&knots, k, xv, false).ok_or(BSplineError::OutOfBounds { value: xv })?;
        for (row, &order) in orders.iter().enumerate() {
            de_boor(&knots, xv, k, interval, order, &mut work);
            for (a, &value) in work[..=k].iter().enumerate() {
                band.set(offset + row, interval - k + a, value)?;
            }
        }
    }

    // the right-hand side: left derivative values, the data, right derivative values
    let mut rhs = Rhs::new::<T>(nt, batch);
    for (row, values) in left.values.iter().enumerate() {
        for (entry, &value) in values.iter().enumerate() {
            rhs.set(row, entry, value);
        }
    }
    for i in 0..n {
        for entry in 0..batch {
            rhs.set(nleft + i, entry, y[i * batch + entry]);
        }
    }
    for (row, values) in right.values.iter().enumerate() {
        for (entry, &value) in values.iter().enumerate() {
            rhs.set(nt - nright + row, entry, value);
        }
    }
    let cols = rhs.cols();
    banded_solve(&mut band.data, nt, k, k, &mut rhs.data, cols)
        .map_err(|index| BSplineError::SingularSystem { index })?;
    Ok(BSpline::from_parts(
        knots,
        rhs.into_scalars::<T>(),
        k,
        batch_shape.to_vec(),
        batch,
        Extrapolate::Enabled,
    ))
}
