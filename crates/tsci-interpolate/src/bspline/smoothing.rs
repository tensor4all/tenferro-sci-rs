//! `make_smoothing_spline`: the penalized cubic smoothing spline, with the generalized cross-validation choice of `lam`.
//!
//! The problem, the knots, the GCV criterion, its search interval and the minimizer follow SciPy 1.16.3, commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`, BSD-3-Clause (the license text ships with the crate as
//! `LICENSE-BSD-3-Clause-scipy`), `scipy/interpolate/_bsplines.py`: `make_smoothing_spline` and
//! `_compute_optimal_gcv_parameter`. The minimizer is `tsci-optimize`'s bounded Brent method, which is SciPy's
//! `_minimize_scalar_bounded` (same tolerances, `xatol = 1e-5` and `maxiter = 500`).
//!
//! The linear algebra does not follow SciPy. SciPy solves `(X + lam W^{-1} E) c = y` in a basis of natural splines, where
//! `E` holds fourth-order divided differences. `E` annihilates straight lines only up to rounding, so the solution loses
//! about `eps lam / (w h^3)`, and more on a strongly nonuniform `x` (`docs/upstream-issues.md`). Here:
//!
//! - **The fit** is the solution of the optimality conditions as a first-order system. With `u = (x - x_0) / H`, `H` the
//!   mean spacing, the smoothing spline is a natural cubic spline `f` whose third derivative `d_i` on interval `i`
//!   satisfies `w_i (f_i - y_i) + lam (d_i - d_{i-1}) = 0`. The unknowns are the value, slope, second and third derivative at
//!   every node, and the other equations are the Taylor expansions over one interval. No equation holds a divided difference,
//!   so a straight line satisfies them without cancellation, and scaling the second and third derivatives by the size of
//!   the penalty keeps every entry of order one for any `lam`. The matrix has two sub- and two super-diagonals.
//! - **The trace** in the GCV criterion uses the equivalence of spline smoothing with the estimation of an integrated Wiener
//!   process from noisy samples (G. Wahba, J. R. Stat. Soc. B 40, 364-372, 1978; R. Kohn and C. F. Ansley, SIAM J. Sci.
//!   Stat. Comput., 1987, doi:10.1137/0908004): a forward and a backward information recursion give each `1 - A_ii` directly as
//!   a ratio of positive numbers, where SciPy subtracts a trace from `n`.
//!
//! Further differences from SciPy: the ordinates are real (SciPy discards an imaginary part with a `ComplexWarning`), and
//! `lam` is a scalar (SciPy also accepts one value per batch entry).

use colmat::mat::MatRef;
use tsci_optimize::minimize_scalar::{
    MinimizeScalarConfig, MinimizeScalarState, ScalarInput, ScalarMethod, ScalarStep,
};

use super::error::BSplineError;
use super::interp::Band;
use super::spline::BSpline;
use crate::linalg::banded_solve;
use crate::piecewise::{batch_len, Extrapolate};

/// The abscissae and weights in scaled units: `u = (x - x_0) / H` with the mean spacing `H`, and weights relative to the
/// largest one. The penalty parameter in these units is `lam / (H^3 max(w))`.
struct System {
    n: usize,
    mean_spacing: f64,
    max_weight: f64,
    /// `n - 1` scaled spacings.
    h: Vec<f64>,
    /// `n` scaled weights in `(0, 1]`.
    w: Vec<f64>,
}

/// A solution for `ncols` columns of ordinates, column-major.
struct Fit {
    /// The `n + 2` B-spline coefficients per column.
    coefficients: Vec<f64>,
    /// The `n` residuals `y_i - f(x_i)` per column.
    residuals: Vec<f64>,
}

impl System {
    fn new(x: &[f64], w: &[f64]) -> Self {
        let n = x.len();
        // the two quotients are subtracted, not the abscissae, so that the span cannot overflow
        let intervals = (n - 1) as f64;
        let mean_spacing = x[n - 1] / intervals - x[0] / intervals;
        let max_weight = w.iter().fold(0.0f64, |m, &v| m.max(v));
        Self {
            n,
            mean_spacing,
            max_weight,
            h: x.windows(2).map(|p| (p[1] - p[0]) / mean_spacing).collect(),
            // a ratio that underflows stays positive: the weight is validated to be positive
            w: w.iter()
                .map(|v| (v / max_weight).max(f64::MIN_POSITIVE))
                .collect(),
        }
    }

    /// The penalty parameter in scaled units. It is infinite where the quotient overflows (the least-squares line).
    fn scaled_penalty(&self, lam: f64) -> f64 {
        lam / self.mean_spacing / self.mean_spacing / self.mean_spacing / self.max_weight
    }

    /// Minimizes the penalized sum of squares for the `ncols` columns of `y` (column-major, `n` rows each).
    ///
    /// The unknowns of node `i` are `f_i`, `f'_i`, `s f''_i` and `s d_i` (the third derivative on the interval to its right;
    /// zero at the last node) in scaled units, with `s = max(1, lam)`. The rows are ordered so that the band is narrow:
    /// `f''_0 = 0`, then for each node the balance of data and penalty followed by the three Taylor expansions to
    /// the next node, then `f''_{n-1} = 0` and `d_{n-1} = 0`. Each balance row is divided by its larger coefficient: the
    /// partial pivoting compares rows, and a row that is small only because its weight is small would lose digits.
    fn solve(&self, lam: f64, y: &[f64], ncols: usize) -> Result<Fit, BSplineError> {
        let (n, h, w) = (self.n, &self.h, &self.w);
        let lam = self.scaled_penalty(lam);
        // `lam / s` and `1 / s`, exact in both limits
        let (penalty, inverse_scale) = if lam > 1.0 {
            (1.0, 1.0 / lam)
        } else {
            (lam, 1.0)
        };
        let size = 4 * n;
        let mut band = Band::new(size, 2, 2);
        band.set(0, 2, 1.0)?;
        for i in 0..n {
            let node = 4 * i;
            let row_scale = w[i].max(penalty);
            band.set(node + 1, node, w[i] / row_scale)?;
            band.set(node + 1, node + 3, penalty / row_scale)?;
            if i > 0 {
                band.set(node + 1, node - 1, -penalty / row_scale)?;
            }
            if i + 1 < n {
                let (h1, h2, h3) = (h[i], h[i] * h[i] / 2.0, h[i] * h[i] * h[i] / 6.0);
                band.set(node + 2, node, -1.0)?;
                band.set(node + 2, node + 1, -h1)?;
                band.set(node + 2, node + 2, -h2 * inverse_scale)?;
                band.set(node + 2, node + 3, -h3 * inverse_scale)?;
                band.set(node + 2, node + 4, 1.0)?;
                band.set(node + 3, node + 1, -1.0)?;
                band.set(node + 3, node + 2, -h1 * inverse_scale)?;
                band.set(node + 3, node + 3, -h2 * inverse_scale)?;
                band.set(node + 3, node + 5, 1.0)?;
                band.set(node + 4, node + 2, -1.0)?;
                band.set(node + 4, node + 3, -h1)?;
                band.set(node + 4, node + 6, 1.0)?;
            }
        }
        band.set(size - 2, size - 2, 1.0)?;
        band.set(size - 1, size - 1, 1.0)?;
        let mut state = vec![0.0; size * ncols];
        for (column, values) in state.chunks_exact_mut(size).zip(y.chunks_exact(n)) {
            for i in 0..n {
                column[4 * i + 1] = w[i] / w[i].max(penalty) * values[i];
            }
        }
        banded_solve(&mut band.data, size, 2, 2, &mut state, ncols)
            .map_err(|index| BSplineError::SingularSystem { index })?;

        let mut fit = Fit {
            coefficients: Vec::with_capacity((n + 2) * ncols),
            residuals: Vec::with_capacity(n * ncols),
        };
        for (column, values) in state.chunks_exact(size).zip(y.chunks_exact(n)) {
            let value = |i: usize| column[4 * i];
            let slope = |i: usize| column[4 * i + 1];
            let second = |i: usize| column[4 * i + 2] * inverse_scale;
            // the coefficient of the knots `t_1, t_2, t_3` is the polar form of the polynomial piece there
            let c = &mut fit.coefficients;
            c.push(value(0));
            c.push(value(0) + slope(0) * h[0] / 3.0);
            c.extend((1..n - 1).map(|i| {
                value(i) + slope(i) * (h[i] - h[i - 1]) / 3.0 - second(i) * h[i - 1] * h[i] / 6.0
            }));
            c.push(value(n - 1) - slope(n - 1) * h[n - 2] / 3.0);
            c.push(value(n - 1));
            // The residual is `y_i - f_i = lam (d_i - d_{i-1}) / w_i`. The solve leaves errors of `eps` times the largest
            // `d` in every `d_i`, and of `eps` times the largest value in every `f_i`, so the right side is the accurate
            // form where the fit nearly interpolates, and the left side for a sample of small weight.
            let third = |i: usize| column[4 * i + 3];
            let largest_third = (0..n).fold(0.0f64, |m, i| m.max(third(i).abs()));
            let largest_value =
                (0..n).fold(0.0f64, |m, i| m.max(value(i).abs()).max(values[i].abs()));
            fit.residuals.extend((0..n).map(|i| {
                let factor = penalty / w[i];
                if factor * largest_third < largest_value {
                    let left = if i > 0 { third(i - 1) } else { 0.0 };
                    factor * (third(i) - left)
                } else {
                    values[i] - value(i)
                }
            }));
        }
        Ok(fit)
    }

    /// `n - tr(A)` for the influence matrix `A` (`f = A y`), as the sum of the positive terms `1 - A_ii`.
    ///
    /// With `J` the information that all other samples carry about the value and slope at node `i`,
    /// `1 - A_ii = det J / (det J + w_i J_22)`.
    fn residual_degrees_of_freedom(&self, lam: f64) -> f64 {
        let (n, h, w) = (self.n, &self.h, &self.w);
        let lam = self.scaled_penalty(lam);
        let mut forward = Vec::with_capacity(n);
        let mut left = Information::default();
        for i in 0..n {
            forward.push(left);
            if i + 1 < n {
                left = left.with_sample(w[i]).moved(h[i], lam);
            }
        }
        let mut right = Information::default();
        let mut sum = 0.0;
        for i in (0..n).rev() {
            let others = forward[i].joined_with_mirrored(right);
            sum += others.det / (others.det + w[i] * others.slope);
            if i > 0 {
                right = right.with_sample(w[i]).moved(h[i - 1], lam);
            }
        }
        sum
    }

    /// The criterion `GCV(lam) = (||y - f||^2 / n) / (1 - tr(A) / n)^2` of one column `y` (SciPy's `_gcv`).
    fn gcv(&self, lam: f64, y: &[f64]) -> Result<f64, BSplineError> {
        let n = self.n as f64;
        let fit = self.solve(lam, y, 1)?;
        let norm = MatRef::from_column_major_slice(&fit.residuals, self.n, 1).norm_l2();
        let ratio = norm / (self.residual_degrees_of_freedom(lam) / n);
        Ok(ratio * ratio / n)
    }

    /// The `lam` in `(0, n)` that minimizes the criterion for `y`: SciPy's `minimize_scalar(..., bounds=(0, n),
    /// method="bounded")`.
    fn optimal_lambda(&self, y: &[f64]) -> Result<f64, BSplineError> {
        let config = MinimizeScalarConfig::new(
            ScalarMethod::Bounded,
            ScalarInput::Bounds(0.0, self.n as f64),
        );
        let mut state =
            MinimizeScalarState::new(&config).map_err(|_| BSplineError::GcvNotConverged)?;
        loop {
            match state.ask() {
                ScalarStep::Evaluate(request) => {
                    let value = self.gcv(request.x, y)?;
                    state
                        .tell(value)
                        .map_err(|_| BSplineError::GcvNotConverged)?;
                }
                ScalarStep::Done(report) => {
                    return if report.success() {
                        Ok(report.x)
                    } else {
                        Err(BSplineError::GcvNotConverged)
                    };
                }
            }
        }
    }
}

/// The information matrix `[[value, cross], [cross, slope]]` about the value and slope of the process at one node, with its
/// determinant, which is propagated by itself: formed from the entries it would cancel.
#[derive(Clone, Copy, Default)]
struct Information {
    value: f64,
    cross: f64,
    slope: f64,
    det: f64,
}

impl Information {
    /// Adds a sample of the value with weight `w`.
    fn with_sample(self, w: f64) -> Self {
        Self {
            value: self.value + w,
            det: self.det + w * self.slope,
            ..self
        }
    }

    /// The information at distance `h`, through the noise of an integrated Wiener process of variance `1 / lam`.
    fn moved(self, h: f64, lam: f64) -> Self {
        if self.value == 0.0 {
            return self;
        }
        let cross = self.cross - h * self.value;
        // from the determinant, which the shift preserves
        let slope = (self.det + cross * cross) / self.value;
        // the covariance of the noise, `[[vv, vs], [vs, ss]]`
        let ss = h / lam;
        let (vv, vs) = (ss * h * h / 3.0, ss * h / 2.0);
        let noise_det = ss * ss * h * h / 12.0;
        let growth = 1.0 + vv * self.value + 2.0 * vs * cross + ss * slope + noise_det * self.det;
        Self {
            value: (self.value + self.det * ss) / growth,
            cross: (cross - self.det * vs) / growth,
            slope: (slope + self.det * vv) / growth,
            det: self.det / growth,
        }
    }

    /// The sum with the information of the samples on the other side, whose recursion ran against the axis (its slope has
    /// the opposite sign).
    fn joined_with_mirrored(self, other: Self) -> Self {
        Self {
            value: self.value + other.value,
            cross: self.cross - other.cross,
            slope: self.slope + other.slope,
            det: self.det
                + other.det
                + self.value * other.slope
                + other.value * self.slope
                + 2.0 * self.cross * other.cross,
        }
    }
}

/// Validates the inputs in SciPy's order and returns `(batch, weights)`; the weights are ones when `None`.
fn validate(
    x: &[f64],
    y: &[f64],
    batch_shape: &[usize],
    w: Option<&[f64]>,
) -> Result<(usize, Vec<f64>), BSplineError> {
    let y_len = y.len();
    let batch = batch_len(batch_shape)
        .map_err(|_| BSplineError::BatchShapeTooLarge(batch_shape.to_vec()))?;
    if let Some(index) = x.iter().position(|v| !v.is_finite()) {
        return Err(BSplineError::NonFiniteInput { what: "x", index });
    }
    if let Some(index) = y.iter().position(|v| !v.is_finite()) {
        return Err(BSplineError::NonFiniteInput { what: "y", index });
    }
    if let Some(index) = w.and_then(|w| w.iter().position(|v| !v.is_finite())) {
        return Err(BSplineError::NonFiniteInput { what: "w", index });
    }
    if let Some(index) = x.windows(2).position(|pair| pair[1] <= pair[0]) {
        return Err(if x[index + 1] == x[index] {
            BSplineError::DuplicateX { index: index + 1 }
        } else {
            BSplineError::XNotIncreasing { index: index + 1 }
        });
    }
    let expected = x
        .len()
        .checked_mul(batch)
        .ok_or_else(|| BSplineError::BatchShapeTooLarge(batch_shape.to_vec()))?;
    if y_len != expected {
        return Err(BSplineError::SampleLength {
            what: "y",
            actual: y_len,
            expected,
        });
    }
    let weights = match w {
        None => vec![1.0; x.len()],
        Some(w) => {
            if w.len() != x.len() {
                return Err(BSplineError::SampleLength {
                    what: "w",
                    actual: w.len(),
                    expected: x.len(),
                });
            }
            if let Some(index) = w.iter().position(|&v| v <= 0.0) {
                return Err(BSplineError::InvalidWeight { index });
            }
            w.to_vec()
        }
    };
    if x.len() <= 4 {
        return Err(BSplineError::TooFewSmoothingPoints { len: x.len() });
    }
    Ok((batch, weights))
}

/// Column `e` of the `[sample, batch...]` row-major `y`.
fn column(y: &[f64], batch: usize, e: usize) -> Vec<f64> {
    y.chunks_exact(batch).map(|row| row[e]).collect()
}

/// The regularization parameter chosen by generalized cross-validation for each batch entry of `y`, as
/// [`make_smoothing_spline`] chooses it with `lam = None` (SciPy's `_compute_optimal_gcv_parameter`).
///
/// For every batch entry, the criterion `GCV(lam) = (||y - f||^2 / n) / (1 - tr(A) / n)^2` is minimized over `lam` in
/// `(0, n)` by Brent's bounded method (`xatol = 1e-5`, at most 500 evaluations), where `f` are the fitted values for `lam`
/// and `A` is the influence matrix, `f = A y`. The result has one `lam` per entry of `batch_shape` (one for scalar-valued
/// data).
///
/// The search interval and `xatol` are SciPy's and do not scale with `x`, while the effect of `lam` depends on
/// `lam / (w h^3)`, with `h` the spacing. The minimizer is therefore found only if it lies well inside `(1e-5, n)`. For a
/// short `x` span it can lie below `1e-5`, or the fit can be the least-squares line for every `lam` in the interval, where
/// all `lam` are equivalent and the one returned is arbitrary; for a long span it can exceed `n`. Scale `x` if so. The
/// criterion itself is accurate in all these cases, where SciPy's is dominated by rounding errors for a short span
/// (`docs/upstream-issues.md`); the two then choose different `lam`.
///
/// # Errors
///
/// The validation errors of [`make_smoothing_spline`], [`BSplineError::SingularSystem`] (a zero pivot of the banded LU) and
/// [`BSplineError::GcvNotConverged`] (the minimizer reached its iteration limit or met a non-finite criterion, such as for
/// an `x` span so long that `lam / (w h^3)` underflows).
///
/// ```
/// use tsci_interpolate::smoothing_spline_gcv_lambda;
///
/// let x: Vec<f64> = (0..30).map(|i| 0.1 * i as f64).collect();
/// let y: Vec<f64> = x.iter().enumerate().map(|(i, v)| v.sin() + 0.05 * ((i * 7 % 5) as f64 - 2.0)).collect();
/// let lam = smoothing_spline_gcv_lambda(&x, &y, &[], None).unwrap();
/// assert_eq!(lam.len(), 1);
/// assert!(lam[0] > 0.0 && lam[0] < 30.0);
/// ```
pub fn smoothing_spline_gcv_lambda(
    x: &[f64],
    y: &[f64],
    batch_shape: &[usize],
    w: Option<&[f64]>,
) -> Result<Vec<f64>, BSplineError> {
    let (batch, weights) = validate(x, y, batch_shape, w)?;
    if batch == 0 {
        return Ok(Vec::new());
    }
    let system = System::new(x, &weights);
    (0..batch)
        .map(|e| system.optimal_lambda(&column(y, batch, e)))
        .collect()
}

/// Fits the penalized cubic smoothing spline of the data, SciPy's `make_smoothing_spline`: the minimizer `f` of
/// `sum_i w_i (y_i - f(x_i))^2 + lam int_{x_0}^{x_{n-1}} (f'')^2`, a natural cubic spline with knots at `x`, returned as
/// a cubic [`BSpline`] on the knots `[x_0] * 3, x, [x_{n-1}] * 3`.
///
/// `y` is `[sample, batch...]` row-major with trailing shape `batch_shape` (`&[]` for scalar-valued data) and real:
/// SciPy accepts complex `y` but discards its imaginary part with a `ComplexWarning`, so complex data are fitted as two
/// real calls here. `w` are the weights (`None` is all ones; the weighted residual is `w_i |r_i|^2`, not squared as
/// in `make_lsq_spline`). With `lam = None`, `lam` is chosen for each batch entry by generalized cross-validation, see
/// [`smoothing_spline_gcv_lambda`], and the fit uses each entry's own `lam`.
///
/// # Accuracy
///
/// The result is accurate for every `lam`, from the natural interpolating spline (`lam = 0`) to the least-squares line
/// (`lam` large), and for strongly nonuniform `x`. On 118 recorded cases of at most 30 points, with `lam / (max(w) h^3)`
/// from 0 to beyond the range of `f64`, `h` the mean spacing, weights over eight decades and abscissae `1e-13` of the span
/// apart, the coefficients are within `2.2e-12`, relative to the largest one, of a high-precision solution. SciPy 1.16.3 loses
/// about `eps lam / (w h^3)` and returns a wrong fit without a warning for a large `lam` (`docs/upstream-issues.md`), so the
/// two differ there.
///
/// # Errors
///
/// In SciPy's order: [`BSplineError::NonFiniteInput`] (`x`, `y`, `w` or `lam`), [`BSplineError::DuplicateX`] and
/// [`BSplineError::XNotIncreasing`] (`x` must be strictly increasing), [`BSplineError::SampleLength`] (`y` or `w` against
/// `x`), [`BSplineError::InvalidWeight`] (a weight `<= 0`), [`BSplineError::TooFewSmoothingPoints`] (fewer than five
/// points), [`BSplineError::NegativeLambda`], [`BSplineError::SingularSystem`] (a zero pivot in the banded LU, which SciPy
/// reports as `LinAlgError`) and, for the GCV choice, [`BSplineError::GcvNotConverged`].
///
/// ```
/// use tsci_interpolate::make_smoothing_spline;
///
/// // lam = 0 interpolates (the natural cubic spline); a large lam approaches the least-squares line.
/// let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
/// let y = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
/// let interpolant = make_smoothing_spline(&x, &y, &[], None, Some(0.0)).unwrap();
/// assert!((interpolant.eval(&[2.0])[0] - 0.0).abs() < 1e-12);
/// let line = make_smoothing_spline(&x, &y, &[], None, Some(1e20)).unwrap();
/// // the least-squares line of these points is (2 + 3 x / 5) / 7
/// assert!((line.eval(&[0.0])[0] - 2.0 / 7.0).abs() < 1e-14);
/// assert!((line.eval(&[5.0])[0] - 5.0 / 7.0).abs() < 1e-14);
/// ```
pub fn make_smoothing_spline(
    x: &[f64],
    y: &[f64],
    batch_shape: &[usize],
    w: Option<&[f64]>,
    lam: Option<f64>,
) -> Result<BSpline<f64>, BSplineError> {
    let (batch, weights) = validate(x, y, batch_shape, w)?;
    let n = x.len();
    if let Some(lam) = lam {
        if !lam.is_finite() {
            return Err(BSplineError::NonFiniteInput {
                what: "lam",
                index: 0,
            });
        }
        if lam < 0.0 {
            return Err(BSplineError::NegativeLambda { value: lam });
        }
    }
    let system = System::new(x, &weights);
    let columns: Vec<f64> = (0..batch).flat_map(|e| column(y, batch, e)).collect();
    let solution = match lam {
        Some(lam) => system.solve(lam, &columns, batch)?.coefficients,
        None => {
            let mut all = Vec::with_capacity((n + 2) * batch);
            for values in columns.chunks_exact(n) {
                let lam = system.optimal_lambda(values)?;
                all.extend(system.solve(lam, values, 1)?.coefficients);
            }
            all
        }
    };
    // column by column to `[coefficient, batch...]`
    let mut c = vec![0.0; (n + 2) * batch];
    for (e, values) in solution.chunks_exact(n + 2).enumerate() {
        for (row, value) in values.iter().enumerate() {
            c[row * batch + e] = *value;
        }
    }
    let mut t = vec![x[0]; 3];
    t.extend_from_slice(x);
    t.extend([x[n - 1]; 3]);
    Ok(BSpline::from_parts(
        t,
        c,
        3,
        batch_shape.to_vec(),
        batch,
        Extrapolate::Enabled,
    ))
}

#[cfg(test)]
mod tests {
    use super::System;

    /// The criterion is a ratio of two small numbers for a small `lam` and of two nearly equal ones for a large `lam`; it is
    /// compared with the 120-digit value of `tests/data/bspline/smoothing_exact.csv` within `64 (n eps + s)`, with `s` the
    /// recorded change of the exact value when the inputs move by one unit in the last place.
    #[test]
    fn gcv_criterion_matches_the_high_precision_value() {
        let text = include_str!("../../tests/data/bspline/smoothing_exact.csv");
        let mut lines = text.lines().filter(|line| !line.starts_with('#'));
        let header: Vec<&str> = lines.next().unwrap().split(',').collect();
        let index = |name: &str| header.iter().position(|h| *h == name).unwrap();
        let (mut worst, mut checked) = ((0.0, ""), 0);
        for line in lines {
            let cells: Vec<&str> = line.split(',').collect();
            let values = |name: &str| -> Vec<f64> {
                cells[index(name)]
                    .split(';')
                    .map(|v| v.parse().unwrap())
                    .collect()
            };
            // `lam / H^3 = 1e-357` is zero in `f64`: the fit interpolates and the criterion is `0 / 0`
            if cells[index("gcv")].is_empty() || cells[0] == "scale_huge_x" {
                continue;
            }
            let system = System::new(&values("x"), &values("w"));
            let got = system.gcv(values("lam")[0], &values("y")).unwrap();
            let want = values("gcv")[0];
            let bound = 64.0 * (system.n as f64 * f64::EPSILON + values("sens_gcv")[0]);
            let error = (got / want - 1.0).abs();
            assert!(error <= bound, "{}: {got:e}, want {want:e}", cells[0]);
            checked += 1;
            if error / bound > worst.0 {
                worst = (error / bound, cells[0]);
            }
        }
        eprintln!("{checked} criterion values, worst error / bound {worst:?}");
        assert!(checked >= 100, "{checked}");
    }
}
