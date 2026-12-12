//! `make_smoothing_spline`: the penalized cubic smoothing spline, with the generalized cross-validation choice of `lam`.
//!
//! Translated from SciPy 1.16.3, commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`, BSD-3-Clause (the license text ships
//! with the crate as `LICENSE-BSD-3-Clause-scipy`), `scipy/interpolate/_bsplines.py`: `make_smoothing_spline`,
//! `_compute_optimal_gcv_parameter` (with its helpers `compute_banded_symmetric_XT_W_Y`, `compute_b_inv`, `_gcv`) and
//! `_coeff_of_divided_diff`. SciPy describes the algorithm as a clean-room reimplementation of Woltring's GCVSPL, with
//! the selected-inverse recurrence of Hutchinson and de Hoog (Numer. Math. 47, 1985).
//!
//! Differences from SciPy: the pentadiagonal systems are solved by colmat's banded LU and the Cholesky factorization of
//! the GCV system is colmat's banded Cholesky (lower band storage, where SciPy factors the upper band); the minimizer
//! is `tsci-optimize`'s bounded Brent method, which is SciPy's `_minimize_scalar_bounded` (same tolerances, `xatol = 1e-5`
//! and `maxiter = 500`); the ordinates are real (SciPy discards an imaginary part with a `ComplexWarning`); `lam` is a
//! scalar (SciPy also accepts one value per batch entry).

use colmat::mat::{Mat, MatRef};
use tsci_optimize::minimize_scalar::{
    MinimizeScalarConfig, MinimizeScalarState, ScalarInput, ScalarMethod, ScalarStep,
};

use super::design::DesignMatrix;
use super::error::BSplineError;
use super::interp::Band;
use super::spline::BSpline;
use crate::linalg::{banded_cholesky_factor, banded_solve};
use crate::piecewise::{batch_len, Extrapolate};

/// `1 / prod_{k != i} (x[i] - x[k])` for each `i`: the coefficients of the divided difference (SciPy's
/// `_coeff_of_divided_diff`).
fn coeff_of_divided_diff(x: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|i| {
            let mut product = 1.0;
            for (k, &xk) in x.iter().enumerate() {
                if k != i {
                    product *= x[i] - xk;
                }
            }
            1.0 / product
        })
        .collect()
}

/// The banded matrices of the problem in the natural-spline basis, in LAPACK `solve_banded((2, 2), ..)` storage
/// (five rows by `n` columns, `A[i, j]` at `[2 + i - j][j]`, row-major `[r * n + j]`): the design matrix `X` and the
/// penalty `W^{-1} E`.
struct System {
    n: usize,
    t: Vec<f64>,
    x_band: Vec<f64>,
    we_band: Vec<f64>,
}

impl System {
    fn new(x: &[f64], w: &[f64]) -> Result<Self, BSplineError> {
        let n = x.len();
        let mut t = vec![x[0]; 3];
        t.extend_from_slice(x);
        t.extend([x[n - 1]; 3]);
        // the design matrix of the cubic B-spline basis on `t` at the abscissae: `n x (n + 2)`
        let design = DesignMatrix::new(x, &t, 3, Extrapolate::Disabled)?;
        let (values, offsets) = (design.values(), design.offsets());
        let xb = |row: usize, column: usize| -> f64 {
            match column.checked_sub(offsets[row]) {
                Some(a) if a <= 3 => values[row * 4 + a],
                _ => 0.0,
            }
        };
        // move to the basis of natural splines (equations (2.1.7) of Zemlyanoy's thesis, as SciPy)
        let mut xm = vec![0.0; 5 * n];
        for i in 1..4 {
            for d in 0..n - 4 {
                xm[i * n + 2 + d] = xb(i + d, 3 + d);
            }
        }
        xm[n + 1] = xb(0, 0);
        xm[2 * n] = (x[2] + x[1] - 2.0 * x[0]) * xb(0, 0);
        xm[2 * n + 1] = xb(1, 1) + xb(1, 2);
        xm[3 * n] = (x[2] - x[0]) * xb(1, 1);
        xm[3 * n + 1] = xb(2, 2);
        xm[n + n - 2] = xb(n - 3, n - 1);
        xm[n + n - 1] = (x[n - 1] - x[n - 3]) * xb(n - 2, n);
        xm[2 * n + n - 2] = xb(n - 2, n - 1) + xb(n - 2, n);
        xm[2 * n + n - 1] = (2.0 * x[n - 1] - x[n - 2] - x[n - 3]) * xb(n - 1, n + 1);
        xm[3 * n + n - 2] = xb(n - 1, n + 1);

        // the penalty matrix divided by the weights, W^{-1} E
        let mut we = vec![0.0; 5 * n];
        let first = coeff_of_divided_diff(&x[..3]);
        for (a, c) in first.iter().enumerate() {
            we[(2 + a) * n] = c / w[a];
        }
        let second = coeff_of_divided_diff(&x[..4]);
        for (a, c) in second.iter().enumerate() {
            we[(1 + a) * n + 1] = c / w[a];
        }
        for j in 2..n - 2 {
            let divided = coeff_of_divided_diff(&x[j - 2..j + 3]);
            let span = x[j + 2] - x[j - 2];
            for (a, c) in divided.iter().enumerate() {
                we[a * n + j] = span * c / w[j - 2 + a];
            }
        }
        let next_to_last = coeff_of_divided_diff(&x[n - 4..]);
        for (a, c) in next_to_last.iter().enumerate() {
            we[a * n + n - 2] = -c / w[n - 4 + a];
        }
        let last = coeff_of_divided_diff(&x[n - 3..]);
        for (a, c) in last.iter().enumerate() {
            we[a * n + n - 1] = c / w[n - 3 + a];
        }
        for value in &mut we {
            *value *= 6.0;
        }
        Ok(Self {
            n,
            t,
            x_band: xm,
            we_band: we,
        })
    }

    /// `X + lam W^{-1} E` in colmat's general band storage (`kl = ku = 2`).
    fn band(&self, lam: f64) -> Band {
        let n = self.n;
        let mut band = Band::new(n, 2, 2);
        for r in 0..5 {
            for j in 0..n {
                // A[i, j] with i = j + r - 2; the slots with i outside 0..n are padding
                if (j + r >= 2) && (j + r - 2 < n) {
                    band.data[j * 7 + r + 2] =
                        self.x_band[r * n + j] + lam * self.we_band[r * n + j];
                }
            }
        }
        band
    }

    /// Solves `(X + lam W^{-1} E) c = y` for the `ncols` columns of `y` (column-major, `n` rows each).
    fn solve(&self, lam: f64, rhs: &mut [f64], ncols: usize) -> Result<(), BSplineError> {
        let mut band = self.band(lam);
        banded_solve(&mut band.data, self.n, 2, 2, rhs, ncols)
            .map_err(|index| BSplineError::SingularSystem { index })
    }

    /// SciPy's equations (2.2.10): the B-spline coefficients (`n + 2` rows) from the natural-basis ones `c` (`n` rows).
    fn to_bspline(&self, c: &[f64]) -> Vec<f64> {
        let (n, t) = (self.n, &self.t);
        let (c0, c1) = (c[0], c[1]);
        let (cm0, cm1) = (c[n - 1], c[n - 2]);
        let mut out = Vec::with_capacity(n + 2);
        out.push(c0 * (t[5] + t[4] - 2.0 * t[3]) + c1);
        out.push(c0 * (t[5] - t[3]) + c1);
        out.extend_from_slice(&c[1..n - 1]);
        out.push(cm0 * (t[t.len() - 4] - t[t.len() - 6]) + cm1);
        out.push(cm0 * (2.0 * t[t.len() - 4] - t[t.len() - 5] - t[t.len() - 6]) + cm1);
        out
    }
}

/// The unique upper bands of `X^T W Y` for two five-banded matrices `X` and `Y` (SciPy's
/// `compute_banded_symmetric_XT_W_Y`; the product is assumed symmetric): `result[3 - j][i + j]` is entry `(i, i + j)`.
fn banded_xt_w_y(x: &[f64], w: &[f64], y: &[f64], n: usize) -> Vec<f64> {
    // W Y in band storage: row `r` of column `j` holds `Y[j + r - 2, j]`, which is scaled by `w[j + r - 2]`
    let mut wy = y.to_vec();
    for j in 0..n {
        wy[2 * n + j] *= w[j];
    }
    for i in 0..2 {
        for j in 2 - i..n {
            wy[i * n + j] *= w[j - (2 - i)];
        }
        for j in 0..n - 1 - i {
            wy[(3 + i) * n + j] *= w[j + 1 + i];
        }
    }
    let mut result = vec![0.0; 4 * n];
    // contraction-kernel-ok: the product of two five-banded matrices touches 5 - j entries per output element; colmat
    // has no banded matrix product, and a dense product would cost O(n^3) time and O(n^2) memory
    for i in 0..n {
        for j in 0..(n - i).min(4) {
            let mut sum = 0.0;
            for r in 0..5 - j {
                sum += x[(j + r) * n + i] * wy[r * n + i + j];
            }
            result[(3 - j) * n + i + j] = sum;
        }
    }
    result
}

/// SciPy's `compute_b_inv`: the three central bands of `A^{-1}` for the symmetric positive-definite seven-banded `A`
/// (given as its four upper bands in the layout of [`banded_xt_w_y`]), by the Hutchinson and de Hoog recurrence on the
/// factorization `A = U^T D^{-1} U` with `U` unit upper triangular. `result[3 - d][i + d]` is entry `(i, i + d)`; the row
/// of the third super-diagonal is zero (SciPy sets it to zero: it is never used).
///
/// Returns `None` when the Cholesky factorization fails.
fn compute_b_inv(upper: &[f64], n: usize) -> Option<Vec<f64>> {
    // A = L L^T in colmat's lower band: lower[i * 4 + d] = A[i + d, i] = upper[3 - d][i + d]
    let mut lower = vec![0.0; 4 * n];
    for i in 0..n {
        for d in 0..4.min(n - i) {
            lower[i * 4 + d] = upper[(3 - d) * n + i + d];
        }
    }
    banded_cholesky_factor(&mut lower, 4, n, 3).ok()?;
    // U[i, i + k] / U[i, i] with U = L^T, and D[i] = 1 / U[i, i]^2
    let unit = |i: usize, k: usize| lower[i * 4 + k] / lower[i * 4];
    let diag: Vec<f64> = (0..n)
        .map(|i| {
            let d = lower[i * 4];
            1.0 / (d * d)
        })
        .collect();
    // b[d * n + i] = Binv[i, i + d]
    let mut b = vec![0.0; 4 * n];
    // contraction-kernel-ok: the selected-inverse recurrence is sequential (each entry needs entries of later rows of
    // the same result) and has at most three terms; it is not a contraction of independent operands, and colmat has no
    // selected inverse of a banded Cholesky factor
    for i in (0..n).rev() {
        let rng = 3.min(n - i - 1);
        for j in (0..=rng).rev() {
            let mut sum = 0.0;
            if j == 0 {
                // the second formula of Hutchinson and de Hoog
                for k in 1..=rng {
                    sum -= unit(i, k) * b[k * n + i];
                }
                sum += diag[i];
                b[i] = sum;
            } else {
                // the first formula
                for k in 1..=rng {
                    let distance = k.abs_diff(j);
                    let index = i + k.min(j);
                    sum -= unit(i, k) * b[distance * n + index];
                }
                b[j * n + i] = sum;
            }
        }
    }
    // SciPy zeroes the first row of its upper storage, the third super-diagonal
    for value in &mut b[3 * n..] {
        *value = 0.0;
    }
    // back to SciPy's layout, result[3 - d][i + d]
    let mut result = vec![0.0; 4 * n];
    for d in 0..4 {
        for i in 0..n - d {
            result[(3 - d) * n + i + d] = b[d * n + i];
        }
    }
    Some(result)
}

/// The data of the GCV criterion that do not depend on `y`.
struct Gcv<'a> {
    system: &'a System,
    xt_w_x: Vec<f64>,
    xt_e: Vec<f64>,
}

impl<'a> Gcv<'a> {
    fn new(system: &'a System, w: &[f64]) -> Self {
        let n = system.n;
        Self {
            system,
            xt_w_x: banded_xt_w_y(&system.x_band, w, &system.x_band, n),
            xt_e: banded_xt_w_y(&system.x_band, w, &system.we_band, n),
        }
    }

    /// The criterion `GCV(lam)` of one column `y` (SciPy's `_gcv`).
    fn value(&self, lam: f64, y: &[f64]) -> Result<f64, BSplineError> {
        let system = self.system;
        let n = system.n;
        // the numerator: || lam W^{-1} E c ||^2 / n with c the natural-basis solution
        let mut c = y.to_vec();
        system.solve(lam, &mut c, 1)?;
        let mut res = vec![0.0; n];
        // contraction-kernel-ok: a five-banded matrix-vector product (W^{-1} E c); colmat has no banded product
        for (i, value) in res.iter_mut().enumerate() {
            for j in (i + 3).saturating_sub(n)..5.min(i + 3) {
                let column = i + 2 - j;
                *value += system.we_band[j * n + column] * c[column];
            }
        }
        let scaled: Vec<f64> = res.iter().map(|v| lam * v).collect();
        let norm = MatRef::from_column_major_slice(&scaled, n, 1).norm_l2();
        let numerator = norm * norm / n as f64;
        // the denominator: (1 - tr(A) / n)^2 from the diagonal and bands of the inverse of `X^T W X + lam X^T E`
        let lhs: Vec<f64> = self
            .xt_w_x
            .iter()
            .zip(&self.xt_e)
            .map(|(a, b)| a + lam * b)
            .collect();
        let b_inv = compute_b_inv(&lhs, n).ok_or(BSplineError::GcvIllPosed)?;
        // tr(B X^T W X): the off-diagonal bands count twice
        let weighted = Mat::from_fn(4, n, |r, j| {
            let product = b_inv[r * n + j] * self.xt_w_x[r * n + j];
            if r < 3 {
                2.0 * product
            } else {
                product
            }
        });
        let trace = weighted.as_ref().sum();
        let denominator = (1.0 - trace / n as f64).powi(2);
        Ok(numerator / denominator)
    }

    /// The `lam` in `(0, n)` that minimizes the criterion for `y`: SciPy's `minimize_scalar(..., bounds=(0, n),
    /// method="bounded")`.
    fn optimal_lambda(&self, y: &[f64]) -> Result<f64, BSplineError> {
        let config = MinimizeScalarConfig::new(
            ScalarMethod::Bounded,
            ScalarInput::Bounds(0.0, self.system.n as f64),
        );
        let mut state =
            MinimizeScalarState::new(&config).map_err(|_| BSplineError::GcvNotConverged)?;
        loop {
            match state.ask() {
                ScalarStep::Evaluate(request) => {
                    let value = self.value(request.x, y)?;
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
/// For every batch entry, the criterion `GCV(lam) = (|| lam W^{-1} E c ||^2 / n) / (1 - tr(A) / n)^2` is minimized over
/// `lam` in `(0, n)` by Brent's bounded method (`xatol = 1e-5`, at most 500 evaluations), where `c` solves the
/// penalized system and `A` is the influence matrix, whose trace comes from three bands of an inverse (Hutchinson and de
/// Hoog). The result has one `lam` per entry of `batch_shape` (one for scalar-valued data).
///
/// The search interval `(0, n)` does not scale with `x`. When `x` spans a short interval, `W^{-1} E` grows like the
/// inverse cube of the spacing, and the criterion can vary across most of `(0, n)` by no more than its own floating-point
/// error. Brent's method then follows the rounding noise: SciPy and this function can stop at different `lam`, possibly
/// at different local minima, and neither need be near the true minimizer (`docs/upstream-issues.md`). The result
/// matches SciPy's only where the criterion is resolved in `f64`.
///
/// # Errors
///
/// The validation errors of [`make_smoothing_spline`], [`BSplineError::SingularSystem`] (a zero pivot of the banded LU),
/// [`BSplineError::GcvIllPosed`] (the banded Cholesky factorization of the criterion's system failed) and
/// [`BSplineError::GcvNotConverged`] (the minimizer reached its iteration limit or met a non-finite criterion).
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
    let system = System::new(x, &weights)?;
    let gcv = Gcv::new(&system, &weights);
    (0..batch)
        .map(|e| gcv.optimal_lambda(&column(y, batch, e)))
        .collect()
}

/// Fits the penalized cubic smoothing spline of the data, SciPy's `make_smoothing_spline`: the minimizer `f` of
/// `sum_i w_i (y_i - f(x_i))^2 + lam int_{x_0}^{x_{n-1}} (f'')^2`, a natural cubic spline with knots at `x`, returned as
/// a cubic [`BSpline`] on the knots `[x_0] * 3, x, [x_{n-1}] * 3`.
///
/// `y` is `[sample, batch...]` row-major with trailing shape `batch_shape` (`&[]` for scalar-valued data) and real:
/// SciPy accepts complex `y` but discards its imaginary part with a `ComplexWarning`, so complex data are fitted as two
/// real calls here. `w` are the weights (`None` is all ones; the weighted residual is `w_i |r_i|^2`, not squared as
/// in `make_lsq_spline`). With `lam = Some(lam)` the system `(X + lam W^{-1} E) c = y` is pentadiagonal and solved with
/// colmat's banded LU. With `lam = None`, `lam` is chosen for each batch entry by generalized cross-validation, see
/// [`smoothing_spline_gcv_lambda`], and the fit uses each entry's own `lam`.
///
/// # Accuracy for a large `lam`
///
/// The penalty is measured in units of `x`: `lam` acts through `lam / (w h^3)`, with `h` the spacing of a uniform `x` (on
/// a nonuniform one, a value between the smallest and the mean spacing). The system
/// `X + lam W^{-1} E` is formed in `f64`, as in SciPy, and its data part `X` is lost against the penalty part as that
/// ratio grows. The fitted values then have a relative error of about `eps lam / (w h^3)`: `2e-8` at a ratio of `1e8`, a
/// few percent at `1e14`. From about `1e16` on, no digit is correct, and the result tends to zero instead of to
/// the least-squares line. No error is returned. Scale `x`, or fit the line directly, when that ratio is large.
///
/// # Errors
///
/// In SciPy's order: [`BSplineError::NonFiniteInput`] (`x`, `y`, `w` or `lam`), [`BSplineError::DuplicateX`] and
/// [`BSplineError::XNotIncreasing`] (`x` must be strictly increasing), [`BSplineError::SampleLength`] (`y` or `w` against
/// `x`), [`BSplineError::InvalidWeight`] (a weight `<= 0`), [`BSplineError::TooFewSmoothingPoints`] (fewer than five
/// points), [`BSplineError::NegativeLambda`], [`BSplineError::SingularSystem`] (a zero pivot in the banded LU, which SciPy
/// reports as `LinAlgError`) and, for the GCV choice, [`BSplineError::GcvIllPosed`] and [`BSplineError::GcvNotConverged`].
///
/// ```
/// use tsci_interpolate::make_smoothing_spline;
///
/// // lam = 0 interpolates (the natural cubic spline); a large lam approaches the least-squares line.
/// let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
/// let y = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
/// let interpolant = make_smoothing_spline(&x, &y, &[], None, Some(0.0)).unwrap();
/// assert!((interpolant.eval(&[2.0])[0] - 0.0).abs() < 1e-12);
/// let line = make_smoothing_spline(&x, &y, &[], None, Some(1e12)).unwrap();
/// assert!((line.eval(&[0.0])[0] - line.eval(&[1.0])[0]).abs() < 0.5);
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
    let system = System::new(x, &weights)?;
    let finish = |c: Vec<f64>| {
        // `c` holds the natural-basis solution column by column; transform each and interleave to `[row, batch...]`
        let mut out = vec![0.0; (n + 2) * batch];
        for e in 0..batch {
            let transformed = system.to_bspline(&c[e * n..(e + 1) * n]);
            for (row, value) in transformed.into_iter().enumerate() {
                out[row * batch + e] = value;
            }
        }
        BSpline::from_parts(
            system.t.clone(),
            out,
            3,
            batch_shape.to_vec(),
            batch,
            Extrapolate::Enabled,
        )
    };
    if batch == 0 {
        return Ok(finish(Vec::new()));
    }
    let mut rhs: Vec<f64> = (0..batch).flat_map(|e| column(y, batch, e)).collect();
    match lam {
        Some(lam) => system.solve(lam, &mut rhs, batch)?,
        None => {
            let gcv = Gcv::new(&system, &weights);
            for e in 0..batch {
                let lam = gcv.optimal_lambda(&rhs[e * n..(e + 1) * n])?;
                system.solve(lam, &mut rhs[e * n..(e + 1) * n], 1)?;
            }
        }
    }
    Ok(finish(rhs))
}
