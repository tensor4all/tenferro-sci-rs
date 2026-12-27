//! `make_lsq_spline`: the weighted least-squares B-spline, by the normal equations or by a banded QR.
//!
//! Translated from SciPy 1.16.3, commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`, BSD-3-Clause (the license text ships
//! with the crate as `LICENSE-BSD-3-Clause-scipy`):
//!
//! - `scipy/interpolate/_bsplines.py`: `make_lsq_spline` (the validation and both `method` branches) and
//!   `_lsq_solve_qr`;
//! - `scipy/interpolate/src/__fitpack.cc`: `norm_eq_lsq` (assembly of the banded `A^T W^2 A` and `A^T W^2 y`) and
//!   `data_matrix` (assembly of the packed rows of `W A`). `qr_reduce` and `fpback` are not translated here: colmat's
//!   `linalg::qr::banded`, which is adapted from them, does the reduction and the back substitution.
//!
//! Differences from SciPy: the normal equations add the contribution of all points of one knot interval as one colmat
//! product instead of one rank-one update per point; the banded Cholesky factorization and solve are colmat's instead
//! of LAPACK's `pbtrf` and `pbtrs`; the default method is the normal equations, not `"qr"`; and a rank-deficient
//! `"qr"` problem is detected (by the Schoenberg-Whitney condition, which SciPy does not test) and reported, see
//! [`make_lsq_spline`].

use colmat::linalg::matmul::matmul;
use colmat::mat::Mat;
use colmat::{Accum, Par};

use super::error::BSplineError;
use super::interp::Rhs;
use super::kernel::{de_boor, find_interval};
use super::spline::BSpline;
use crate::linalg::{banded_cholesky_solve, banded_qr_solve};
use crate::piecewise::{batch_len, Extrapolate};
use crate::Scalar;

/// How [`make_lsq_spline`] solves the least-squares problem, SciPy's `method` argument.
///
/// Both minimize the same sum. The normal equations square the condition number of the weighted collocation matrix, so
/// [`Qr`](Self::Qr) keeps about twice as many digits on an ill-conditioned fit, and it accepts repeated abscissae;
/// [`NormalEquations`](Self::NormalEquations) needs strictly increasing ones.
///
/// **The default differs from SciPy's**: here it is [`NormalEquations`](Self::NormalEquations), in SciPy 1.16.3 it is
/// `"qr"`. Pass [`Qr`](Self::Qr) to follow SciPy.
///
/// ```
/// use tsci_interpolate::{make_lsq_spline, BSplineError, LsqMethod};
///
/// assert_eq!(LsqMethod::default(), LsqMethod::NormalEquations);
///
/// // two measurements at x = 0.5: only `Qr` accepts them
/// let x = [0.0, 0.5, 0.5, 1.0];
/// let y = [0.0, 0.4, 0.6, 1.0];
/// let t = [0.0, 0.0, 1.0, 1.0];
/// let s = make_lsq_spline(&x, &y, &[], &t, 1, None, LsqMethod::Qr)?;
/// assert!((s.eval(&[0.5])[0] - 0.5).abs() < 1e-12);
/// let error = make_lsq_spline(&x, &y, &[], &t, 1, None, LsqMethod::NormalEquations).unwrap_err();
/// assert!(matches!(error, BSplineError::DuplicateX { index: 2 }));
/// # Ok::<(), BSplineError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum LsqMethod {
    /// SciPy's `method="norm-eq"`: build the banded `A^T W^2 A` and `A^T W^2 y` and solve with a banded Cholesky
    /// factorization.
    #[default]
    NormalEquations,
    /// SciPy's `method="qr"`: reduce the banded `W A` to triangular form by Givens rotations (colmat's banded QR) and
    /// back-substitute.
    Qr,
}

/// Fits the weighted least-squares spline of degree `k` on the knots `t`, SciPy's `make_lsq_spline`: the spline
/// `S = sum_j c_j B_j` minimizing `sum_i (w_i (S(x_i) - y_i))^2`.
///
/// `y` is `[sample, batch...]` row-major with trailing shape `batch_shape` (`&[]` for scalar-valued data), real or
/// complex (a complex right-hand side is solved as separate real and imaginary columns, as SciPy views it). `w` are the
/// weights (`None` is all ones; a weight multiplies its row of the problem, so only its square matters to the minimizer,
/// its sign does not, and a zero weight removes the point). The knots must satisfy the Schoenberg-Whitney conditions,
/// and every `x` must lie in the base interval `t[k] ..= t[n]` with `n = len(t) - k - 1`. `x` must be strictly
/// increasing for [`LsqMethod::NormalEquations`] and non-decreasing for [`LsqMethod::Qr`].
///
/// [`LsqMethod::NormalEquations`] assembles `A^T W^2 A c = A^T W^2 y` (symmetric, positive definite, with `k`
/// sub-diagonals) in LAPACK's lower band storage and solves it with colmat's banded Cholesky factorization.
/// [`LsqMethod::Qr`] stores the `k + 1` nonzeros of each row of `W A` and reduces them with colmat's banded QR.
///
/// # Errors
///
/// [`BSplineError::BatchShapeTooLarge`] (`batch_shape`, or `y`'s implied length, overflows `usize`). Then, in SciPy's
/// order: [`BSplineError::NonFiniteInput`] (`x`, `y`, `t` or `w`), [`BSplineError::TooFewLsqPoints`] (fewer
/// than `k + 1` points), [`BSplineError::KnotsNotSorted`], [`BSplineError::SampleLength`] (`y` or `w` against `x`),
/// [`BSplineError::TooFewKnots`] (fewer than `2 k + 2` knots), [`BSplineError::OutOfBounds`] (a point outside
/// `t[k] ..= t[n]`), and then by method:
///
/// - [`LsqMethod::NormalEquations`]: [`BSplineError::DuplicateX`] and [`BSplineError::XNotIncreasing`], then
///   [`BSplineError::NotPositiveDefinite`] (SciPy's `LinAlgError`: a basis function without data, or fewer points than
///   coefficients);
/// - [`LsqMethod::Qr`]: [`BSplineError::XDecreasing`], then [`BSplineError::RankDeficient`] when no `n` distinct
///   abscissae of nonzero weight can be assigned one to each basis function inside its support (the
///   Schoenberg-Whitney condition, without which `W A` has rank below `n`), when the reduction meets an exactly zero
///   diagonal (a basis value or weighted value that underflowed), or when a coefficient comes out non-finite.
///
/// SciPy 1.16.3 does not report a rank-deficient `"qr"` problem: except for fewer points than coefficients, it returns
/// NaN, infinities or large arbitrary coefficients. A problem that satisfies the condition but is close to violating it
/// is solved, here as in SciPy, and has correspondingly large coefficients and errors.
///
/// With an empty batch (`batch_shape` containing 0) nothing is solved and neither method reports a singular matrix.
///
/// SciPy tests `x[-1] > t[-k]`, which admits points between `t[n]` and `t[n + 1]`, and does not test at all for
/// `k = 0`; its compiled code then writes out of bounds. Here the base interval is the contract for every `k`.
///
/// ```
/// use tsci_interpolate::{make_lsq_spline, LsqMethod};
///
/// // A straight line is reproduced exactly by a cubic with clamped knots.
/// let x: Vec<f64> = (0..11).map(|i| 0.1 * i as f64).collect();
/// let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
/// let t = [0.0, 0.0, 0.0, 0.0, 0.4, 0.7, 1.0, 1.0, 1.0, 1.0];
/// let s = make_lsq_spline(&x, &y, &[], &t, 3, None, LsqMethod::NormalEquations).unwrap();
/// assert!((s.eval(&[0.55])[0] - 2.1).abs() < 1e-12);
/// ```
#[allow(clippy::too_many_arguments)]
pub fn make_lsq_spline<T: Scalar>(
    x: &[f64],
    y: &[T],
    batch_shape: &[usize],
    t: &[f64],
    k: usize,
    w: Option<&[f64]>,
    method: LsqMethod,
) -> Result<BSpline<T>, BSplineError> {
    let batch = batch_len(batch_shape)
        .map_err(|_| BSplineError::BatchShapeTooLarge(batch_shape.to_vec()))?;
    if let Some(index) = x.iter().position(|v| !v.is_finite()) {
        return Err(BSplineError::NonFiniteInput { what: "x", index });
    }
    if let Some(index) = y.iter().position(|v| !v.is_finite()) {
        return Err(BSplineError::NonFiniteInput { what: "y", index });
    }
    if let Some(index) = t.iter().position(|v| !v.is_finite()) {
        return Err(BSplineError::NonFiniteInput { what: "t", index });
    }
    if let Some(index) = w.and_then(|w| w.iter().position(|v| !v.is_finite())) {
        return Err(BSplineError::NonFiniteInput { what: "w", index });
    }
    let m = x.len();
    if m < k + 1 {
        return Err(BSplineError::TooFewLsqPoints {
            len: m,
            needed: k + 1,
        });
    }
    if let Some(index) = t.windows(2).position(|pair| pair[1] < pair[0]) {
        return Err(BSplineError::KnotsNotSorted { index: index + 1 });
    }
    let expected = m
        .checked_mul(batch)
        .ok_or_else(|| BSplineError::BatchShapeTooLarge(batch_shape.to_vec()))?;
    if y.len() != expected {
        return Err(BSplineError::SampleLength {
            what: "y",
            actual: y.len(),
            expected,
        });
    }
    if t.len() < 2 * k + 2 {
        return Err(BSplineError::TooFewKnots {
            len: t.len(),
            degree: k,
        });
    }
    let nt = t.len() - k - 1;
    if let Some(&value) = x.iter().find(|&&v| v < t[k] || v > t[nt]) {
        return Err(BSplineError::OutOfBounds { value });
    }
    if let Some(w) = w
        && w.len() != m
    {
        return Err(BSplineError::SampleLength {
            what: "w",
            actual: w.len(),
            expected: m,
        });
    }
    match method {
        LsqMethod::NormalEquations => {
            if let Some(index) = x.windows(2).position(|pair| pair[1] <= pair[0]) {
                return Err(if x[index + 1] == x[index] {
                    BSplineError::DuplicateX { index: index + 1 }
                } else {
                    BSplineError::XNotIncreasing { index: index + 1 }
                });
            }
        }
        LsqMethod::Qr => {
            if let Some(index) = x.windows(2).position(|pair| pair[1] < pair[0]) {
                return Err(BSplineError::XDecreasing { index: index + 1 });
            }
        }
    }
    let from_parts = |c: Vec<T>| {
        BSpline::from_parts(
            t.to_vec(),
            c,
            k,
            batch_shape.to_vec(),
            batch,
            Extrapolate::Enabled,
        )
    };
    if batch == 0 {
        return Ok(from_parts(Vec::new()));
    }

    let c = match method {
        LsqMethod::NormalEquations => normal_equations(x, y, batch, t, k, w, nt)?,
        LsqMethod::Qr => qr(x, y, batch, t, k, w, nt)?,
    };
    Ok(from_parts(c))
}

/// The coefficients by the normal equations, `[coefficient, batch]`; `x` is strictly increasing and inside the base
/// interval, and `batch > 0`.
fn normal_equations<T: Scalar>(
    x: &[f64],
    y: &[T],
    batch: usize,
    t: &[f64],
    k: usize,
    w: Option<&[f64]>,
    nt: usize,
) -> Result<Vec<T>, BSplineError> {
    let m = x.len();
    let mut rhs = Rhs::new::<T>(nt, batch);
    let cols = rhs.cols();
    // SciPy's `ab`: the lower band of `A^T W^2 A`, `ab[i - j, j] = N[i, j]`, `k + 1` rows by `nt` columns
    let mut ab = vec![0.0; (k + 1) * nt];
    let weight = |j: usize| w.map_or(1.0, |w| w[j]);

    // `x` is strictly increasing, so the points of one knot interval are consecutive. The rows of such a group,
    // weighted, form a block `B` (points x (k + 1)) of the weighted design matrix on the columns `left - k ..= left`;
    // the group adds `B^T B` to the band and `B^T (W y)` to the right-hand side. SciPy's `norm_eq_lsq` adds the same
    // terms one point at a time.
    let mut work = vec![0.0; 2 * k + 2];
    let mut start = 0;
    while start < m {
        let left = find_interval(t, k, x[start], false)
            .ok_or(BSplineError::OutOfBounds { value: x[start] })?;
        let mut end = start + 1;
        while end < m && find_interval(t, k, x[end], false) == Some(left) {
            end += 1;
        }
        let mut block = Mat::<f64>::zeros(end - start, k + 1);
        let mut data = Mat::<f64>::zeros(end - start, cols);
        for (r, j) in (start..end).enumerate() {
            de_boor(t, x[j], k, left, 0, &mut work);
            let wj = weight(j);
            for (a, &value) in work[..=k].iter().enumerate() {
                block[(r, a)] = wj * value;
            }
            for entry in 0..batch {
                let value = y[j * batch + entry];
                data[(r, entry)] = wj * value.re();
                if T::IS_COMPLEX {
                    data[(r, batch + entry)] = wj * value.im();
                }
            }
        }
        let mut gram = Mat::<f64>::zeros(k + 1, k + 1);
        matmul(
            gram.as_mut(),
            Accum::Replace,
            block.transpose(),
            block.as_ref(),
            1.0,
            Par::Seq,
        );
        let mut moment = Mat::<f64>::zeros(k + 1, cols);
        matmul(
            moment.as_mut(),
            Accum::Replace,
            block.transpose(),
            data.as_ref(),
            1.0,
            Par::Seq,
        );
        // place the finished products into the band and the right-hand side: one addition per entry, no contraction
        let first = left - k;
        for r in 0..=k {
            for s in 0..=r {
                ab[(first + s) * (k + 1) + (r - s)] += gram[(r, s)];
            }
            for column in 0..cols {
                rhs.data[column * nt + first + r] += moment[(r, column)];
            }
        }
        start = end;
    }

    banded_cholesky_solve(&mut ab, k + 1, nt, k, &mut rhs.data, cols)
        .map_err(|index| BSplineError::NotPositiveDefinite { index })?;
    Ok(rhs.into_scalars::<T>())
}

/// The coefficients by the QR factorization of `W A`, `[coefficient, batch]`; `x` is non-decreasing and inside the base
/// interval, and `batch > 0`.
fn qr<T: Scalar>(
    x: &[f64],
    y: &[T],
    batch: usize,
    t: &[f64],
    k: usize,
    w: Option<&[f64]>,
    nt: usize,
) -> Result<Vec<T>, BSplineError> {
    let m = x.len();
    let cols = Rhs::new::<T>(0, batch).cols();
    // SciPy's `data_matrix`: the nonzeros of row `i` of `W A` are `packed[i, ..]`, on the columns from `offsets[i]`
    let mut packed = Mat::<f64>::zeros(m, k + 1);
    let mut offsets = Vec::with_capacity(m);
    let mut values = Mat::<f64>::zeros(m, cols);
    let mut work = vec![0.0; 2 * k + 2];
    // Schoenberg-Whitney: give basis function `column` the first unused distinct abscissa inside its support. The
    // supports move to the right with the column, so this greedy choice finds an assignment whenever one exists.
    let mut column = 0;
    let mut used = None;
    for (i, &xi) in x.iter().enumerate() {
        let left = find_interval(t, k, xi, false).ok_or(BSplineError::OutOfBounds { value: xi })?;
        de_boor(t, xi, k, left, 0, &mut work);
        let first = left - k;
        let weight = w.map_or(1.0, |w| w[i]);
        offsets.push(first);
        for (a, &value) in work[..=k].iter().enumerate() {
            packed[(i, a)] = weight * value;
        }
        for entry in 0..batch {
            let value = y[i * batch + entry];
            values[(i, entry)] = weight * value.re();
            if T::IS_COMPLEX {
                values[(i, batch + entry)] = weight * value.im();
            }
        }
        if (first..=left).contains(&column)
            && work[column - first] != 0.0
            && weight != 0.0
            && used != Some(xi)
        {
            column += 1;
            used = Some(xi);
        }
    }
    if column < nt {
        return Err(BSplineError::RankDeficient { column });
    }
    // With the condition met, `offsets[i] <= i` for every `i < nt` (fewer than `offsets[i]` rows cannot fill the columns
    // before `offsets[i]`), which the reduction requires.
    banded_qr_solve(packed.as_mut(), &offsets, nt, values.as_mut())
        .map_err(|column| BSplineError::RankDeficient { column })?;
    // back substitution runs from the last column, and a non-finite coefficient spreads to the earlier ones: report the
    // last one
    if let Some(column) = (0..nt)
        .rev()
        .find(|&i| (0..cols).any(|j| !values[(i, j)].is_finite()))
    {
        return Err(BSplineError::RankDeficient { column });
    }
    let mut rhs = Rhs::new::<T>(nt, batch);
    for j in 0..cols {
        for i in 0..nt {
            rhs.data[j * nt + i] = values[(i, j)];
        }
    }
    Ok(rhs.into_scalars::<T>())
}
