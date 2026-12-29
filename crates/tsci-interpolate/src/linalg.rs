//! The dense linear algebra AAA needs, all of it colmat's: GEMM for the Cauchy-matrix products, the SVD for the weights, and
//! the QZ-based generalized eigenvalue solver for poles and roots. Nothing is hand-written here, and no other crate is used.
//!
//! The pencil of poles and roots has a singular `B = diag(0, 1, ..., 1)`, so one eigenvalue is at infinity;
//! `scipy.linalg.eigvals` returns it as `inf`. colmat's `gevd_*` returns the homogeneous pairs `(alpha, beta)`, and
//! [`pencil_eigenvalues_real`] / [`pencil_eigenvalues_cplx`] form `alpha / beta` the way SciPy's `_make_eigvals` does.

use colmat::diag::Diag;
use colmat::dyn_stack::StackReq;
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::{evd_real, evd_scratch, BalanceJob, ComputeEigenvectors, EvdParams};
use colmat::linalg::gevd::{gevd_cplx, gevd_real, gevd_scratch};
use colmat::linalg::lu::tridiagonal::{solve_in_place, solve_in_place_scratch};
use colmat::linalg::matmul::matmul;
use colmat::mat::{Mat, MatMut, MatRef};
use colmat::reborrow::ReborrowMut;
use colmat::traits::ComplexField;
use colmat::{Accum, Auto, Par, Spec};
use num_complex::Complex;

use crate::scalar::{c64, cdiv};

/// A colmat decomposition did not converge (or the input held non-finite entries it cannot handle).
///
/// ```
/// use tsci_interpolate::LinalgError;
///
/// let e = LinalgError { operation: "svd" };
/// assert_eq!(e.to_string(), "svd did not converge");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{operation} did not converge")]
pub struct LinalgError {
    /// The operation that failed.
    pub operation: &'static str,
}

/// `lhs (rows x k) * rhs (k x cols)`, column-major slices, into caller-supplied column-major `out`.
pub(crate) fn matmul_into_generic<S: ComplexField + Copy>(
    lhs: &[S],
    rows: usize,
    k: usize,
    rhs: &[S],
    cols: usize,
    out: &mut [S],
) {
    debug_assert_eq!(lhs.len(), rows * k);
    debug_assert_eq!(rhs.len(), k * cols);
    debug_assert_eq!(out.len(), rows * cols);
    let l = MatRef::from_column_major_slice(lhs, rows, k);
    let r = MatRef::from_column_major_slice(rhs, k, cols);
    let dst = MatMut::from_column_major_slice_mut(out, rows, cols);
    matmul(dst, Accum::Replace, l, r, S::one_impl(), Par::Seq);
}

/// `lhs (rows x k) * rhs (k x cols)`, column-major slices, column-major result.
pub(crate) fn matmul_generic<S: ComplexField + Copy>(
    lhs: &[S],
    rows: usize,
    k: usize,
    rhs: &[S],
    cols: usize,
) -> Vec<S> {
    let mut out = vec![S::zero_impl(); rows * cols];
    matmul_into_generic(lhs, rows, k, rhs, cols, &mut out);
    out
}

/// Singular values and right singular vectors of the `rows x cols` column-major `a` (`rows >= 1`). A tall or square matrix
/// gets the thin SVD, a wide one the full SVD; `V` is `cols x cols` in both cases.
pub(crate) fn svd_right_generic<S: ComplexField + Copy>(
    a: &[S],
    rows: usize,
    cols: usize,
    real: impl Fn(&S) -> f64,
) -> Result<(Vec<f64>, Vec<S>), LinalgError> {
    debug_assert!(rows >= 1 && cols >= 1);
    let m = MatRef::from_column_major_slice(a, rows, cols);
    let svd = if rows >= cols {
        m.thin_svd(Par::Seq)
    } else {
        m.svd(Par::Seq)
    }
    .map_err(|_| LinalgError { operation: "svd" })?;
    let s = svd.S().column_vector();
    let sv: Vec<f64> = (0..rows.min(cols)).map(|i| real(&s[i])).collect();
    let v = svd.V();
    let mut out = Vec::with_capacity(cols * cols);
    for j in 0..cols {
        for i in 0..cols {
            out.push(v[(i, j)]);
        }
    }
    Ok((sv, out))
}

/// Reusable colmat workspace for the standard real eigenvalue problem.
pub(crate) struct RealEigenvalues {
    real: Diag<f64>,
    imaginary: Diag<f64>,
    scratch: MemBuffer,
    params: Spec<EvdParams, f64>,
}

impl RealEigenvalues {
    /// A solver without balancing, colmat's default.
    pub(crate) fn new(order: usize) -> Self {
        Self::with_balancing(order, BalanceJob::None)
    }

    /// A solver that first permutes and scales the matrix as LAPACK's `geev` does. The error of the eigenvalues is relative
    /// to the norm of the matrix, so one with entries of very different sizes needs this.
    pub(crate) fn balanced(order: usize) -> Self {
        Self::with_balancing(order, BalanceJob::Both)
    }

    fn with_balancing(order: usize, balance: BalanceJob) -> Self {
        let params: Spec<EvdParams, f64> = EvdParams {
            balance,
            ..<EvdParams as Auto<f64>>::auto()
        }
        .into();
        let req = evd_scratch::<f64>(
            order,
            ComputeEigenvectors::No,
            ComputeEigenvectors::No,
            Par::Seq.shape(),
            params,
        );
        Self {
            real: Diag::zeros(order),
            imaginary: Diag::zeros(order),
            scratch: MemBuffer::new(req),
            params,
        }
    }

    pub(crate) fn order(&self) -> usize {
        self.real.column_vector().nrows()
    }

    pub(crate) fn compute(
        &mut self,
        matrix: &[f64],
        eigenvalues: &mut Vec<c64>,
    ) -> Result<(), LinalgError> {
        let order = self.order();
        evd_real(
            MatRef::from_column_major_slice(matrix, order, order),
            self.real.as_mut(),
            self.imaginary.as_mut(),
            None,
            None,
            Par::Seq,
            MemStack::new(&mut self.scratch),
            self.params,
        )
        .map_err(|_| LinalgError {
            operation: "eigenvalue problem",
        })?;
        let (real, imaginary) = (self.real.column_vector(), self.imaginary.column_vector());
        eigenvalues.extend((0..order).map(|i| Complex::new(real[i], imaginary[i])));
        Ok(())
    }
}

/// SciPy's `_make_eigvals`: `alpha / beta`, `inf` where only `beta` is zero, `nan` where both are.
fn homogeneous_to_value(alpha: c64, beta: c64) -> c64 {
    let beta_zero = beta.re == 0.0 && beta.im == 0.0;
    let alpha_zero = alpha.re == 0.0 && alpha.im == 0.0;
    if !beta_zero {
        cdiv(alpha, beta)
    } else if !alpha_zero {
        Complex::new(f64::INFINITY, 0.0)
    } else {
        Complex::new(f64::NAN, f64::NAN)
    }
}

fn square_mat<S: ComplexField + Copy>(a: &[S], n: usize) -> Mat<S> {
    Mat::from_fn(n, n, |i, j| a[i + j * n])
}

/// Eigenvalues of the real pencil `(E, B)` (`dggev` in SciPy).
pub(crate) fn pencil_eigenvalues_real(
    e: &[f64],
    b: &[f64],
    n: usize,
) -> Result<Vec<c64>, LinalgError> {
    let err = LinalgError {
        operation: "generalized eigenvalue problem",
    };
    let (mut a, mut bm) = (square_mat(e, n), square_mat(b, n));
    let (mut re, mut im, mut beta) = (
        Diag::<f64>::zeros(n),
        Diag::<f64>::zeros(n),
        Diag::<f64>::zeros(n),
    );
    let req = gevd_scratch::<f64>(
        n,
        ComputeEigenvectors::No,
        ComputeEigenvectors::No,
        Par::Seq.shape(),
        Default::default(),
    );
    gevd_real(
        a.as_mut(),
        bm.as_mut(),
        re.as_mut(),
        im.as_mut(),
        beta.as_mut(),
        None,
        None,
        Par::Seq,
        MemStack::new(&mut MemBuffer::new(req)),
        Default::default(),
    )
    .map_err(|_| err)?;
    let (re, im, beta) = (re.column_vector(), im.column_vector(), beta.column_vector());
    Ok((0..n)
        .map(|i| homogeneous_to_value(Complex::new(re[i], im[i]), Complex::new(beta[i], 0.0)))
        .collect())
}

/// Eigenvalues of the complex pencil `(E, B)` (`zggev` in SciPy).
pub(crate) fn pencil_eigenvalues_cplx(
    e: &[c64],
    b: &[c64],
    n: usize,
) -> Result<Vec<c64>, LinalgError> {
    let err = LinalgError {
        operation: "generalized eigenvalue problem",
    };
    let (mut a, mut bm) = (square_mat(e, n), square_mat(b, n));
    let (mut alpha, mut beta) = (Diag::<c64>::zeros(n), Diag::<c64>::zeros(n));
    let req = gevd_scratch::<c64>(
        n,
        ComputeEigenvectors::No,
        ComputeEigenvectors::No,
        Par::Seq.shape(),
        Default::default(),
    );
    gevd_cplx(
        a.as_mut(),
        bm.as_mut(),
        alpha.as_mut(),
        beta.as_mut(),
        None,
        None,
        Par::Seq,
        MemStack::new(&mut MemBuffer::new(req)),
        Default::default(),
    )
    .map_err(|_| err)?;
    let (alpha, beta) = (alpha.column_vector(), beta.column_vector());
    Ok((0..n)
        .map(|i| homogeneous_to_value(alpha[i], beta[i]))
        .collect())
}

/// Solves `T X = B` in place for the real tridiagonal `T` with sub-, main and super-diagonals `lower`, `diagonal` and `upper`
/// (colmat's partially pivoted tridiagonal LU), where `rhs` holds the `ncols` columns of `B` contiguously
/// (column-major, `diagonal.len()` rows). The diagonals are overwritten by the factorization. A zero pivot is reported as
/// `Err(index)` and leaves `rhs` untouched.
pub(crate) fn tridiagonal_solve(
    lower: &mut [f64],
    diagonal: &mut [f64],
    upper: &mut [f64],
    rhs: &mut [f64],
    ncols: usize,
) -> Result<(), usize> {
    let n = diagonal.len();
    debug_assert_eq!(rhs.len(), n * ncols);
    let requirement: StackReq = solve_in_place_scratch::<f64>(n, ncols);
    let mut buffer = MemBuffer::new(requirement);
    solve_in_place(
        lower,
        diagonal,
        upper,
        MatMut::from_column_major_slice_mut(rhs, n, ncols),
        Par::Seq,
        MemStack::new(&mut buffer),
    )
    .map_err(|error| match error {
        colmat::linalg::lu::tridiagonal::TridiagonalError::SingularPivot { index } => index,
        // `TridiagonalError` is non-exhaustive; any future variant is also a failed solve.
        _ => 0,
    })
}

/// Solves `A X = B` in place for a real square band matrix with `kl` sub- and `ku` super-diagonals (colmat's partially pivoted
/// banded LU). `band` is LAPACK's general band storage, column-major with `2 kl + ku + 1` rows and `n` columns (`A[i, j]` at row
/// `kl + ku + i - j` of column `j`; the first `kl` rows are workspace); `rhs` holds the `ncols` columns of `B` contiguously
/// (column-major, `n` rows). `band` is overwritten by the factors. A zero pivot is reported as `Err(index)`; `rhs` is not
/// modified in that case.
pub(crate) fn banded_solve(
    band: &mut [f64],
    n: usize,
    kl: usize,
    ku: usize,
    rhs: &mut [f64],
    ncols: usize,
) -> Result<(), usize> {
    use colmat::linalg::lu::banded::{
        lu_in_place, lu_in_place_scratch, solve_in_place_scratch, BandedLuError,
    };
    let rows = 2 * kl + ku + 1;
    debug_assert_eq!(band.len(), rows * n);
    debug_assert_eq!(rhs.len(), n * ncols);
    if n == 0 {
        return Ok(());
    }
    let requirement = lu_in_place_scratch().or(solve_in_place_scratch());
    let mut buffer = MemBuffer::new(requirement);
    let mut pivots = vec![0usize; n];
    let factors = lu_in_place(
        MatMut::from_column_major_slice_mut(band, rows, n),
        kl,
        ku,
        &mut pivots,
        Par::Seq,
        MemStack::new(&mut buffer),
    )
    .map_err(|error| match error {
        BandedLuError::SingularPivot { index } => index,
        // `BandedLuError` is non-exhaustive; any future variant is also a failed factorization.
        _ => 0,
    })?;
    factors.solve_in_place(
        MatMut::from_column_major_slice_mut(rhs, n, ncols),
        Par::Seq,
        MemStack::new(&mut buffer),
    );
    Ok(())
}

/// Solves `A X = B` in place for a real symmetric positive-definite band matrix with `kd` sub-diagonals, by colmat's banded
/// Cholesky factorization (LAPACK `pbtrf` / `pbtrs`). `band` is the lower band in column-major storage with at least `kd + 1`
/// rows per column and `n` columns (`A[i, j]` for `i >= j` at row `i - j` of column `j`, so row zero is the diagonal;
/// `rows` is the column stride); `rhs` holds the `ncols` columns of `B` contiguously. `band` is overwritten by the factor.
/// A non-positive pivot is reported as `Err(index)`; `rhs` is not modified in that case.
pub(crate) fn banded_cholesky_solve(
    band: &mut [f64],
    rows: usize,
    n: usize,
    kd: usize,
    rhs: &mut [f64],
    ncols: usize,
) -> Result<(), usize> {
    use colmat::linalg::cholesky::banded::{
        cholesky_in_place, cholesky_in_place_scratch, solve_in_place_scratch,
    };
    use colmat::linalg::cholesky::llt::factor::LltError;
    debug_assert!(rows > kd);
    debug_assert_eq!(band.len(), rows * n);
    debug_assert_eq!(rhs.len(), n * ncols);
    if n == 0 {
        return Ok(());
    }
    let requirement = cholesky_in_place_scratch().or(solve_in_place_scratch());
    let mut buffer = MemBuffer::new(requirement);
    let factor = cholesky_in_place(
        MatMut::from_column_major_slice_mut(band, rows, n),
        kd,
        Par::Seq,
        MemStack::new(&mut buffer),
    )
    .map_err(|error| match error {
        LltError::NonPositivePivot { index } => index,
    })?;
    factor.solve_in_place(
        MatMut::from_column_major_slice_mut(rhs, n, ncols),
        Par::Seq,
        MemStack::new(&mut buffer),
    );
    Ok(())
}

/// Solves the least-squares problem `min ||A X - B||` for a real `m x n` matrix `A` with `nz` consecutive nonzeros per row,
/// by colmat's banded QR (Givens rotations and back substitution). `packed` is `m x nz`: `packed[(i, l)]` is
/// `A[i, offsets[i] + l]`; `rhs` holds `B` (`m` rows). `offsets` do not decrease, `offsets[i] + nz <= n`, and
/// `offsets[i] <= i` for `i < n` (colmat panics otherwise). On success the first `n` rows of `rhs` are `X`; `packed` is
/// overwritten by `R`. An exactly zero diagonal of `R` is reported as `Err(column)`.
pub(crate) fn banded_qr_solve(
    packed: MatMut<'_, f64>,
    offsets: &[usize],
    n: usize,
    mut rhs: MatMut<'_, f64>,
) -> Result<(), usize> {
    use colmat::linalg::qr::banded::{qr_in_place, BandedQrError};
    // neither step needs workspace
    let factor = qr_in_place(
        packed,
        offsets,
        n,
        rhs.rb_mut(),
        0,
        Par::Seq,
        MemStack::new(&mut []),
    );
    factor
        .solve_in_place(rhs, Par::Seq, MemStack::new(&mut []))
        .map_err(|error| match error {
            BandedQrError::ZeroDiagonal { index } => index,
            // `BandedQrError` is non-exhaustive; any future variant is also a failed solve.
            _ => 0,
        })
}

/// Solves `A X = B` in place for a real dense `n x n` matrix (column-major `a`) with colmat's partially pivoted LU; `rhs` holds the
/// `ncols` columns of `B` contiguously. An exactly zero (or non-finite) pivot of `U` is reported as `Err(index)`, as LAPACK's
/// `gesv` reports `info > 0`; `rhs` is not modified in that case.
pub(crate) fn dense_solve(a: &[f64], n: usize, rhs: &mut [f64], ncols: usize) -> Result<(), usize> {
    use colmat::linalg::solvers::Solve;
    debug_assert_eq!(a.len(), n * n);
    debug_assert_eq!(rhs.len(), n * ncols);
    if n == 0 {
        return Ok(());
    }
    let lu = MatRef::from_column_major_slice(a, n, n).partial_piv_lu(Par::Seq);
    let upper = lu.U();
    if let Some(index) = (0..n).find(|&i| upper[(i, i)] == 0.0 || !upper[(i, i)].is_finite()) {
        return Err(index);
    }
    lu.solve_in_place(MatMut::from_column_major_slice_mut(rhs, n, ncols), Par::Seq);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{banded_cholesky_solve, banded_solve, dense_solve, tridiagonal_solve};

    #[test]
    fn banded_cholesky_solve_matches_a_hand_solution_and_reports_a_bad_pivot() {
        // A = [4 1 0 0; 1 4 1 0; 0 1 4 1; 0 0 1 4] (kd = 1) in the lower band, x = (1, 2, 3, 4); the column stride 3
        // leaves one unused row per column
        let (n, kd, rows) = (4, 1, 3);
        let mut band = vec![0.0; rows * n];
        for j in 0..n {
            band[j * rows] = 4.0;
            if j + 1 < n {
                band[j * rows + 1] = 1.0;
            }
        }
        let x = [1.0, 2.0, 3.0, 4.0];
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            rhs[i] = 4.0 * x[i]
                + if i > 0 { x[i - 1] } else { 0.0 }
                + if i + 1 < n { x[i + 1] } else { 0.0 };
        }
        banded_cholesky_solve(&mut band, rows, n, kd, &mut rhs, 1).unwrap();
        for i in 0..n {
            assert!(
                (rhs[i] - x[i]).abs() <= 16.0 * f64::EPSILON * 4.0,
                "{rhs:?}"
            );
        }
        // the second leading minor is 1 * 1 - 2 * 2 < 0
        let mut band = vec![1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 0.0];
        let mut rhs = vec![1.0, 1.0, 1.0];
        assert_eq!(
            banded_cholesky_solve(&mut band, 3, 3, 1, &mut rhs, 1),
            Err(1)
        );
        assert_eq!(rhs, [1.0, 1.0, 1.0]);
    }

    #[test]
    fn banded_solve_matches_a_hand_solution_and_reports_a_zero_pivot() {
        // A = [2 1 0 0; 1 3 1 0; 0 1 4 1; 0 0 1 5] (kl = ku = 1), x = (1, 2, 3, 4), two right-hand sides
        let (n, kl, ku) = (4, 1, 1);
        let rows = 2 * kl + ku + 1;
        let mut band = vec![0.0; rows * n];
        let a = |i: usize, j: usize| match (i as isize - j as isize, i, j) {
            (0, _, _) => (i + 2) as f64,
            (1 | -1, _, _) => 1.0,
            _ => 0.0,
        };
        for j in 0..n {
            for i in j.saturating_sub(ku)..=(j + kl).min(n - 1) {
                band[j * rows + kl + ku + i - j] = a(i, j);
            }
        }
        let x = [1.0, 2.0, 3.0, 4.0];
        let mut rhs: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| a(i, j) * x[j]).sum())
            .collect();
        rhs.extend((0..n).map(|i| 2.0 * (0..n).map(|j| a(i, j) * x[j]).sum::<f64>()));
        banded_solve(&mut band, n, kl, ku, &mut rhs, 2).unwrap();
        for i in 0..n {
            assert!(
                (rhs[i] - x[i]).abs() <= 16.0 * f64::EPSILON * 4.0,
                "{rhs:?}"
            );
            assert!(
                (rhs[n + i] - 2.0 * x[i]).abs() <= 16.0 * f64::EPSILON * 8.0,
                "{rhs:?}"
            );
        }
        // a zero column is singular at step 0 and leaves the right-hand side untouched
        let mut band = vec![0.0; rows * n];
        let mut rhs = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(banded_solve(&mut band, n, kl, ku, &mut rhs, 1), Err(0));
        assert_eq!(rhs, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn dense_solve_matches_a_hand_solution_and_reports_a_zero_pivot() {
        // [0 1; 2 3] x = [2; 8] has x = (1, 2) and needs a row exchange (column-major storage)
        let mut rhs = vec![2.0, 8.0];
        dense_solve(&[0.0, 2.0, 1.0, 3.0], 2, &mut rhs, 1).unwrap();
        assert!(
            (rhs[0] - 1.0).abs() <= 8.0 * f64::EPSILON
                && (rhs[1] - 2.0).abs() <= 8.0 * f64::EPSILON
        );
        // two equal rows: the second pivot is zero
        let mut rhs = vec![1.0, 1.0];
        assert_eq!(dense_solve(&[1.0, 1.0, 2.0, 2.0], 2, &mut rhs, 1), Err(1));
        assert_eq!(rhs, [1.0, 1.0]);
    }

    #[test]
    fn tridiagonal_solve_matches_a_hand_solution_and_reports_a_zero_pivot() {
        // [2 1 0; 1 3 1; 0 1 4] x = [4; 10; 14] has the solution x = (1, 2, 3).
        let (mut l, mut d, mut u) = (vec![1.0, 1.0], vec![2.0, 3.0, 4.0], vec![1.0, 1.0]);
        let mut rhs = vec![4.0, 10.0, 14.0, 2.0, 5.0, 7.0];
        tridiagonal_solve(&mut l, &mut d, &mut u, &mut rhs, 2).unwrap();
        for (got, want) in rhs.iter().zip([1.0, 2.0, 3.0, 0.5, 1.0, 1.5]) {
            assert!(
                (got - want).abs() <= 8.0 * f64::EPSILON * 3.0,
                "{got} vs {want}"
            );
        }
        // A zero first column is singular: the pivot at step 0 is zero after pivoting.
        let (mut l, mut d, mut u) = (vec![0.0, 1.0], vec![0.0, 1.0, 1.0], vec![1.0, 1.0]);
        let mut rhs = vec![1.0, 2.0, 3.0];
        assert_eq!(
            tridiagonal_solve(&mut l, &mut d, &mut u, &mut rhs, 1),
            Err(0)
        );
        assert_eq!(rhs, [1.0, 2.0, 3.0]);
        // A zero last pivot is reported at the last index.
        let (mut l, mut d, mut u) = (vec![0.0, 0.0], vec![1.0, 1.0, 0.0], vec![0.0, 0.0]);
        let mut rhs = vec![1.0, 2.0, 3.0];
        assert_eq!(
            tridiagonal_solve(&mut l, &mut d, &mut u, &mut rhs, 1),
            Err(2)
        );
    }
}
