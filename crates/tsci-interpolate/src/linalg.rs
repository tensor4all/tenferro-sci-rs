//! The dense linear algebra AAA needs, all of it colmat's: GEMM for the Cauchy-matrix products, the SVD for the weights, and
//! the QZ-based generalized eigenvalue solver for poles and roots. Nothing is hand-written here, and no other crate is used.
//!
//! The pencil of poles and roots has a singular `B = diag(0, 1, ..., 1)`, so one eigenvalue is at infinity;
//! `scipy.linalg.eigvals` returns it as `inf`. colmat's `gevd_*` returns the homogeneous pairs `(alpha, beta)`, and
//! [`pencil_eigenvalues_real`] / [`pencil_eigenvalues_cplx`] form `alpha / beta` the way SciPy's `_make_eigvals` does.

use colmat::diag::Diag;
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::{evd_real, evd_scratch, ComputeEigenvectors};
use colmat::linalg::gevd::{gevd_cplx, gevd_real, gevd_scratch};
use colmat::linalg::matmul::matmul;
use colmat::mat::{Mat, MatRef};
use colmat::traits::ComplexField;
use colmat::{Accum, Par};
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

/// `lhs (rows x k) * rhs (k x cols)`, column-major slices, column-major result.
pub(crate) fn matmul_generic<S: ComplexField + Copy>(
    lhs: &[S],
    rows: usize,
    k: usize,
    rhs: &[S],
    cols: usize,
) -> Vec<S> {
    debug_assert_eq!(lhs.len(), rows * k);
    debug_assert_eq!(rhs.len(), k * cols);
    let l = MatRef::from_column_major_slice(lhs, rows, k);
    let r = MatRef::from_column_major_slice(rhs, k, cols);
    let mut out = Mat::<S>::zeros(rows, cols);
    matmul(out.as_mut(), Accum::Replace, l, r, S::one_impl(), Par::Seq);
    let mut v = Vec::with_capacity(rows * cols);
    for j in 0..cols {
        for i in 0..rows {
            v.push(out[(i, j)]);
        }
    }
    v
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
}

impl RealEigenvalues {
    pub(crate) fn new(order: usize) -> Self {
        let req = evd_scratch::<f64>(
            order,
            ComputeEigenvectors::No,
            ComputeEigenvectors::No,
            Par::Seq.shape(),
            Default::default(),
        );
        Self {
            real: Diag::zeros(order),
            imaginary: Diag::zeros(order),
            scratch: MemBuffer::new(req),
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
            Default::default(),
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
