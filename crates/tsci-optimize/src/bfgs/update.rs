//! The BFGS update of the inverse Hessian approximation.
//!
//! Written independently from the formula `H' = (I − ρ s yᵀ) H (I − ρ y sᵀ) + ρ s sᵀ`,
//! `ρ = 1/(yᵀs)` (Nocedal & Wright, *Numerical Optimization*, the BFGS inverse update; SciPy's
//! `_minimize_bfgs` evaluates the same expression). Expanded for a symmetric `H`, with `u = H y`:
//!
//! ```text
//! H' = H + c s sᵀ − ρ (u sᵀ + s uᵀ),      c = ρ + ρ² yᵀu,
//! ```
//!
//! which is symmetric term by term. Dense products go through `colmat`, behind [`InverseHessian`] (no
//! `colmat` type is public).

use super::inverse_hessian::InverseHessian;
use colmat::linalg::matmul::matmul;
use colmat::{Accum, MatMut, MatRef, Par};

/// Why [`inverse_update`] refused a pair.
///
/// # Examples
///
/// ```
/// use tsci_optimize::bfgs::{inverse_update, InverseHessian, UpdateError};
///
/// let mut h = InverseHessian::identity(2);
/// assert_eq!(inverse_update(&mut h, &[1.0], &[1.0, 2.0]), Err(UpdateError::DimensionMismatch));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum UpdateError {
    /// `h` is not square of the dimension of `s` and `y`, or `s` and `y` differ in length.
    #[error("h must be n x n and s, y of length n")]
    DimensionMismatch,
    /// `yᵀs <= 0` (or NaN): the update needs `ρ = 1/(yᵀs) > 0` to keep `H` positive definite. SciPy applies `ρ = 1000` at exactly 0 and
    /// the formula as it stands for a negative `yᵀs`; this crate does not (decision on #42): the pair is refused and `H` is
    /// left unchanged. A boundary note, not a `tell` path: strong Wolfe steps have `yᵀs > 0`.
    #[error("the curvature yᵀs must be positive")]
    NonPositiveCurvature,
}

// Matrix–vector products (`N = 1`) and the rank-1 updates (`K = 1`) are `colmat::linalg::matmul` (`Par::Seq`, the matrix is
// local), not handwritten loops (REPOSITORY_RULES, "Kernels"). There is no `ger`/`syr2` here and no performance claim:
// `matmul` is the one audited product, and a profile decides whether a dedicated kernel pays.

/// An `rows × cols` column-major view of the front of `v`.
fn view(v: &[f64], rows: usize, cols: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(&v[..rows * cols], rows, cols)
}

/// `aᵀ b` as a `1 × n` by `n × 1` product.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut out = [0.0];
    matmul(
        MatMut::from_column_major_slice_mut(&mut out, 1, 1),
        Accum::Replace,
        view(a, 1, a.len()),
        view(b, b.len(), 1),
        1.0,
        Par::Seq,
    );
    out[0]
}

/// Applies the BFGS update to the inverse Hessian approximation `h` in place.
///
/// For `yᵀs > 0` and a symmetric positive definite `h` the result is symmetric positive definite
/// and satisfies the secant equation `h' y = s`. The update is computed in the symmetric form of the
/// module docs and allocates nothing (the workspace lives in `h`).
///
/// # Errors
///
/// - [`UpdateError::DimensionMismatch`] if `h` is not `n × n` for `s.len() == y.len() == n`,
/// - [`UpdateError::NonPositiveCurvature`] if `yᵀs <= 0`; `h` is left unchanged.
///
/// # Examples
///
/// ```
/// use tsci_optimize::bfgs::{inverse_update, InverseHessian};
///
/// let mut h = InverseHessian::identity(2);
/// let (s, y) = ([1.0, 0.0], [2.0, 0.0]);
/// inverse_update(&mut h, &s, &y)?;
/// // secant equation: h y = s
/// let hv = h.to_row_major();
/// assert!((hv[0] * y[0] + hv[1] * y[1] - s[0]).abs() < 1e-15);
/// assert!((hv[2] * y[0] + hv[3] * y[1] - s[1]).abs() < 1e-15);
/// # Ok::<(), tsci_optimize::bfgs::UpdateError>(())
/// ```
pub fn inverse_update(h: &mut InverseHessian, s: &[f64], y: &[f64]) -> Result<(), UpdateError> {
    let n = s.len();
    if y.len() != n || h.dim() != n {
        return Err(UpdateError::DimensionMismatch);
    }
    let ys = dot(y, s);
    // `ys.is_nan()` is refused as well: the comparison below is false for NaN
    if ys.is_nan() || ys <= 0.0 {
        return Err(UpdateError::NonPositiveCurvature);
    }
    let rho = 1.0 / ys;
    let InverseHessian { m, ws } = h;
    // ws = [ s | u ] with u = H y
    let (sv, u) = ws.split_at_mut(n);
    sv.copy_from_slice(s);
    matmul(
        MatMut::from_column_major_slice_mut(u, n, 1),
        Accum::Replace,
        &*m,
        view(y, n, 1),
        1.0,
        Par::Seq,
    );
    let (s_col, u_col) = (view(sv, n, 1), view(u, n, 1));
    let c = rho + rho * rho * dot(y, u);
    // Three rank-1 products (`K = 1`): H += c s sᵀ, H −= ρ s uᵀ, H −= ρ u sᵀ.
    matmul(&mut *m, Accum::Add, s_col, s_col.transpose(), c, Par::Seq);
    matmul(
        &mut *m,
        Accum::Add,
        s_col,
        u_col.transpose(),
        -rho,
        Par::Seq,
    );
    matmul(
        &mut *m,
        Accum::Add,
        u_col,
        s_col.transpose(),
        -rho,
        Par::Seq,
    );
    Ok(())
}

/// `out = −H g` (the workspace-free core of [`search_direction`]; lengths are the caller's contract).
pub(crate) fn neg_apply(h: &InverseHessian, g: &[f64], out: &mut [f64]) -> Result<(), UpdateError> {
    let n = g.len();
    if h.dim() != n || out.len() != n {
        return Err(UpdateError::DimensionMismatch);
    }
    matmul(
        MatMut::from_column_major_slice_mut(out, n, 1),
        Accum::Replace,
        &h.m,
        view(g, n, 1),
        -1.0,
        Par::Seq,
    );
    Ok(())
}

/// The search direction `p = −H g` of the BFGS iteration, for the inverse Hessian approximation `h`.
///
/// # Errors
///
/// [`UpdateError::DimensionMismatch`] if `h` is not `n × n` for `g.len() == n`.
///
/// # Examples
///
/// ```
/// use tsci_optimize::bfgs::{search_direction, InverseHessian};
///
/// let h = InverseHessian::identity(2);
/// assert_eq!(search_direction(&h, &[3.0, -4.0])?, vec![-3.0, 4.0]);
/// # Ok::<(), tsci_optimize::bfgs::UpdateError>(())
/// ```
pub fn search_direction(h: &InverseHessian, g: &[f64]) -> Result<Vec<f64>, UpdateError> {
    let mut p = vec![0.0; g.len()];
    neg_apply(h, g, &mut p)?;
    Ok(p)
}
