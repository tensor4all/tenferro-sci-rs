//! Dense-Hessian products of the solvers that take a Hessian matrix.

use colmat::mat::MatRef;

/// `H · v` through colmat, for a column-major `n × n` slice `h` with `n = v.len()`.
pub(super) fn product(h: &[f64], v: &[f64]) -> Vec<f64> {
    let n = v.len();
    let hv = MatRef::from_column_major_slice(h, n, n) * MatRef::from_column_major_slice(v, n, 1);
    hv.col(0).iter().copied().collect()
}
