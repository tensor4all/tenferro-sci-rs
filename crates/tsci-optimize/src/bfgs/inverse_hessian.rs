//! The dense inverse Hessian approximation of BFGS, as a `minimize`-owned type.
//!
//! The matrix is stored by a `colmat` matrix, which is an implementation detail: no `colmat` type appears in a public signature
//! of this crate (review of #42: "I would rather lose the direct test than commit to colmat's type in our semver surface"). The
//! type is host memory by construction (dense BFGS is host-only because its state is dense).

use super::update::UpdateError;
use colmat::Mat;

/// An `n × n` inverse Hessian approximation `H`, row-major in its public accessors.
///
/// # Examples
///
/// ```
/// use tsci_optimize::bfgs::InverseHessian;
///
/// let h = InverseHessian::from_row_major(2, &[1.0, 2.0, 3.0, 4.0])?;
/// assert_eq!(h.dim(), 2);
/// assert_eq!(h.get(0, 1), Some(2.0));
/// assert_eq!(h.get(2, 0), None);
/// assert_eq!(h.to_row_major(), vec![1.0, 2.0, 3.0, 4.0]);
/// assert_eq!(InverseHessian::identity(2).to_row_major(), vec![1.0, 0.0, 0.0, 1.0]);
/// # Ok::<(), tsci_optimize::bfgs::UpdateError>(())
/// ```
#[derive(Clone, Debug)]
pub struct InverseHessian {
    pub(crate) m: Mat<f64>,
    /// Workspace of the update (`2 n` entries: `s` and `H y`), allocated with the matrix so that
    /// the update allocates nothing itself.
    pub(crate) ws: Vec<f64>,
}

impl InverseHessian {
    /// The identity (`H₀ = I`, SciPy's `hess_inv0 = None`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::bfgs::InverseHessian;
    /// assert_eq!(InverseHessian::identity(3).get(1, 1), Some(1.0));
    /// ```
    pub fn identity(n: usize) -> Self {
        Self {
            m: Mat::identity(n, n),
            ws: vec![0.0; 2 * n],
        }
    }

    /// A matrix from `n·n` row-major entries.
    ///
    /// # Errors
    ///
    /// [`UpdateError::DimensionMismatch`] if `data.len() != n * n`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::bfgs::{InverseHessian, UpdateError};
    /// assert!(matches!(InverseHessian::from_row_major(2, &[1.0]), Err(UpdateError::DimensionMismatch)));
    /// ```
    pub fn from_row_major(n: usize, data: &[f64]) -> Result<Self, UpdateError> {
        if data.len() != n * n {
            return Err(UpdateError::DimensionMismatch);
        }
        Ok(Self {
            m: Mat::from_fn(n, n, |i, j| data[i * n + j]),
            ws: vec![0.0; 2 * n],
        })
    }

    /// The dimension `n`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::bfgs::InverseHessian;
    /// assert_eq!(InverseHessian::identity(4).dim(), 4);
    /// ```
    pub fn dim(&self) -> usize {
        self.m.nrows()
    }

    /// The entry `(i, j)`, `None` outside the matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::bfgs::InverseHessian;
    /// assert_eq!(InverseHessian::identity(2).get(0, 0), Some(1.0));
    /// ```
    pub fn get(&self, i: usize, j: usize) -> Option<f64> {
        let n = self.dim();
        (i < n && j < n).then(|| self.m[(i, j)])
    }

    /// A row-major copy of the `n·n` entries.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::bfgs::InverseHessian;
    /// assert_eq!(InverseHessian::identity(1).to_row_major(), vec![1.0]);
    /// ```
    pub fn to_row_major(&self) -> Vec<f64> {
        let n = self.dim();
        let mut v = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                v.push(self.m[(i, j)]);
            }
        }
        v
    }
}
