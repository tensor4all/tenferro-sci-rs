//! The error of every [`TensorVec`](crate::TensorVec) and
//! [`TensorBasis`](crate::TensorBasis) operation.

use tenferro_tensor::DType;

/// Failure of a tensor vector or basis operation.
///
/// krylov wraps it as [`krylov::Error::Vector`]; non-convergence is not an
/// error and is reported through krylov's convergence information.
///
/// # Examples
///
/// ```
/// use tenferro_krylov::{Error, TensorVec};
/// use tenferro_tensor::{DType, Tensor};
///
/// let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f32, 2.0])?;
/// let err = TensorVec::<f64>::new(x).unwrap_err();
/// assert!(matches!(err, Error::DType { expected: DType::F64, actual: DType::F32 }));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A tenferro engine operation failed; the tenferro error is passed through.
    #[error(transparent)]
    Tensor(#[from] tenferro_tensor::Error),
    /// The tensor's dtype is not the vector's scalar type.
    #[error("tensor dtype {actual:?} is not the vector scalar type {expected:?}")]
    DType {
        /// The dtype of the scalar type `S`.
        expected: DType,
        /// The dtype of the tensor that was passed.
        actual: DType,
    },
    /// A basis received a vector of another shape than the one it was built for.
    #[error("vector shape {actual:?} differs from the basis vector shape {expected:?}")]
    Shape {
        /// The vector shape of the basis.
        expected: Vec<usize>,
        /// The shape of the vector that was passed.
        actual: Vec<usize>,
    },
    /// A basis operation was called outside the krylov `Basis` contract
    /// (a full basis, an index past `len`, coefficients of the wrong length,
    /// or a rotation matrix of the wrong shape).
    #[error("basis contract violated: {0}")]
    Basis(&'static str),
}
