//! The error of every [`TensorVec`](crate::TensorVec),
//! [`TensorBasis`](crate::TensorBasis) and
//! [`KrylovOperator`](crate::KrylovOperator) operation, and of the traced
//! solves.

use std::fmt;

use tenferro_tensor::DType;

/// The value of a [`KrylovOperator`](crate::KrylovOperator) that an [`Error`]
/// is about.
///
/// # Examples
///
/// ```
/// use tenferro_krylov::OperatorValue;
///
/// assert_eq!(OperatorValue::Parameter(1).to_string(), "parameter 1");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperatorValue {
    /// The vector the operator is applied to.
    X,
    /// The parameter with this index, counted from 0.
    Parameter(usize),
    /// The result `A(θ)·x`.
    Output,
}

impl fmt::Display for OperatorValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::X => formatter.write_str("x"),
            Self::Parameter(index) => write!(formatter, "parameter {index}"),
            Self::Output => formatter.write_str("output"),
        }
    }
}

/// Failure of a tensor vector, basis or operator operation, or of a solve
/// recorded with [`TracedKrylovOps`](crate::TracedKrylovOps).
///
/// The re-exported krylov solvers wrap it as [`krylov::Error::Vector`]; for
/// them non-convergence is not an error and is reported through krylov's
/// convergence information. A traced solve returns
/// [`NotConverged`](Self::NotConverged) unless told otherwise.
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
    /// Recording an operator failed in tenferro's tracing layer, or in the
    /// operator closure; the tenferro error is passed through.
    #[error(transparent)]
    Runtime(#[from] tenferro_runtime::Error),
    /// An operator was recorded for a dtype this crate does not support.
    #[error("operator dtype {actual:?} is not supported; use F64 or C64")]
    UnsupportedDType {
        /// The dtype that was requested.
        actual: DType,
    },
    /// An operator received another number of parameters than it was recorded
    /// with.
    #[error("operator takes {expected} parameters, got {actual}")]
    OperatorParameterCount {
        /// The number of parameters of the recording.
        expected: usize,
        /// The number of parameters that were passed.
        actual: usize,
    },
    /// An operator's input or output has another dtype than the operator.
    #[error("operator {value} has dtype {actual:?}, expected {expected:?}")]
    OperatorDType {
        /// The input or output concerned.
        value: OperatorValue,
        /// The dtype of the operator.
        expected: DType,
        /// The dtype of the value.
        actual: DType,
    },
    /// An operator's input has another rank than recorded, or its output has
    /// another rank than `x`.
    #[error("operator {value} has rank {actual}, expected {expected}")]
    OperatorRank {
        /// The input or output concerned.
        value: OperatorValue,
        /// The recorded rank; for the output, the rank of `x`.
        expected: usize,
        /// The rank of the value.
        actual: usize,
    },
    /// The operator does not map `x` to a vector of the same shape.
    #[error("operator output shape {actual:?} differs from the shape {expected:?} of x")]
    OperatorShape {
        /// The shape of `x`.
        expected: Vec<usize>,
        /// The shape of the output.
        actual: Vec<usize>,
    },
    /// A traced solve did not reach its tolerance.
    #[error(
        "Krylov solve did not converge: {converged} of {requested} results after {iterations} \
         iterations, largest residual norm {residual_norm:e}, tolerance {tolerance:e}"
    )]
    NotConverged {
        /// The number of converged results.
        converged: usize,
        /// The number of requested results: `howmany`, or 1 for a linear solve.
        requested: usize,
        /// The largest residual norm of the requested results.
        residual_norm: f64,
        /// The absolute residual tolerance.
        tolerance: f64,
        /// The number of iterations, counted as in
        /// [`TracedSolveInfo::iterations`](crate::TracedSolveInfo::iterations).
        iterations: usize,
    },
    /// The start vector of an eigensolve lies in an invariant subspace with
    /// fewer dimensions than the number of requested eigenpairs.
    #[error("found {found} eigenpairs in the Krylov space of the start vector, not {requested}")]
    TooFewEigenpairs {
        /// The number of requested eigenpairs.
        requested: usize,
        /// The number of eigenpairs of the Krylov space.
        found: usize,
    },
    /// The cotangent of an eigenvector depends on the phase of the vector,
    /// which is arbitrary, so the derivative of the eigensolve is not defined.
    /// The loss must not change when an eigenvector is multiplied by a phase.
    #[error(
        "the loss depends on the arbitrary phase of eigenvector {index}: its cotangent has the \
         component {component:e} along it, tolerance {tolerance:e}"
    )]
    PhaseDependentCotangent {
        /// The eigenvector, counted from 0 in the order of the result.
        index: usize,
        /// `|Im⟨v, v̄⟩|` for the eigenvector `v` and its cotangent `v̄`.
        component: f64,
        /// The largest value taken for an error of the calculation. It scales
        /// with the cotangents: `1e-8` plus the tolerance of the eigensolve (at
        /// most `1e-4`) times `‖v̄‖`, plus `1e-14` times the norm of the
        /// cotangents of all eigenvectors together.
        tolerance: f64,
    },
    /// krylov rejected the arguments of a traced solve, or its iteration broke
    /// down.
    #[error(transparent)]
    Solver(Box<krylov::Error<Error>>),
}
