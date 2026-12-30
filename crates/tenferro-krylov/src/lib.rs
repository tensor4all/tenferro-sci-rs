//! Krylov solvers over tenferro tensors: the [`krylov`] crate (re-exported)
//! with tenferro tensors as its vectors.
//!
//! [`TensorVec`] implements [`krylov::Vector`] and [`TensorBasis`]
//! implements [`krylov::Basis`]; the execution context krylov passes to every
//! operation is the caller's tenferro engine, [`Context`] (`dyn Engine`). A
//! linear map is a plain closure over the tensors,
//! `FnMut(&mut Context, &TensorVec<S>, &mut TensorVec<S>) -> Result<(), Error>`,
//! which krylov accepts as a [`krylov::LinearMap`]. This is the lightest path.
//!
//! For a solve inside a traced program, [`KrylovOperator::record`] records an
//! operator `A(θ)·x`, written with tenferro traced operations, once for all
//! sizes, and [`TracedKrylovOps`] adds an eigensolve or a linear solve of it to
//! a trace. Traced solves run on the CPU engine; there is no eager entry
//! (tenferro-sci-rs#3).
//!
//! With the feature `autodiff`, `semantic_ad_rules` returns the rules that
//! differentiate the traced solves by implicit differentiation: the linear
//! solves in the right-hand side, parameters, shift coefficients and operator
//! captures, and the Hermitian eigensolve in its parameters and captures.
//!
//! The scalar type `S` is `f64` or `Complex64` ([`KrylovScalar`]). Tested on
//! the CPU engine.
//!
//! # SciPy mapping
//!
//! The rows below are validated in this crate's tests against dense
//! `numpy.linalg.eigh` / `scipy.linalg.solve` ground truth and against SciPy's
//! own iterative solvers on the same problems (`f64` and `Complex64`, CPU
//! engine).
//!
//! | SciPy | `tenferro-krylov` |
//! | --- | --- |
//! | `scipy.sparse.linalg.eigsh` (Hermitian; `which` = `LM`, `LA`, `SA`) | [`eigsolve`] or [`TracedKrylovOps::eigsolve`] with [`Lanczos`], [`Which::LargestMagnitude`], [`Which::LargestReal`], [`Which::SmallestReal`] |
//! | `scipy.sparse.linalg.cg` (Hermitian positive definite `a₀ + a₁A`) | [`linsolve`], [`TracedKrylovOps::linsolve_with`] or [`TracedKrylovOps::shifted_linsolve_with`] with [`Cg`] |
//! | `scipy.sparse.linalg.gmres` | the same with [`Gmres`] |
//! | `scipy.sparse.linalg.LinearOperator` | a closure implementing [`LinearMap`], or [`KrylovOperator::record`] |
//!
//! Differences in the interface: krylov's tolerances are absolute residual
//! norms (SciPy's `cg`/`gmres` use `rtol·‖b‖`), and non-convergence is reported
//! in [`ConvergenceInfo::converged`] / [`LinsolveInfo::converged`] instead of
//! SciPy's `info` code or `ArpackNoConvergence`. A traced solve fails with
//! [`Error::NotConverged`], or returns the last iterate with
//! [`Unconverged::Return`].
//!
//! # Not validated here
//!
//! The rest of krylov comes through the re-export and may work with
//! [`TensorVec`], but this crate does not test it:
//! [`arnoldi_eigsolve`], [`realeigsolve`], [`schursolve`],
//! [`davidson_eigsolve`], [`block_eigsolve`], [`svdsolve`], [`exponentiate`]
//! and [`expintegrator`]. GPU engines are not tested either.
//!
//! # Example
//!
//! The two lowest eigenvalues of a 3 × 3 symmetric matrix, with the matrix
//! applied by one tenferro contraction:
//!
//! ```
//! use tenferro_cpu::CpuEngine;
//! use tenferro_krylov::{eigsolve, Context, Lanczos, TensorBasis, TensorVec, Which, Workspace};
//! use tenferro_tensor::{DotGeneralConfig, Tensor, TensorRead};
//!
//! let mut engine = CpuEngine::serial();
//!
//! // A = [[2, -1, 0], [-1, 2, -1], [0, -1, 2]], eigenvalues 2 - √2, 2, 2 + √2.
//! let a = Tensor::from_vec_col_major(vec![3, 3], vec![2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0])?;
//! let matvec = DotGeneralConfig {
//!     lhs_contracting_dims: [1].as_slice().into(),
//!     rhs_contracting_dims: [0].as_slice().into(),
//!     lhs_batch_dims: [].as_slice().into(),
//!     rhs_batch_dims: [].as_slice().into(),
//! };
//! let mut op = |cx: &mut Context, x: &TensorVec<f64>, y: &mut TensorVec<f64>| {
//!     cx.dot_general_read_into(TensorRead::from_tensor(&a), x.read(), &matvec, y.write())?;
//!     Ok(())
//! };
//!
//! let x0 = TensorVec::new(Tensor::from_vec_col_major(vec![3], vec![1.0, 1.0, 0.5])?)?;
//! let basis = TensorBasis::with_capacity(&x0, 3, &mut engine)?;
//! let mut ws = Workspace::new(basis, &x0, &mut engine)?;
//! let alg = Lanczos::new(3, 10, 1e-12);
//! let (vals, _vecs, info) =
//!     eigsolve(&mut op, &x0, 2, Which::SmallestReal, &alg, &mut ws, &mut engine)?;
//! assert!(info.converged >= 2);
//! assert!((vals[0] - (2.0 - 2.0_f64.sqrt())).abs() < 1e-12);
//! assert!((vals[1] - 2.0).abs() < 1e-12);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#[cfg(feature = "autodiff")]
mod ad;
mod basis;
mod error;
mod execute;
mod operator;
mod ops;
mod options;
mod scalar;
mod traced;
mod vector;

#[cfg(feature = "autodiff")]
pub use ad::semantic_ad_rules;
pub use basis::TensorBasis;

/// The execution context krylov passes to every vector, basis and map
/// operation: the caller's tenferro engine.
///
/// It is `dyn Engine` with the `'static` object bound krylov's associated
/// type implies; any engine the caller owns coerces to `&mut Context`. Write
/// a linear map's context argument as `&mut Context` (`&mut dyn Engine` in a
/// closure signature names a shorter bound and does not match).
///
/// # Examples
///
/// ```
/// use tenferro_cpu::CpuEngine;
/// use tenferro_krylov::Context;
///
/// let mut engine = CpuEngine::serial();
/// let cx: &mut Context = &mut engine;
/// # let _ = cx;
/// ```
pub type Context = dyn tenferro_tensor::Engine;

/// An engine borrowed for any lifetime. `Context` is the `'static` case.
pub(crate) type DynEngine<'e> = dyn tenferro_tensor::Engine + 'e;

pub use error::{Error, OperatorValue};
pub use operator::KrylovOperator;
pub use ops::{extension_module, KRYLOV_EXTENSION_FAMILY_ID};
pub use options::{EigsolveOptions, LinearAlgorithm, LinsolveOptions, Unconverged};
pub use scalar::KrylovScalar;
pub use traced::{TracedKrylovOps, TracedSolveInfo};
pub use vector::TensorVec;

pub use krylov;
pub use krylov::{
    arnoldi_eigsolve, block_eigsolve, davidson_eigsolve, eigsolve, expintegrator, exponentiate,
    linsolve, realeigsolve, schursolve, svdsolve, AdjointMap, Arnoldi, Basis, BlockLanczos, Cg,
    ConvergenceInfo, Correction, Davidson, ExpInfo, Gkl, Gmres, KrylovProcess, Lanczos, LinearMap,
    LinearSolver, LinsolveInfo, MatRef, Orth, Preconditioner, Real, RealScalar, RestartResidual,
    Scalar, VecBasis, Vector, Which, Workspace,
};
