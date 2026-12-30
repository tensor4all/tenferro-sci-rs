//! [`TracedKrylovOps`]: Krylov solves recorded on a trace.

use std::sync::Arc;

use krylov::Which;
use tenferro_runtime::{ErrorPhase, TraceContext, TracedTensor};

use crate::ops::{Eigsolve, KrylovOp, Linsolve};
use crate::{EigsolveOptions, Error, KrylovOperator, LinsolveOptions};

/// How a traced solve went, as outputs of the traced program.
///
/// # Examples
///
/// ```
/// use tenferro_krylov::{KrylovOperator, TracedKrylovOps};
/// use tenferro_runtime::{DType, TraceContext};
///
/// let a = KrylovOperator::record(DType::F64, 1, &[1], |_, x, p| p[0].mul(x))?;
/// let trace = TraceContext::new();
/// let diagonal = trace.from_vec_col_major(vec![2], vec![2.0_f64, 4.0])?;
/// let b = trace.from_vec_col_major(vec![2], vec![1.0_f64, 1.0])?;
/// let (_x, info) = trace.linsolve(&a, &[&diagonal], &b)?;
/// assert_eq!((info.converged.dtype(), info.converged.rank()), (DType::I64, 0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TracedSolveInfo {
    /// Residual norms, `F64`: shape `[howmany]` for an eigensolve, a scalar
    /// for a linear solve.
    pub residual_norm: TracedTensor,
    /// Number of converged results, an `I64` scalar: at most `howmany` for an
    /// eigensolve, 0 or 1 for a linear solve.
    pub converged: TracedTensor,
    /// Iterations, an `I64` scalar: Krylov subspaces built for an eigensolve
    /// and GMRES, steps for CG.
    pub iterations: TracedTensor,
    /// Applications of the operator, an `I64` scalar.
    pub applications: TracedTensor,
}

/// Krylov solves of a [`KrylovOperator`] recorded on a trace, with the trace
/// as the receiver.
///
/// A solve is one extension operation. It runs when the compiled program runs,
/// and applies the recorded operator on the same engine. The runtime needs
/// this crate's [`extension_module`](crate::extension_module) and those of the
/// operations inside the operator.
///
/// Limits: CPU engines. The solves are differentiable with the rules of
/// `semantic_ad_rules` (feature `autodiff`), whose documentation states the
/// conditions.
///
/// # Errors at run time
///
/// A run fails with a `tenferro_runtime::Error` whose
/// [`source`](std::error::Error::source) is an [`Error`]:
/// [`Error::NotConverged`] unless
/// [`Unconverged::Return`](crate::Unconverged::Return) is set,
/// [`Error::TooFewEigenpairs`], or [`Error::Solver`] for a failure krylov
/// reports, such as an operator that is not positive definite in CG. Errors of
/// the operator's own operations are passed through unchanged.
///
/// # Examples
///
/// The two lowest eigenvalues of a symmetric matrix that is a parameter:
///
/// ```
/// use tenferro_cpu::CpuEngine;
/// use tenferro_krylov::{KrylovOperator, TracedKrylovOps, Which};
/// use tenferro_runtime::{DType, ExecutionEngine, GraphCompiler, Runtime, TraceContext};
///
/// let h = KrylovOperator::record(DType::F64, 2, &[2], |_, x, p| p[0].matmul(x))?;
///
/// let trace = TraceContext::new();
/// // [[2, -1, 0], [-1, 2, -1], [0, -1, 2]], eigenvalues 2 - √2, 2, 2 + √2.
/// let a = trace.from_vec_col_major(
///     vec![3, 3],
///     vec![2.0_f64, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0],
/// )?;
/// let x0 = trace.from_vec_col_major(vec![3, 1], vec![1.0_f64, 1.0, 0.5])?;
/// let (values, vectors, _info) = trace.eigsolve(&h, &[&a], &x0, 2, Which::SmallestReal)?;
/// let program = GraphCompiler::new().compile(&[&values, &vectors], &[])?;
///
/// let mut engine = CpuEngine::serial();
/// let mut builder = Runtime::builder();
/// builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
/// builder.install_extension_module(tenferro_krylov::extension_module::<CpuEngine>(
///     tenferro_cpu::runtime_engine_id()?,
/// )?)?;
/// let runtime = builder.build()?;
/// let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
/// let outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
///
/// let read = outputs[0].read();
/// let values = read.as_slice::<f64>()?;
/// assert!((values[0] - (2.0 - 2.0_f64.sqrt())).abs() < 1e-12);
/// assert!((values[1] - 2.0).abs() < 1e-12);
/// assert_eq!(outputs[1].read().shape(), &[3, 1, 2]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait TracedKrylovOps {
    /// [`eigsolve_with`](Self::eigsolve_with) with the default options.
    ///
    /// # Errors
    ///
    /// Those of [`eigsolve_with`](Self::eigsolve_with).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::{KrylovOperator, TracedKrylovOps, Which};
    /// use tenferro_runtime::{DType, TraceContext};
    ///
    /// let h = KrylovOperator::record(DType::F64, 1, &[1], |_, x, p| p[0].mul(x))?;
    /// let trace = TraceContext::new();
    /// let diagonal = trace.from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
    /// let x0 = trace.from_vec_col_major(vec![3], vec![1.0_f64; 3])?;
    /// let (values, vectors, _) = trace.eigsolve(&h, &[&diagonal], &x0, 2, Which::LargestReal)?;
    /// assert_eq!(values.concrete_shape()?, [2]);
    /// assert_eq!(vectors.concrete_shape()?, [3, 2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn eigsolve(
        &self,
        operator: &KrylovOperator,
        parameters: &[&TracedTensor],
        x0: &TracedTensor,
        howmany: usize,
        which: Which,
    ) -> Result<(TracedTensor, TracedTensor, TracedSolveInfo), Error> {
        let options = EigsolveOptions::default();
        self.eigsolve_with(operator, parameters, x0, howmany, which, &options)
    }

    /// `howmany` eigenpairs of the Hermitian operator `A(θ)`, selected by
    /// `which`, by thick-restart Lanczos from the start vector `x0`.
    ///
    /// Returns the eigenvalues (`F64`, shape `[howmany]`, in the order of
    /// `which`), the orthonormal eigenvectors stacked along a new last axis
    /// (shape `[shape of x0..., howmany]`) and the convergence data. The
    /// phases of the eigenvectors are arbitrary. That `A(θ)` is Hermitian is
    /// the caller's contract and is not checked.
    ///
    /// # Errors
    ///
    /// - [`Error::OperatorParameterCount`], [`Error::OperatorDType`] or
    ///   [`Error::OperatorRank`] when `x0` or `parameters` do not fit the
    ///   recording.
    /// - [`Error::Solver`] when `howmany` is zero.
    /// - [`Error::Runtime`] when a value belongs to another trace, or shapes
    ///   known at trace time do not fit the operator. Other shape errors are
    ///   reported when the program is prepared.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::{EigsolveOptions, KrylovOperator, Lanczos, TracedKrylovOps, Which};
    /// use tenferro_runtime::{DType, TraceContext};
    ///
    /// let h = KrylovOperator::record(DType::F64, 1, &[1], |_, x, p| p[0].mul(x))?;
    /// let trace = TraceContext::new();
    /// let diagonal = trace.from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
    /// let x0 = trace.from_vec_col_major(vec![3], vec![1.0_f64; 3])?;
    /// let options = EigsolveOptions::default().algorithm(Lanczos::new(3, 10, 1e-9));
    /// let (_, _, info) =
    ///     trace.eigsolve_with(&h, &[&diagonal], &x0, 1, Which::SmallestReal, &options)?;
    /// assert_eq!(info.residual_norm.concrete_shape()?, [1]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn eigsolve_with(
        &self,
        operator: &KrylovOperator,
        parameters: &[&TracedTensor],
        x0: &TracedTensor,
        howmany: usize,
        which: Which,
        options: &EigsolveOptions,
    ) -> Result<(TracedTensor, TracedTensor, TracedSolveInfo), Error>;

    /// [`linsolve_with`](Self::linsolve_with) with the default options.
    ///
    /// # Errors
    ///
    /// Those of [`linsolve_with`](Self::linsolve_with).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::{KrylovOperator, TracedKrylovOps};
    /// use tenferro_runtime::{DType, TraceContext};
    ///
    /// let a = KrylovOperator::record(DType::F64, 1, &[1], |_, x, p| p[0].mul(x))?;
    /// let trace = TraceContext::new();
    /// let diagonal = trace.from_vec_col_major(vec![2], vec![2.0_f64, 4.0])?;
    /// let b = trace.from_vec_col_major(vec![2], vec![1.0_f64, 1.0])?;
    /// let (x, _) = trace.linsolve(&a, &[&diagonal], &b)?;
    /// assert_eq!(x.concrete_shape()?, [2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn linsolve(
        &self,
        operator: &KrylovOperator,
        parameters: &[&TracedTensor],
        b: &TracedTensor,
    ) -> Result<(TracedTensor, TracedSolveInfo), Error> {
        self.linsolve_with(operator, parameters, b, &LinsolveOptions::default())
    }

    /// Solves `A(θ)·x = b`, starting from `x = 0`.
    ///
    /// Returns `x` and the convergence data.
    ///
    /// # Errors
    ///
    /// - [`Error::OperatorParameterCount`], [`Error::OperatorDType`] or
    ///   [`Error::OperatorRank`] when `b` (named `x`, whose space it is in) or
    ///   `parameters` do not fit the recording.
    /// - [`Error::Runtime`] as for [`eigsolve_with`](Self::eigsolve_with).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::{Cg, KrylovOperator, LinsolveOptions, TracedKrylovOps};
    /// use tenferro_runtime::{DType, TraceContext};
    ///
    /// let a = KrylovOperator::record(DType::F64, 1, &[1], |_, x, p| p[0].mul(x))?;
    /// let trace = TraceContext::new();
    /// let diagonal = trace.from_vec_col_major(vec![2], vec![2.0_f64, 4.0])?;
    /// let b = trace.from_vec_col_major(vec![2], vec![1.0_f64, 1.0])?;
    /// let options = LinsolveOptions::default().algorithm(Cg::new(50, 1e-10));
    /// let (x, _) = trace.linsolve_with(&a, &[&diagonal], &b, &options)?;
    /// assert_eq!(x.dtype(), DType::F64);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn linsolve_with(
        &self,
        operator: &KrylovOperator,
        parameters: &[&TracedTensor],
        b: &TracedTensor,
        options: &LinsolveOptions,
    ) -> Result<(TracedTensor, TracedSolveInfo), Error>;

    /// [`shifted_linsolve_with`](Self::shifted_linsolve_with) with the default
    /// options.
    ///
    /// # Errors
    ///
    /// Those of [`shifted_linsolve_with`](Self::shifted_linsolve_with).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::{KrylovOperator, TracedKrylovOps};
    /// use tenferro_runtime::{DType, TraceContext};
    ///
    /// let a = KrylovOperator::record(DType::F64, 1, &[1], |_, x, p| p[0].mul(x))?;
    /// let trace = TraceContext::new();
    /// let diagonal = trace.from_vec_col_major(vec![2], vec![2.0_f64, 4.0])?;
    /// let b = trace.from_vec_col_major(vec![2], vec![1.0_f64, 1.0])?;
    /// let a0 = trace.from_vec_col_major(vec![], vec![0.5_f64])?;
    /// let a1 = trace.from_vec_col_major(vec![], vec![-1.0_f64])?;
    /// let (x, _) = trace.shifted_linsolve(&a, &[&diagonal], &b, &a0, &a1)?;
    /// assert_eq!(x.concrete_shape()?, [2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn shifted_linsolve(
        &self,
        operator: &KrylovOperator,
        parameters: &[&TracedTensor],
        b: &TracedTensor,
        a0: &TracedTensor,
        a1: &TracedTensor,
    ) -> Result<(TracedTensor, TracedSolveInfo), Error> {
        let options = LinsolveOptions::default();
        self.shifted_linsolve_with(operator, parameters, b, a0, a1, &options)
    }

    /// Solves `(a₀ + a₁·A(θ))·x = b`, starting from `x = 0`. `a0` and `a1` are
    /// traced scalars of the operator's dtype; the shift costs no application
    /// of the operator. CG needs them real.
    ///
    /// Returns `x` and the convergence data.
    ///
    /// # Errors
    ///
    /// Those of [`linsolve_with`](Self::linsolve_with), and [`Error::Runtime`]
    /// when `a0` or `a1` is not a scalar of the operator's dtype.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::{Error, KrylovOperator, LinsolveOptions, TracedKrylovOps};
    /// use tenferro_runtime::{DType, TraceContext};
    ///
    /// let a = KrylovOperator::record(DType::F64, 1, &[1], |_, x, p| p[0].mul(x))?;
    /// let trace = TraceContext::new();
    /// let diagonal = trace.from_vec_col_major(vec![2], vec![2.0_f64, 4.0])?;
    /// let b = trace.from_vec_col_major(vec![2], vec![1.0_f64, 1.0])?;
    /// let one = trace.from_vec_col_major(vec![], vec![1.0_f64])?;
    /// let options = LinsolveOptions::default();
    /// trace.shifted_linsolve_with(&a, &[&diagonal], &b, &one, &one, &options)?;
    ///
    /// let err = trace.shifted_linsolve_with(&a, &[&diagonal], &b, &b, &one, &options);
    /// assert!(matches!(err, Err(Error::Runtime(_))));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn shifted_linsolve_with(
        &self,
        operator: &KrylovOperator,
        parameters: &[&TracedTensor],
        b: &TracedTensor,
        a0: &TracedTensor,
        a1: &TracedTensor,
        options: &LinsolveOptions,
    ) -> Result<(TracedTensor, TracedSolveInfo), Error>;
}

impl TracedKrylovOps for TraceContext {
    fn eigsolve_with(
        &self,
        operator: &KrylovOperator,
        parameters: &[&TracedTensor],
        x0: &TracedTensor,
        howmany: usize,
        which: Which,
        options: &EigsolveOptions,
    ) -> Result<(TracedTensor, TracedTensor, TracedSolveInfo), Error> {
        if howmany == 0 {
            return Err(Error::Solver(Box::new(krylov::Error::InvalidArgument(
                "howmany must be at least 1",
            ))));
        }
        let op = KrylovOp::Eigsolve(Eigsolve {
            parameters: parameters.len(),
            howmany,
            which,
            algorithm: options.algorithm,
            unconverged: options.unconverged,
        });
        let mut outputs = add(self, op, operator, parameters, &[x0])?.into_iter();
        let (values, vectors) = (next(&mut outputs)?, next(&mut outputs)?);
        Ok((values, vectors, info(&mut outputs)?))
    }

    fn linsolve_with(
        &self,
        operator: &KrylovOperator,
        parameters: &[&TracedTensor],
        b: &TracedTensor,
        options: &LinsolveOptions,
    ) -> Result<(TracedTensor, TracedSolveInfo), Error> {
        linsolve(self, operator, parameters, &[b], options)
    }

    fn shifted_linsolve_with(
        &self,
        operator: &KrylovOperator,
        parameters: &[&TracedTensor],
        b: &TracedTensor,
        a0: &TracedTensor,
        a1: &TracedTensor,
        options: &LinsolveOptions,
    ) -> Result<(TracedTensor, TracedSolveInfo), Error> {
        for (name, value) in [("a0", a0), ("a1", a1)] {
            if value.rank() != 0 || value.dtype() != operator.dtype() {
                return Err(Error::Runtime(tenferro_runtime::Error::invalid_argument(
                    "shifted_linsolve",
                    ErrorPhase::GraphBuild,
                    name,
                    format!(
                        "expected a {:?} scalar, got {:?} of rank {}",
                        operator.dtype(),
                        value.dtype(),
                        value.rank()
                    ),
                )));
            }
        }
        linsolve(self, operator, parameters, &[b, a0, a1], options)
    }
}

/// `leading` is `[b]` or `[b, a0, a1]`.
fn linsolve(
    trace: &TraceContext,
    operator: &KrylovOperator,
    parameters: &[&TracedTensor],
    leading: &[&TracedTensor],
    options: &LinsolveOptions,
) -> Result<(TracedTensor, TracedSolveInfo), Error> {
    let op = KrylovOp::Linsolve(Linsolve {
        parameters: parameters.len(),
        shifted: leading.len() > 1,
        relative: false,
        algorithm: options.algorithm,
        unconverged: options.unconverged,
    });
    let mut outputs = add(trace, op, operator, parameters, leading)?.into_iter();
    let x = next(&mut outputs)?;
    Ok((x, info(&mut outputs)?))
}

/// Adds `op` with the operands `leading`, then `parameters`; `leading[0]` is
/// in the space of `x`.
fn add(
    trace: &TraceContext,
    op: KrylovOp,
    operator: &KrylovOperator,
    parameters: &[&TracedTensor],
    leading: &[&TracedTensor],
) -> Result<Vec<TracedTensor>, Error> {
    let meta = |value: &TracedTensor| (value.dtype(), value.rank());
    let parameter_meta: Vec<_> = parameters.iter().map(|p| meta(p)).collect();
    operator.check_metadata(meta(leading[0]), &parameter_meta)?;

    let name = op.name();
    let operands: Vec<_> = leading
        .iter()
        .chain(parameters)
        .map(|value| value.trace_value())
        .collect();
    trace
        .add_extension_with_subprograms(Arc::new(op), &operands, &[operator.recorded()])
        .map_err(|source| {
            tenferro_runtime::Error::runtime_state_source(name, ErrorPhase::GraphBuild, source)
        })?
        .iter()
        .map(|&value| Ok(trace.derive_tensor(value)?))
        .collect()
}

fn info(outputs: &mut impl Iterator<Item = TracedTensor>) -> Result<TracedSolveInfo, Error> {
    Ok(TracedSolveInfo {
        residual_norm: next(outputs)?,
        converged: next(outputs)?,
        iterations: next(outputs)?,
        applications: next(outputs)?,
    })
}

/// The next output. The operation has as many as `KrylovOp::output_count`
/// says, so running out is a bug of this crate.
fn next(outputs: &mut impl Iterator<Item = TracedTensor>) -> Result<TracedTensor, Error> {
    outputs.next().ok_or_else(|| {
        Error::Runtime(tenferro_runtime::Error::Internal(
            "a Krylov operation has fewer outputs than declared".into(),
        ))
    })
}
