//! Running a krylov solve inside an extension operation.
//!
//! The operator is a sub-program of the operation, which only the operation's
//! [`ExtensionExecutionContext`] can run. That context is therefore krylov's
//! `Context` here, and [`SolveVec`] and [`SolveBasis`] are [`TensorVec`] and
//! [`TensorBasis`] for it. The solve uses the engine and the extension caches
//! of the command that runs the operation; it opens no session.

use std::marker::PhantomData;

use krylov::{Basis, LinearMap, MatRef, Vector, Workspace};
use num_complex::Complex64;
use tenferro_runtime::{ErrorPhase, ExecutionEngine, ExtensionExecutionContext};
use tenferro_tensor::{DType, Tensor, TensorRead, TensorScalar};

use crate::ops::{Eigsolve, KrylovOp, Linsolve, Phase, RequireConverged};
use crate::vector::{host_scalar, host_values};
use crate::{Error, KrylovScalar, LinearAlgorithm, TensorBasis, TensorVec, Unconverged};

/// The execution context of an operation that carries sub-programs.
type SolveContext<'a, 'e> = ExtensionExecutionContext<'a, dyn ExecutionEngine + 'e>;

type SolverError = krylov::Error<Error>;

/// [`TensorVec`] with [`SolveContext`] as its krylov context.
struct SolveVec<'a, 'e, S> {
    vec: TensorVec<S>,
    _context: PhantomData<fn(&mut SolveContext<'a, 'e>)>,
}

impl<S> SolveVec<'_, '_, S> {
    fn new(vec: TensorVec<S>) -> Self {
        Self {
            vec,
            _context: PhantomData,
        }
    }
}

impl<'a, 'e, S: KrylovScalar> Vector for SolveVec<'a, 'e, S> {
    type Scalar = S;
    type Error = Error;
    type Context = SolveContext<'a, 'e>;

    fn similar(&self, cx: &mut Self::Context) -> Result<Self, Error> {
        self.vec.similar_on(cx.backend_mut()).map(Self::new)
    }

    fn copy_from(&mut self, cx: &mut Self::Context, x: &Self) -> Result<(), Error> {
        self.vec.copy_from_on(cx.backend_mut(), &x.vec)
    }

    fn inner(&self, cx: &mut Self::Context, y: &Self) -> Result<S, Error> {
        self.vec.inner_on(cx.backend_mut(), &y.vec)
    }

    fn norm(&self, cx: &mut Self::Context) -> Result<f64, Error> {
        self.vec.norm_on(cx.backend_mut())
    }

    fn axpby(&mut self, cx: &mut Self::Context, a: S, x: &Self, b: S) -> Result<(), Error> {
        self.vec.axpby_on(cx.backend_mut(), a, &x.vec, b)
    }
}

/// [`TensorBasis`] for [`SolveVec`].
struct SolveBasis<S>(TensorBasis<S>);

impl<'a, 'e, S: KrylovScalar> Basis<SolveVec<'a, 'e, S>> for SolveBasis<S> {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn capacity(&self) -> usize {
        self.0.capacity()
    }

    fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }

    fn push(
        &mut self,
        cx: &mut SolveContext<'a, 'e>,
        v: &SolveVec<'a, 'e, S>,
        a: S,
    ) -> Result<(), Error> {
        self.0.push_on(cx.backend_mut(), &v.vec, a)
    }

    fn project(
        &self,
        cx: &mut SolveContext<'a, 'e>,
        x: &SolveVec<'a, 'e, S>,
        out: &mut [S],
    ) -> Result<(), Error> {
        self.0.project_on(cx.backend_mut(), &x.vec, out)
    }

    fn combine_into(
        &self,
        cx: &mut SolveContext<'a, 'e>,
        c: &[S],
        y: &mut SolveVec<'a, 'e, S>,
        a: S,
        b: S,
    ) -> Result<(), Error> {
        self.0
            .combine_into_on(cx.backend_mut(), c, &mut y.vec, a, b)
    }

    fn rotate(
        &mut self,
        cx: &mut SolveContext<'a, 'e>,
        q: MatRef<'_, S>,
        keep: usize,
    ) -> Result<(), Error> {
        self.0.rotate_on(cx.backend_mut(), q, keep)
    }

    fn inner_at(
        &self,
        cx: &mut SolveContext<'a, 'e>,
        i: usize,
        x: &SolveVec<'a, 'e, S>,
    ) -> Result<S, Error> {
        self.0.inner_at_on(cx.backend_mut(), i, &x.vec)
    }

    fn axpy_at(
        &self,
        cx: &mut SolveContext<'a, 'e>,
        i: usize,
        a: S,
        y: &mut SolveVec<'a, 'e, S>,
    ) -> Result<(), Error> {
        self.0.axpy_at_on(cx.backend_mut(), i, a, &mut y.vec)
    }
}

/// `x ↦ A(θ)·x` through sub-program 0. `operands` are its inputs after `x`:
/// the parameters, then the captures.
struct RecordedMap<'r> {
    operands: Vec<TensorRead<'r>>,
}

impl<'a, 'e, S: KrylovScalar> LinearMap<SolveVec<'a, 'e, S>> for RecordedMap<'_> {
    fn apply_into(
        &mut self,
        cx: &mut SolveContext<'a, 'e>,
        x: &SolveVec<'a, 'e, S>,
        y: &mut SolveVec<'a, 'e, S>,
    ) -> Result<(), Error> {
        let mut inputs = Vec::with_capacity(1 + self.operands.len());
        inputs.push(x.vec.read());
        inputs.extend(self.operands.iter().cloned());
        cx.run_subprogram_into(0, &inputs, [y.vec.write()])?;
        Ok(())
    }
}

/// The executor of the `tenferro-krylov` extension family.
pub(crate) fn execute(
    op: &KrylovOp,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, dyn ExecutionEngine + '_>,
) -> tenferro_runtime::Result<Vec<Tensor>> {
    // INVARIANT: the runtime passes the operands the operation was built with,
    // and `x` or `b` is the first of them; shape inference fixed its dtype.
    let result = match inputs[0].dtype() {
        DType::F64 => solve::<f64>(op, inputs, context),
        DType::C64 => solve::<Complex64>(op, inputs, context),
        actual => Err(Error::UnsupportedDType { actual }),
    };
    result.map_err(|error| match error {
        // tenferro's own errors keep their classification.
        Error::Runtime(error) => error,
        Error::Tensor(error) => error.into(),
        error => {
            tenferro_runtime::Error::runtime_state_source(op.name(), ErrorPhase::Execution, error)
        }
    })
}

fn solve<S: KrylovScalar>(
    op: &KrylovOp,
    inputs: &[TensorRead<'_>],
    cx: &mut SolveContext<'_, '_>,
) -> Result<Vec<Tensor>, Error> {
    // A sub-program takes compact inputs only: pack a strided operand once
    // here instead of once per application.
    let (own, operands) = inputs.split_at(op.leading_operands());
    let mut packed = Vec::with_capacity(operands.len());
    for operand in operands {
        packed.push(if operand.is_col_major_contiguous()? {
            None
        } else {
            Some(cx.backend_mut().to_contiguous_read(operand.clone())?)
        });
    }
    let mut map = RecordedMap {
        operands: operands
            .iter()
            .zip(&packed)
            .map(|(operand, packed)| match packed {
                Some(tensor) => TensorRead::from_tensor(tensor),
                None => operand.clone(),
            })
            .collect(),
    };
    let start = cx.backend_mut().to_contiguous_read(own[0].clone())?;
    let start = SolveVec::new(TensorVec::<S>::new(start)?);
    match op {
        KrylovOp::Eigsolve(op) => eigsolve(op, &mut map, &start, cx),
        KrylovOp::Linsolve(op) => {
            let (a0, a1) = if op.shifted {
                (scalar(&own[1], cx)?, scalar(&own[2], cx)?)
            } else {
                (S::zero(), S::one())
            };
            linsolve(op, &mut map, &start, a0, a1, cx)
        }
        KrylovOp::RequireConverged(op) => {
            require_converged(op, &own[1..], cx)?;
            Ok(vec![start.vec.into_tensor()])
        }
        KrylovOp::PhaseFree(_) => Ok(vec![start.vec.into_tensor()]),
        KrylovOp::RequirePhaseFree(op) => {
            require_phase_free(op, &start.vec, &own[1], cx)?;
            Ok(vec![start.vec.into_tensor()])
        }
    }
}

/// Fails unless the solve with these convergence data (residual norms,
/// converged, iterations) converged.
fn require_converged(
    op: &RequireConverged,
    info: &[TensorRead<'_>],
    cx: &mut SolveContext<'_, '_>,
) -> Result<(), Error> {
    // `count` made both counts from a `usize`.
    let count = |value: i64| usize::try_from(value).unwrap_or(usize::MAX);
    let converged = count(scalar(&info[1], cx)?);
    if converged >= op.requested {
        return Ok(());
    }
    let norms = cx.backend_mut().to_contiguous_read(info[0].clone())?;
    let norms: Vec<f64> = host_values(cx.backend_mut(), &norms)?;
    Err(Error::NotConverged {
        converged,
        requested: op.requested,
        residual_norm: norms.into_iter().fold(0.0, f64::max),
        tolerance: op.tol,
        iterations: count(scalar(&info[2], cx)?),
    })
}

/// How much of a cotangent, relative to its norm, may be the rounding error of
/// a component that cancels.
const PHASE_ROUNDING: f64 = 1e-8;

/// Fails if a cotangent `v̄ᵢ`, a column of `cotangent`, has a component along
/// the phase of `vᵢ`: `components` are the `⟨vᵢ, v̄ᵢ⟩`.
fn require_phase_free<S: KrylovScalar>(
    op: &Phase,
    cotangent: &TensorVec<S>,
    components: &TensorRead<'_>,
    cx: &mut SolveContext<'_, '_>,
) -> Result<(), Error> {
    let tolerance = op.tol + PHASE_ROUNDING * cotangent.norm_on(cx.backend_mut())?;
    let components = cx.backend_mut().to_contiguous_read(components.clone())?;
    let components: Vec<Complex64> = host_values(cx.backend_mut(), &components)?;
    for (index, component) in components.into_iter().enumerate() {
        let component = component.im.abs();
        if component > tolerance {
            return Err(Error::PhaseDependentCotangent {
                index,
                component,
                tolerance,
            });
        }
    }
    Ok(())
}

/// The value of a rank-0 operand.
fn scalar<S: TensorScalar>(
    operand: &TensorRead<'_>,
    cx: &mut SolveContext<'_, '_>,
) -> Result<S, Error> {
    let tensor = cx.backend_mut().to_contiguous_read(operand.clone())?;
    host_scalar(cx.backend_mut(), &tensor)
}

fn workspace<'a, 'e, S: KrylovScalar>(
    x: &SolveVec<'a, 'e, S>,
    capacity: usize,
    cx: &mut SolveContext<'a, 'e>,
) -> Result<Workspace<SolveVec<'a, 'e, S>, SolveBasis<S>>, Error> {
    let basis = TensorBasis::with_capacity_on(&x.vec, capacity, cx.backend_mut())?;
    Workspace::new(SolveBasis(basis), x, cx)
}

/// The number of elements, which bounds the dimension of any Krylov space. At
/// least 1: krylov rejects a Krylov dimension of 0, also for an empty tensor.
fn dimension<S: KrylovScalar>(x: &SolveVec<'_, '_, S>) -> usize {
    x.vec.shape().iter().product::<usize>().max(1)
}

fn eigsolve<'a, 'e, S: KrylovScalar>(
    op: &Eigsolve,
    map: &mut RecordedMap<'_>,
    x0: &SolveVec<'a, 'e, S>,
    cx: &mut SolveContext<'a, 'e>,
) -> Result<Vec<Tensor>, Error> {
    let settings = &op.algorithm;
    let krylovdim = settings.get_krylovdim().min(dimension(x0));
    let algorithm = krylov::Lanczos::new(krylovdim, settings.get_maxiter(), settings.get_tol())
        .orth(settings.get_orth())
        .eager(settings.get_eager());
    let mut workspace = workspace(x0, krylovdim, cx)?;
    let (mut values, vectors, info) = krylov::eigsolve(
        map,
        x0,
        op.howmany,
        op.which,
        &algorithm,
        &mut workspace,
        cx,
    )
    .map_err(solver_error)?;

    // krylov returns fewer pairs when the start vector spans a smaller
    // invariant subspace, and more when more have converged.
    if values.len() < op.howmany {
        return Err(Error::TooFewEigenpairs {
            requested: op.howmany,
            found: values.len(),
        });
    }
    let mut norms = info.normres;
    norms.truncate(op.howmany);
    values.truncate(op.howmany);
    let converged = info.converged.min(op.howmany);
    if converged < op.howmany && op.unconverged == Unconverged::Error {
        return Err(Error::NotConverged {
            converged,
            requested: op.howmany,
            residual_norm: norms.iter().copied().fold(0.0, f64::max),
            tolerance: settings.get_tol(),
            iterations: info.numiter,
        });
    }

    let mut stacked = TensorBasis::with_capacity_on(&x0.vec, op.howmany, cx.backend_mut())?;
    for vector in vectors.iter().take(op.howmany) {
        stacked.push_on(cx.backend_mut(), &vector.vec, S::one())?;
    }
    Ok(vec![
        Tensor::from_vec_col_major(vec![op.howmany], values)?,
        stacked.into_storage(),
        Tensor::from_vec_col_major(vec![op.howmany], norms)?,
        count(converged)?,
        count(info.numiter)?,
        count(info.numops)?,
    ])
}

fn linsolve<'a, 'e, S: KrylovScalar>(
    op: &Linsolve,
    map: &mut RecordedMap<'_>,
    b: &SolveVec<'a, 'e, S>,
    a0: S,
    a1: S,
    cx: &mut SolveContext<'a, 'e>,
) -> Result<Vec<Tensor>, Error> {
    let x0 = b.similar(cx)?;
    let solved = match &op.algorithm {
        LinearAlgorithm::Cg(algorithm) => {
            let mut workspace = workspace(b, 0, cx)?;
            krylov::linsolve(map, b, &x0, algorithm, a0, a1, &mut workspace, cx)
        }
        LinearAlgorithm::Gmres(settings) => {
            let krylovdim = settings.get_krylovdim().min(dimension(b));
            let algorithm =
                krylov::Gmres::new(krylovdim, settings.get_maxiter(), settings.get_tol())
                    .orth(settings.get_orth())
                    .restart_residual(settings.get_restart_residual());
            let mut workspace = workspace(b, krylovdim, cx)?;
            krylov::linsolve(map, b, &x0, &algorithm, a0, a1, &mut workspace, cx)
        }
    };
    let (x, info) = solved.map_err(solver_error)?;
    if info.converged == 0 && op.unconverged == Unconverged::Error {
        return Err(Error::NotConverged {
            converged: 0,
            requested: 1,
            residual_norm: info.normres,
            tolerance: op.algorithm.tol(),
            iterations: info.numiter,
        });
    }
    Ok(vec![
        x.vec.into_tensor(),
        Tensor::from_vec_col_major(vec![], vec![info.normres])?,
        count(info.converged)?,
        count(info.numiter)?,
        count(info.numops)?,
    ])
}

/// A count as a rank-0 `I64` tensor.
fn count(value: usize) -> Result<Tensor, Error> {
    let value = i64::try_from(value).unwrap_or(i64::MAX);
    Ok(Tensor::from_vec_col_major(vec![], vec![value])?)
}

/// Unwraps a failed tensor operation; everything else is krylov's own error.
fn solver_error(error: SolverError) -> Error {
    match error {
        krylov::Error::Vector(error) => error,
        error => Error::Solver(Box::new(error)),
    }
}
