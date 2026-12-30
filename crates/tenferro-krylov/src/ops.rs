//! The extension operations `Eigsolve` and `Linsolve`, and the checks in their
//! derivatives: payload, identity and shape
//! inference. `crate::execute` runs them; `crate::traced` builds the solves,
//! `crate::ad` their derivatives.

use std::any::Any;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use krylov::{Lanczos, Orth, RestartResidual, Which};
use tenferro_runtime::extension::{
    define_extension_runtime, ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionOp,
    ExtensionShapeContext,
};
use tenferro_runtime::SymDim;
use tenferro_tensor::DType;

use crate::{LinearAlgorithm, Unconverged};

/// Stable identifier of the extension family of this crate.
///
/// # Examples
///
/// ```
/// assert_eq!(tenferro_krylov::KRYLOV_EXTENSION_FAMILY_ID, "tenferro-krylov.solve.v1");
/// ```
pub const KRYLOV_EXTENSION_FAMILY_ID: &str = "tenferro-krylov.solve.v1";

/// One solve, or a check in the derivative of one. The operands of a solve are the leading
/// ones, then the parameters `θ`; the captures of the operator follow.
/// Sub-program 0 is `(x, θ) ↦ A(θ)·x`.
#[derive(Clone, Debug)]
pub(crate) enum KrylovOp {
    Eigsolve(Eigsolve),
    Linsolve(Linsolve),
    // The autodiff rules alone emit the operations below.
    #[cfg_attr(not(feature = "autodiff"), allow(dead_code))]
    RequireConverged(RequireConverged),
    #[cfg_attr(not(feature = "autodiff"), allow(dead_code))]
    PhaseFree(Phase),
    #[cfg_attr(not(feature = "autodiff"), allow(dead_code))]
    RequirePhaseFree(Phase),
}

/// `(x0, θ...) ↦ (values, vectors, residual norms, converged, iterations,
/// applications)`.
#[derive(Clone, Debug)]
pub(crate) struct Eigsolve {
    pub(crate) parameters: usize,
    pub(crate) howmany: usize,
    pub(crate) which: Which,
    pub(crate) algorithm: Lanczos,
    pub(crate) unconverged: Unconverged,
}

/// `(b, θ...)` or, shifted, `(b, a0, a1, θ...)` `↦ (x, residual norm,
/// converged, iterations, applications)`.
#[derive(Clone, Debug)]
pub(crate) struct Linsolve {
    pub(crate) parameters: usize,
    pub(crate) shifted: bool,
    /// The algorithm's numeric `tol` bounds the residual norm divided by the
    /// norm of the solution, with an additional `1e-6` bound relative to the
    /// right-hand side. This makes the solve homogeneous in `b`. Derivative
    /// solves set this; the original traced `linsolve` uses the absolute
    /// residual bound.
    pub(crate) relative: bool,
    pub(crate) algorithm: LinearAlgorithm,
    pub(crate) unconverged: Unconverged,
}

impl Linsolve {
    /// Number of operands before the parameters.
    pub(crate) fn leading_operands(&self) -> usize {
        if self.shifted {
            3
        } else {
            1
        }
    }
}

/// `(y, residual norms, converged, iterations) ↦ y`, or
/// [`Error::NotConverged`](crate::Error::NotConverged) when the solve with
/// this convergence data did not converge. Linear in `y`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RequireConverged {
    /// The number of results that must have converged.
    pub(crate) requested: usize,
    /// The absolute tolerance of the solve, for the error.
    pub(crate) tol: f64,
}

impl RequireConverged {
    pub(crate) const INPUTS: usize = 4;
}

impl From<&Linsolve> for RequireConverged {
    fn from(op: &Linsolve) -> Self {
        Self {
            requested: 1,
            tol: op.algorithm.tol(),
        }
    }
}

impl From<&Eigsolve> for RequireConverged {
    fn from(op: &Eigsolve) -> Self {
        Self {
            requested: op.howmany,
            tol: op.algorithm.get_tol(),
        }
    }
}

/// The payload of two operations that return their first operand.
///
/// `PhaseFree` is `(V̇, V) ↦ V̇` on the tangent of complex eigenvectors. Its
/// transpose emits `RequirePhaseFree`, `(V̄, c, n) ↦ V̄` with `cᵢ = ⟨vᵢ, v̄ᵢ⟩`
/// and `nᵢ = ⟨v̄ᵢ, v̄ᵢ⟩`, which is [`Error::PhaseDependentCotangent`](crate::Error::PhaseDependentCotangent)
/// when an `Im cᵢ` is not negligible relative to `‖v̄ᵢ‖`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Phase {
    /// The absolute tolerance of the eigensolve.
    pub(crate) tol: f64,
}

impl KrylovOp {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Eigsolve(_) | Self::PhaseFree(_) | Self::RequirePhaseFree(_) => "eigsolve",
            Self::Linsolve(_) => "linsolve",
            Self::RequireConverged(_) => "derivative of a Krylov solve",
        }
    }

    fn parameters(&self) -> usize {
        match self {
            Self::Eigsolve(op) => op.parameters,
            Self::Linsolve(op) => op.parameters,
            Self::RequireConverged(_) | Self::PhaseFree(_) | Self::RequirePhaseFree(_) => 0,
        }
    }

    /// Number of operands before the parameters.
    pub(crate) fn leading_operands(&self) -> usize {
        match self {
            Self::Eigsolve(_) => 1,
            Self::Linsolve(op) => op.leading_operands(),
            Self::RequireConverged(_) => RequireConverged::INPUTS,
            Self::PhaseFree(_) => 2,
            Self::RequirePhaseFree(_) => 3,
        }
    }

    /// Everything that identifies the operation, as hashable data: tolerances
    /// by their bits, krylov's enums (which have no `Hash`) by a number.
    fn identity(&self) -> [u64; 11] {
        let orth = |orth: Orth| match orth {
            Orth::Cgs2 => 0,
            Orth::Mgs2 => 1,
        };
        match self {
            Self::Eigsolve(op) => [
                0,
                op.parameters as u64,
                op.unconverged as u64,
                op.howmany as u64,
                which_code(op.which),
                op.algorithm.get_krylovdim() as u64,
                op.algorithm.get_maxiter() as u64,
                op.algorithm.get_tol().to_bits(),
                orth(op.algorithm.get_orth()),
                u64::from(op.algorithm.get_eager()),
                0,
            ],
            Self::Linsolve(op) => {
                let head = [
                    1,
                    op.parameters as u64,
                    op.unconverged as u64,
                    u64::from(op.shifted),
                ];
                let tail = match op.algorithm {
                    LinearAlgorithm::Cg(cg) => [
                        0,
                        0,
                        cg.get_maxiter() as u64,
                        cg.get_tol().to_bits(),
                        0,
                        0,
                        0,
                    ],
                    LinearAlgorithm::Gmres(gmres) => [
                        1,
                        gmres.get_krylovdim() as u64,
                        gmres.get_maxiter() as u64,
                        gmres.get_tol().to_bits(),
                        orth(gmres.get_orth()),
                        match gmres.get_restart_residual() {
                            RestartResidual::Recomputed => 0,
                            RestartResidual::Recurrence => 1,
                        },
                        0,
                    ],
                };
                let mut identity = [0; 11];
                identity[..4].copy_from_slice(&head);
                identity[4..].copy_from_slice(&tail);
                identity[10] = u64::from(op.relative);
                identity
            }
            Self::RequireConverged(op) => {
                let requested = op.requested as u64;
                [2, op.tol.to_bits(), requested, 0, 0, 0, 0, 0, 0, 0, 0]
            }
            Self::PhaseFree(op) => [3, op.tol.to_bits(), 0, 0, 0, 0, 0, 0, 0, 0, 0],
            Self::RequirePhaseFree(op) => [4, op.tol.to_bits(), 0, 0, 0, 0, 0, 0, 0, 0, 0],
        }
    }
}

fn which_code(which: Which) -> u64 {
    match which {
        Which::LargestMagnitude => 0,
        Which::LargestReal => 1,
        Which::SmallestReal => 2,
        Which::LargestImag => 3,
        Which::SmallestImag => 4,
        // INVARIANT: krylov is pinned to one exact version, whose variants are the five above.
        _ => u64::MAX,
    }
}

impl ExtensionOp for KrylovOp {
    fn family_id(&self) -> &'static str {
        KRYLOV_EXTENSION_FAMILY_ID
    }

    fn payload_hash(&self, mut state: &mut dyn Hasher) {
        self.identity().hash(&mut state);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| other.identity() == self.identity())
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        self.leading_operands() + self.parameters()
    }

    fn output_count(&self) -> usize {
        match self {
            Self::Eigsolve(_) => 6,
            Self::Linsolve(_) => 5,
            Self::RequireConverged(_) | Self::PhaseFree(_) | Self::RequirePhaseFree(_) => 1,
        }
    }

    fn subprogram_count(&self) -> usize {
        match self {
            Self::Eigsolve(_) | Self::Linsolve(_) => 1,
            Self::RequireConverged(_) | Self::PhaseFree(_) | Self::RequirePhaseFree(_) => 0,
        }
    }

    fn infer_subprogram_inputs(
        &self,
        _index: usize,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        std::iter::once(0)
            .chain(self.leading_operands()..self.input_count())
            .map(|input| Ok((ctx.input_dtype(input)?, ctx.input_shape(input)?.to_vec())))
            .collect()
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        let dtype = ctx.input_dtype(0)?;
        let shape = ctx.input_shape(0)?.to_vec();
        // `KrylovOperator::record` checked the dtype and the rank of `A(θ)·x`;
        // its extents become guards.
        if self.subprogram_count() > 0 {
            let image: Vec<SymDim> = ctx
                .subprogram_outputs(0)?
                .iter()
                .flat_map(|(_, shape)| shape.iter().cloned())
                .collect();
            for (extent, expected) in image.into_iter().zip(&shape) {
                ctx.require_equal(extent, expected.clone())?;
            }
        }

        let count = || (DType::I64, vec![]);
        Ok(match self {
            Self::Eigsolve(op) => {
                let howmany = SymDim::from(op.howmany);
                let mut vectors = shape;
                vectors.push(howmany.clone());
                vec![
                    (DType::F64, vec![howmany.clone()]),
                    (dtype, vectors),
                    (DType::F64, vec![howmany]),
                    count(),
                    count(),
                    count(),
                ]
            }
            Self::RequireConverged(_) | Self::PhaseFree(_) | Self::RequirePhaseFree(_) => {
                vec![(dtype, shape)]
            }
            Self::Linsolve(_) => vec![
                (dtype, shape),
                (DType::F64, vec![]),
                count(),
                count(),
                count(),
            ],
        })
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }
}

define_extension_runtime!(
    runtime = KrylovRuntime,
    family_id = KRYLOV_EXTENSION_FAMILY_ID,
    op_type = KrylovOp,
    execute_with_subprograms = crate::execute::execute,
);

#[cfg(test)]
mod tests {
    use super::*;
    use krylov::{Cg, Gmres};

    fn eigsolve(howmany: usize, which: Which, algorithm: Lanczos) -> KrylovOp {
        KrylovOp::Eigsolve(Eigsolve {
            parameters: 1,
            howmany,
            which,
            algorithm,
            unconverged: Unconverged::Error,
        })
    }

    fn linsolve(shifted: bool, algorithm: LinearAlgorithm) -> KrylovOp {
        KrylovOp::Linsolve(Linsolve {
            parameters: 1,
            shifted,
            relative: false,
            algorithm,
            unconverged: Unconverged::Error,
        })
    }

    /// A plan is cached by this identity, so two solves that differ in any
    /// setting must differ in it.
    #[test]
    fn every_setting_is_part_of_the_identity() {
        let lanczos = Lanczos::new(20, 100, 1e-10);
        let gmres = Gmres::new(20, 100, 1e-10);
        let mut unconverged = eigsolve(2, Which::SmallestReal, lanczos);
        if let KrylovOp::Eigsolve(op) = &mut unconverged {
            op.unconverged = Unconverged::Return;
        }
        let mut parameters = eigsolve(2, Which::SmallestReal, lanczos);
        if let KrylovOp::Eigsolve(op) = &mut parameters {
            op.parameters = 2;
        }
        let linsolve_with = |parameters, unconverged| {
            KrylovOp::Linsolve(Linsolve {
                parameters,
                shifted: false,
                relative: false,
                algorithm: gmres.into(),
                unconverged,
            })
        };
        let mut relative = linsolve(false, gmres.into());
        if let KrylovOp::Linsolve(op) = &mut relative {
            op.relative = true;
        }
        let require_converged =
            |requested, tol| KrylovOp::RequireConverged(RequireConverged { requested, tol });
        let ops = [
            eigsolve(2, Which::SmallestReal, lanczos),
            unconverged,
            parameters,
            eigsolve(3, Which::SmallestReal, lanczos),
            eigsolve(2, Which::LargestReal, lanczos),
            eigsolve(2, Which::LargestMagnitude, lanczos),
            eigsolve(2, Which::SmallestReal, Lanczos::new(21, 100, 1e-10)),
            eigsolve(2, Which::SmallestReal, Lanczos::new(20, 101, 1e-10)),
            eigsolve(2, Which::SmallestReal, Lanczos::new(20, 100, 1e-11)),
            eigsolve(2, Which::SmallestReal, lanczos.orth(Orth::Mgs2)),
            eigsolve(2, Which::SmallestReal, lanczos.eager(true)),
            linsolve(false, gmres.into()),
            linsolve(true, gmres.into()),
            relative,
            linsolve_with(2, Unconverged::Error),
            linsolve_with(1, Unconverged::Return),
            linsolve(false, Gmres::new(21, 100, 1e-10).into()),
            linsolve(false, Gmres::new(20, 101, 1e-10).into()),
            linsolve(false, Gmres::new(20, 100, 1e-11).into()),
            linsolve(false, gmres.orth(Orth::Mgs2).into()),
            linsolve(
                false,
                gmres.restart_residual(RestartResidual::Recurrence).into(),
            ),
            linsolve(false, Cg::new(100, 1e-10).into()),
            linsolve(false, Cg::new(101, 1e-10).into()),
            linsolve(false, Cg::new(100, 1e-11).into()),
            require_converged(1, 1e-10),
            require_converged(1, 1e-11),
            require_converged(2, 1e-10),
            KrylovOp::PhaseFree(Phase { tol: 1e-10 }),
            KrylovOp::PhaseFree(Phase { tol: 1e-11 }),
            KrylovOp::RequirePhaseFree(Phase { tol: 1e-10 }),
            KrylovOp::RequirePhaseFree(Phase { tol: 1e-11 }),
        ];
        for (i, a) in ops.iter().enumerate() {
            for (j, b) in ops.iter().enumerate() {
                assert_eq!(a.payload_eq(b), i == j, "{a:?} / {b:?}");
            }
        }
    }
}
