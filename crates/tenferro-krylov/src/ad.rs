//! Autodiff rules of the solves, by implicit differentiation at the solution.
//!
//! They emit solves, applications of the operator and of its derivative
//! programs, and ordinary tenferro operations; nothing is differentiated
//! through the iterations, and every emitted operation has a rule itself. The
//! formulas are those of tenferro-sci-rs#3, section 3, after the ChainRules
//! rules of KrylovKit.jl (no code is ported). The use of the sub-program
//! follows the solve fixture of tenferro-rs#3456
//! (`crates/tenferro-ad/tests/integration/subprogram_ad.rs`, `650937ca`). With
//! `M = a₀ + a₁·A(θ)` and `M·x = b`:
//!
//! - JVP: `M·ẋ = ḃ − ȧ₀·x − ȧ₁·A·x − a₁·(Ȧ·x)`;
//! - VJP: `Mᴴ·λ = x̄` with `Mᴴ = conj(a₀) + conj(a₁)·Aᴴ`, then `b̄ = λ`,
//!   `ā₀ = −⟨x, λ⟩`, `ā₁ = −⟨A·x, λ⟩` and `θ̄` is the VJP of `A(θ)·x` in `θ` at
//!   the cotangent `−conj(a₁)·λ`.
//!
//! For the Hermitian eigensolve `A(θ)·V = V·diag(ε)`, with `S = Ȧ·V`,
//! `M = Vᴴ·S` and `P = 1 − V·Vᴴ`:
//!
//! - `ε̇ᵢ = Re Mᵢᵢ`;
//! - `V̇ = V·(F∘M) + P·W`, where `Fᵢⱼ = Δ/(Δ² + η²)` with `Δ = εⱼ − εᵢ`, and
//!   `Fᵢᵢ = 0`, is the pair weight of tenferro-linalg's `eigh`, and
//!   `(P·(A − εᵢ)·P + V·Vᴴ)·wᵢ = −P·sᵢ`; the term `V·Vᴴ` keeps the operator
//!   regular and does not change `wᵢ`.
//!
//! The VJP is the transpose of this linear map from `θ̇` to `(ε̇, V̇)`, built as
//! a program and differentiated with the rules of its operations.

use std::sync::Arc;

use krylov::Gmres;
use tenferro_ad::semantic_extension::{
    AdValue, ResidualSpec, SemanticAdError, SemanticAdRuleRole, SemanticExtensionRegistryError,
    SemanticExtensionRuleSet, SemanticLinearTransposeRequest, SemanticLinearTransposeRule,
    SemanticLinearizeRequest, SemanticLinearizeResult, SemanticLinearizeRule, SubprogramAd,
};
use tenferro_ad::semantic_transform::{SemanticAdProgram, SemanticAdTransformError};
use tenferro_runtime::extension::ExtensionOp;
use tenferro_runtime::program::{
    CoreSemanticOp, ProgramInputSpec, ProgramValue, SemanticProgramBuilder, Subprogram,
};
use tenferro_runtime::DimExpr;
use tenferro_tensor::{DType, DotGeneralConfig, PadConfig};

use crate::ops::{Eigsolve, KrylovOp, Linsolve, Phase, RequireConverged};
use crate::{Unconverged, KRYLOV_EXTENSION_FAMILY_ID};

/// The autodiff rules of the traced solves, for the
/// [`AdContext`](tenferro_ad::AdContext) that differentiates a program with
/// them. An operator that contains extension operations needs their rules too.
///
/// [`linsolve`](crate::TracedKrylovOps::linsolve) and
/// [`shifted_linsolve`](crate::TracedKrylovOps::shifted_linsolve) are
/// differentiable in the right-hand side, the parameters, the shift
/// coefficients and the operator's captures, forward, reverse and to higher
/// order. Each first-order derivative, forward or reverse, needs one more
/// solve with the same algorithm and limits as the original one. The original
/// solve uses the algorithm's absolute residual tolerance. A derivative solve
/// instead interprets the same numeric tolerance as an operator-scale bound,
/// `tol·‖x‖`, and also requires `1e-6·‖rhs‖`. This makes its result scale with
/// a tangent or cotangent seed. A derivative solve fails when it does not
/// converge.
///
/// The rules differentiate the exact solution. If
/// [`Unconverged::Return`] let a solve return an iterate that has not
/// converged, running its derivative fails with
/// [`Error::NotConverged`](crate::Error::NotConverged).
///
/// The convergence data ([`TracedSolveInfo`](crate::TracedSolveInfo)) has no
/// derivative: it counts as constant.
///
/// # Eigensolve
///
/// [`eigsolve`](crate::TracedKrylovOps::eigsolve) is differentiable in the
/// parameters and the operator's captures; the start vector counts as
/// constant. The parameters and captures must keep the operator Hermitian.
///
/// - Among the requested eigenpairs the derivative agrees with that of
///   tenferro-linalg's `eigh`, with its regularization
///   `Δ/(Δ² + η²)`, `η = 1e-12`, of the inverse gaps `Δ`. As there,
///   derivatives of the eigenvectors of equal eigenvalues are meaningless.
/// - The other eigenvectors enter through one linear solve per eigenpair, by
///   GMRES with the Krylov dimension and iteration limit of the eigensolve.
///   Its residual norm must reach the tolerance of the eigensolve times the
///   norm of the solution, and `1e-6` times that of the right-hand side, so
///   the accuracy does not depend on the scale of a tangent or cotangent. A
///   derivative of the eigenvalues alone needs no solve.
/// - If this solve does not converge, the derivative fails with
///   [`Error::NotConverged`](crate::Error::NotConverged). An eigenvalue that
///   was not requested and equals a requested one can cause this, but the
///   error only says that the solve failed: equal eigenvalues are not
///   detected.
/// - The phase of a complex eigenvector is arbitrary. The reverse derivative
///   of a loss that depends on it fails with
///   [`Error::PhaseDependentCotangent`](crate::Error::PhaseDependentCotangent).
///
/// # Errors
///
/// Returns [`SemanticExtensionRegistryError`] if a rule cannot be registered.
///
/// # Examples
///
/// The gradient of `Σ x` for `θ ∘ x = b` is `1/θ` in `b` and `−b/θ²` in `θ`:
///
/// ```
/// use tenferro_ad::AdContext;
/// use tenferro_cpu::CpuEngine;
/// use tenferro_krylov::{KrylovOperator, TracedKrylovOps};
/// use tenferro_runtime::{DType, ExecutionEngine, GraphCompiler, Runtime, TraceContext};
///
/// let a = KrylovOperator::record(DType::F64, 1, &[1], |_, x, p| p[0].mul(x))?;
/// let trace = TraceContext::new();
/// let theta = trace.from_vec_col_major(vec![2], vec![2.0_f64, 4.0])?;
/// let b = trace.from_vec_col_major(vec![2], vec![6.0_f64, 8.0])?;
/// let (x, _) = trace.linsolve(&a, &[&theta], &b)?;
/// let loss = x.reduce_sum(None)?;
///
/// let ad = AdContext::builder()
///     .with_semantic_extension_rules(tenferro_krylov::semantic_ad_rules()?)?
///     .build()?;
/// let (in_b, in_theta) = (ad.grad(&loss, &b)?, ad.grad(&loss, &theta)?);
/// let program = GraphCompiler::new().compile(&[&in_b, &in_theta], &[])?;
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
/// for (output, expected) in outputs.iter().zip([[0.5, 0.25], [-1.5, -0.5]]) {
///     let read = output.read();
///     for (value, expected) in read.as_slice::<f64>()?.iter().zip(expected) {
///         assert!((value - expected).abs() < 1e-12);
///     }
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn semantic_ad_rules() -> Result<SemanticExtensionRuleSet, SemanticExtensionRegistryError> {
    SemanticExtensionRuleSet::new()
        .with_linearize(Arc::new(KrylovAdRule))?
        .with_linear_transpose(Arc::new(KrylovAdRule))
}

#[derive(Debug)]
struct KrylovAdRule;

fn payload(op: &dyn ExtensionOp, role: SemanticAdRuleRole) -> Result<&KrylovOp, SemanticAdError> {
    op.as_any()
        .downcast_ref()
        .ok_or_else(|| unsupported(role, "incompatible payload"))
}

fn unsupported(role: SemanticAdRuleRole, message: &str) -> SemanticAdError {
    SemanticAdError::Unsupported {
        family_id: KRYLOV_EXTENSION_FAMILY_ID,
        role,
        message: message.into(),
    }
}

/// Keeps an error of a nested extension rule, and wraps the others.
fn failed(role: SemanticAdRuleRole) -> impl Fn(SemanticAdTransformError) -> SemanticAdError {
    move |source| match source {
        SemanticAdTransformError::Extension(source) => source,
        source => SemanticAdError::Rule {
            family_id: KRYLOV_EXTENSION_FAMILY_ID,
            role,
            source: Box::new(source),
        },
    }
}

impl SemanticLinearizeRule for KrylovAdRule {
    fn family_id(&self) -> &'static str {
        KRYLOV_EXTENSION_FAMILY_ID
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let role = SemanticAdRuleRole::Linearize;
        let op = payload(request.op(), role)?;
        let mut tangents = vec![AdValue::Absent; op.output_count()];
        let active = request.tangent_inputs().iter().any(|t| t.value().is_some());
        // The convergence data has no derivative.
        if active && request.active_outputs().contains(&true) {
            match (op, request.tangent_inputs()[0]) {
                (KrylovOp::Eigsolve(op), _) => {
                    let map = EigenTangents {
                        op,
                        ad: request.subprogram_ad(),
                        operator: &request.subprograms()[0],
                        outputs: request.primal_outputs(),
                        operands: &request.primal_inputs()[1..],
                    };
                    let wanted = [request.active_outputs()[0], request.active_outputs()[1]];
                    let result = map
                        .emit(builder, &request.tangent_inputs()[1..], wanted)
                        .map_err(failed(role))?;
                    tangents[..2].copy_from_slice(&result);
                }
                (KrylovOp::Linsolve(op), _) => {
                    tangents[0] = linsolve_tangent(op, request, builder)?;
                }
                // The checks return their first operand.
                (_, AdValue::Absent) => {}
                (KrylovOp::RequireConverged(op), AdValue::Value(tangent)) => {
                    let info = &request.primal_inputs()[1..];
                    let checked = require_converged(builder, *op, tangent, info)?;
                    tangents[0] = AdValue::Value(checked);
                }
                (KrylovOp::PhaseFree(_), AdValue::Value(tangent)) => {
                    let operands = [tangent, request.primal_inputs()[1]];
                    let marked = builder.add_extension(request.op().clone_arc(), &operands)?[0];
                    tangents[0] = AdValue::Value(marked);
                }
                // The condition holds for the cotangent, not for its derivative.
                (KrylovOp::RequirePhaseFree(_), tangent) => tangents[0] = tangent,
            }
        }
        Ok(SemanticLinearizeResult::new(tangents, []))
    }
}

impl SemanticLinearTransposeRule for KrylovAdRule {
    fn family_id(&self) -> &'static str {
        KRYLOV_EXTENSION_FAMILY_ID
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_inputs().with_all_outputs()
    }

    fn residual_mask_for_op(&self, op: &dyn ExtensionOp) -> ResidualSpec {
        match op.as_any().downcast_ref() {
            Some(KrylovOp::Linsolve(op)) if op.unconverged == Unconverged::Error => {
                ResidualSpec::all_inputs().with_output(0)
            }
            Some(
                KrylovOp::RequireConverged(_)
                | KrylovOp::PhaseFree(_)
                | KrylovOp::RequirePhaseFree(_),
            ) => ResidualSpec::all_inputs(),
            _ => self.residual_mask(),
        }
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let role = SemanticAdRuleRole::LinearTranspose;
        let mut result = vec![AdValue::Absent; request.active_inputs().len()];
        let op = payload(request.op(), role)?;
        if let KrylovOp::Eigsolve(op) = op {
            eigsolve_cotangents(op, &request, builder, &mut result).map_err(failed(role))?;
            return Ok(result.into());
        }
        // Only output 0 of the others has a derivative.
        let AdValue::Value(cotangent) = request.cotangent_outputs()[0] else {
            return Ok(result.into());
        };
        if let KrylovOp::Linsolve(op) = op {
            linsolve_cotangents(op, cotangent, &request, builder, &mut result)?;
            return Ok(result.into());
        }
        // The checks return their first operand and are constant in the others.
        if request.active_inputs()[0] {
            let checked = match op {
                KrylovOp::RequireConverged(op) => {
                    let info = (1..RequireConverged::INPUTS)
                        .map(|input| request.primal_input_value(input))
                        .collect::<Result<Vec<_>, _>>()?;
                    require_converged(builder, *op, cotangent, &info)?
                }
                KrylovOp::PhaseFree(phase) => {
                    let vectors = request.primal_input_value(1)?;
                    require_phase_free(builder, *phase, cotangent, vectors)?
                }
                _ => cotangent,
            };
            result[0] = AdValue::Value(checked);
        }
        Ok(result.into())
    }
}

/// `ẋ`, the solution of `M·ẋ = ḃ − ȧ₀·x − ȧ₁·A·x − a₁·(Ȧ·x)`.
fn linsolve_tangent(
    op: &Linsolve,
    request: SemanticLinearizeRequest<'_>,
    builder: &mut SemanticProgramBuilder,
) -> Result<AdValue, SemanticAdError> {
    let role = SemanticAdRuleRole::Linearize;
    let operator = &request.subprograms()[0];
    let x = request.primal_outputs()[0];
    let (shift, operator_operands) =
        request.primal_inputs()[1..].split_at(op.leading_operands() - 1);
    let (shift_tangents, operator_tangents) = request.tangent_inputs()[1..].split_at(shift.len());
    let mut operator_inputs = vec![x];
    operator_inputs.extend_from_slice(operator_operands);

    let mut right_hand_side = request.tangent_inputs()[0].value();
    if op.shifted {
        if let AdValue::Value(tangent) = shift_tangents[0] {
            let term = scale(builder, tangent, x)?;
            right_hand_side = Some(subtract(builder, right_hand_side, term)?);
        }
        if let AdValue::Value(tangent) = shift_tangents[1] {
            let image = builder.inline(operator, &operator_inputs)?[0];
            let term = scale(builder, tangent, image)?;
            right_hand_side = Some(subtract(builder, right_hand_side, term)?);
        }
    }
    let seeds: Vec<_> = operator_tangents.iter().filter_map(|t| t.value()).collect();
    if !seeds.is_empty() {
        let mut active = vec![false];
        active.extend(operator_tangents.iter().map(|t| t.value().is_some()));
        let jvp = request
            .subprogram_ad()
            .jvp(operator, &active)
            .map_err(failed(role))?;
        let image =
            apply_derivative(builder, jvp, &operator_inputs, &seeds).map_err(failed(role))?;
        // Absent when `A(θ)·x` does not depend on these operands.
        if let AdValue::Value(mut term) = image[0] {
            if op.shifted {
                term = scale(builder, shift[1], term)?;
            }
            right_hand_side = Some(subtract(builder, right_hand_side, term)?);
        }
    }
    let Some(mut right_hand_side) = right_hand_side else {
        return Ok(AdValue::Absent);
    };

    if op.unconverged == Unconverged::Return {
        let info = &request.primal_outputs()[1..RequireConverged::INPUTS];
        right_hand_side = require_converged(builder, op.into(), right_hand_side, info)?;
    }
    let mut operands = vec![right_hand_side];
    operands.extend_from_slice(&request.primal_inputs()[1..]);
    let tangent = solve(builder, op, op.parameters, &operands, operator)?;
    Ok(AdValue::Value(tangent))
}

/// Writes the cotangents of the active operands into `result`.
fn linsolve_cotangents(
    op: &Linsolve,
    cotangent: ProgramValue,
    request: &SemanticLinearTransposeRequest<'_>,
    builder: &mut SemanticProgramBuilder,
    result: &mut [AdValue],
) -> Result<(), SemanticAdError> {
    let role = SemanticAdRuleRole::LinearTranspose;
    let ad = request.subprogram_ad();
    let active = request.active_inputs();
    let operator = &request.subprograms()[0];
    let leading = op.leading_operands();
    let operator_operands = (leading..active.len())
        .map(|input| request.primal_input_value(input))
        .collect::<Result<Vec<_>, _>>()?;

    // Mᴴ·λ = x̄.
    let mut right_hand_side = cotangent;
    if op.unconverged == Unconverged::Return {
        let info = (1..RequireConverged::INPUTS)
            .map(|output| request.primal_output_value(output))
            .collect::<Result<Vec<_>, _>>()?;
        right_hand_side = require_converged(builder, op.into(), right_hand_side, &info)?;
    }
    let mut operands = vec![right_hand_side];
    for input in 1..leading {
        let coefficient = request.primal_input_value(input)?;
        operands.push(builder.add_op(CoreSemanticOp::Conj, &[coefficient])?[0]);
    }
    let conj_a1 = op.shifted.then(|| operands[2]);
    operands.extend(&operator_operands);
    let adjoint = adjoint_operator(ad, operator).map_err(failed(role))?;
    // CG stays valid: it was applied to an `M` that is its own adjoint.
    let solution = solve(builder, op, operator_operands.len(), &operands, &adjoint)?;

    if active[0] {
        result[0] = AdValue::Value(solution);
    }
    if !active[1..].contains(&true) {
        return Ok(());
    }
    let x = request.primal_output_value(0)?;
    let mut operator_inputs = vec![x];
    operator_inputs.extend(&operator_operands);
    if op.shifted && active[1] {
        result[1] = AdValue::Value(negative_inner(builder, x, solution)?);
    }
    if op.shifted && active[2] {
        let image = builder.inline(operator, &operator_inputs)?[0];
        result[2] = AdValue::Value(negative_inner(builder, image, solution)?);
    }
    if active[leading..].contains(&true) {
        let mut operator_active = vec![false];
        operator_active.extend_from_slice(&active[leading..]);
        let pullback = ad
            .vjp(operator, &operator_active, &[true])
            .map_err(failed(role))?;
        let mut seed = builder.add_op(CoreSemanticOp::Neg, &[solution])?[0];
        if let Some(conj_a1) = conj_a1 {
            seed = scale(builder, conj_a1, seed)?;
        }
        let cotangents =
            apply_derivative(builder, pullback, &operator_inputs, &[seed]).map_err(failed(role))?;
        result[leading..].copy_from_slice(&cotangents[1..]);
    }
    Ok(())
}

/// `x` of a solve like `op` that fails unless it converges. `operands` are
/// those of the operation; its last ones are the inputs of `operator` after
/// the vector, the first `parameters` of them not captured.
fn solve(
    builder: &mut SemanticProgramBuilder,
    op: &Linsolve,
    parameters: usize,
    operands: &[ProgramValue],
    operator: &Subprogram,
) -> Result<ProgramValue, SemanticAdError> {
    let op = KrylovOp::Linsolve(Linsolve {
        parameters,
        // A tangent or cotangent is a linear seed. An absolute residual cutoff
        // would make the derivative return zero for sufficiently small seeds.
        relative: true,
        unconverged: Unconverged::Error,
        ..op.clone()
    });
    let operator = std::slice::from_ref(operator);
    Ok(builder.add_extension_with_subprograms(Arc::new(op), operands, operator)?[0])
}

/// `value`, from an operation that fails unless the solve with the convergence
/// data `info` converged.
fn require_converged(
    builder: &mut SemanticProgramBuilder,
    op: RequireConverged,
    value: ProgramValue,
    info: &[ProgramValue],
) -> Result<ProgramValue, SemanticAdError> {
    let mut operands = vec![value];
    operands.extend_from_slice(info);
    let op = KrylovOp::RequireConverged(op);
    Ok(builder.add_extension(Arc::new(op), &operands)?[0])
}

/// `(λ, θ, captures) ↦ A(θ)ᴴ·λ`, all of them parameters.
fn adjoint_operator(
    ad: SubprogramAd<'_>,
    operator: &Subprogram,
) -> Result<Subprogram, SemanticAdTransformError> {
    let program = operator.program();
    let mut active = vec![false; program.inputs().len()];
    active[0] = true;
    let pullback = ad.vjp(operator, &active, &[true])?;

    let mut builder = SemanticProgramBuilder::new();
    let inputs = program
        .inputs()
        .iter()
        .map(|&input| {
            let metadata = program.value_metadata(input)?.clone();
            Ok(builder.input(ProgramInputSpec::from_metadata(metadata))?)
        })
        .collect::<Result<Vec<_>, SemanticAdTransformError>>()?;
    // `A` is linear in `x`, so its pullback does not read the value of `x`:
    // `λ`, which has the same dtype and shape, stands in for it.
    let cotangents = apply_derivative(&mut builder, pullback, &inputs, &inputs[..1])?;
    let output = match cotangents[0] {
        AdValue::Value(output) => output,
        // `A(θ)·x` does not depend on `x`: a linear map that is zero.
        AdValue::Absent => builder.add_op(CoreSemanticOp::Sub, &[inputs[0], inputs[0]])?[0],
    };
    let adjoint = Subprogram::close(builder.finish(&[output])?)?;
    Ok(adjoint.subprogram().clone())
}

/// Applies a derivative program once; its inputs are `inputs`, then `seeds`.
fn apply_derivative(
    builder: &mut SemanticProgramBuilder,
    derivative: SemanticAdProgram,
    inputs: &[ProgramValue],
    seeds: &[ProgramValue],
) -> Result<Vec<AdValue>, SemanticAdTransformError> {
    let outputs = derivative.derivative_output_indices().to_vec();
    let program = derivative.into_subprogram()?;
    let arguments: Vec<_> = inputs.iter().chain(seeds).copied().collect();
    let values = builder.inline(program.subprogram(), &arguments)?;
    Ok(outputs
        .into_iter()
        .map(|output| output.map_or(AdValue::Absent, |index| AdValue::Value(values[index])))
        .collect())
}

/// `scalar · tensor`, for a rank-0 `scalar`: a contraction over no index,
/// which needs no extent of `tensor`.
fn scale(
    builder: &mut SemanticProgramBuilder,
    scalar: ProgramValue,
    tensor: ProgramValue,
) -> Result<ProgramValue, SemanticAdError> {
    contract(builder, scalar, tensor, &[])
}

/// `−⟨u, v⟩`, conjugating `u`.
fn negative_inner(
    builder: &mut SemanticProgramBuilder,
    u: ProgramValue,
    v: ProgramValue,
) -> Result<ProgramValue, SemanticAdError> {
    let axes: Vec<usize> = (0..builder.value_metadata(u)?.shape().len()).collect();
    let u = builder.add_op(CoreSemanticOp::Conj, &[u])?[0];
    let inner = contract(builder, u, v, &axes)?;
    Ok(builder.add_op(CoreSemanticOp::Neg, &[inner])?[0])
}

/// Sums over `axes`, the same ones in both operands.
fn contract(
    builder: &mut SemanticProgramBuilder,
    lhs: ProgramValue,
    rhs: ProgramValue,
    axes: &[usize],
) -> Result<ProgramValue, SemanticAdError> {
    dot(builder, (lhs, axes), (rhs, axes), &[])
}

/// Sums over the axes given with each operand; `batch` axes are common.
fn dot(
    builder: &mut SemanticProgramBuilder,
    lhs: (ProgramValue, &[usize]),
    rhs: (ProgramValue, &[usize]),
    batch: &[usize],
) -> Result<ProgramValue, SemanticAdError> {
    let config = DotGeneralConfig {
        lhs_contracting_dims: lhs.1.into(),
        rhs_contracting_dims: rhs.1.into(),
        lhs_batch_dims: batch.into(),
        rhs_batch_dims: batch.into(),
    };
    Ok(builder.add_op(CoreSemanticOp::DotGeneral { config }, &[lhs.0, rhs.0])?[0])
}

/// `from − term`, where an absent `from` is zero.
fn subtract(
    builder: &mut SemanticProgramBuilder,
    from: Option<ProgramValue>,
    term: ProgramValue,
) -> Result<ProgramValue, SemanticAdError> {
    Ok(match from {
        Some(from) => builder.add_op(CoreSemanticOp::Sub, &[from, term])?[0],
        None => builder.add_op(CoreSemanticOp::Neg, &[term])?[0],
    })
}

/// `cotangent`, from an operation that fails if a column depends on the phase
/// of the same column of `vectors`.
fn require_phase_free(
    builder: &mut SemanticProgramBuilder,
    phase: Phase,
    cotangent: ProgramValue,
    vectors: ProgramValue,
) -> Result<ProgramValue, SemanticAdError> {
    let last = builder.value_metadata(vectors)?.shape().len() - 1;
    let axes: Vec<usize> = (0..last).collect();
    let conjugate = builder.add_op(CoreSemanticOp::Conj, &[vectors])?[0];
    let components = dot(builder, (conjugate, &axes), (cotangent, &axes), &[last])?;
    let conjugate = builder.add_op(CoreSemanticOp::Conj, &[cotangent])?[0];
    let squares = dot(builder, (conjugate, &axes), (cotangent, &axes), &[last])?;
    let op = Arc::new(KrylovOp::RequirePhaseFree(phase));
    Ok(builder.add_extension(op, &[cotangent, components, squares])?[0])
}

/// `η` in the pair weight of the eigensolve: `DEFAULT_DECOMPOSITION_DERIVATIVE_EPS`
/// of tenferro-linalg, whose `eigh` this follows.
const PAIR_EPS: f64 = 1e-12;

/// The linear map `θ̇ ↦ (ε̇, V̇)` of an eigensolve, at its result.
struct EigenTangents<'a> {
    op: &'a Eigsolve,
    ad: SubprogramAd<'a>,
    /// `(x, θ, captures) ↦ A(θ)·x`.
    operator: &'a Subprogram,
    /// The outputs of the eigensolve: `ε`, `V`, then the convergence data.
    outputs: &'a [ProgramValue],
    /// `θ` and the captures.
    operands: &'a [ProgramValue],
}

impl EigenTangents<'_> {
    /// The tangents of `ε` and of `V`, each if it is `wanted`.
    fn emit(
        &self,
        builder: &mut SemanticProgramBuilder,
        tangents: &[AdValue],
        wanted: [bool; 2],
    ) -> Result<[AdValue; 2], SemanticAdTransformError> {
        let mut result = [AdValue::Absent; 2];
        let (values, vectors) = (self.outputs[0], self.outputs[1]);
        let seeds: Vec<_> = tangents.iter().filter_map(|t| t.value()).collect();
        if seeds.is_empty() || !wanted.contains(&true) {
            return Ok(result);
        }
        let metadata = builder.value_metadata(vectors)?;
        let dtype = metadata.dtype();
        let howmany = self.op.howmany;

        // S = Ȧ·V, column by column.
        let mut active = vec![false];
        active.extend(tangents.iter().map(|t| t.value().is_some()));
        let jvp = self.ad.jvp(self.operator, &active)?;
        let mut columns = Vec::with_capacity(howmany);
        for index in 0..howmany {
            let mut inputs = vec![column(builder, vectors, index, howmany)?];
            inputs.extend_from_slice(self.operands);
            match apply_derivative(builder, jvp.clone(), &inputs, &seeds)?[0] {
                AdValue::Value(image) => columns.push(image),
                // `A(θ)·x` does not depend on these operands.
                AdValue::Absent => return Ok(result),
            }
        }
        let mut images = stack(builder, &columns)?;
        if self.op.unconverged == Unconverged::Return {
            let info = &self.outputs[2..=RequireConverged::INPUTS];
            images = require_converged(builder, self.op.into(), images, info)?;
        }
        let projected = overlaps(builder, vectors, images)?;

        if wanted[0] {
            let (axis_a, axis_b) = (0, 1);
            let op = CoreSemanticOp::ExtractDiag { axis_a, axis_b };
            let diagonal = builder.add_op(op, &[projected])?[0];
            // From `C64` this is the real part.
            result[0] = AdValue::Value(convert(builder, diagonal, DType::F64)?);
        }
        if wanted[1] {
            let weights = pair_weights(builder, values, howmany)?;
            let weights = convert(builder, weights, dtype)?;
            let rotation = builder.add_op(CoreSemanticOp::Mul, &[weights, projected])?[0];
            let inside = combine(builder, vectors, rotation)?;

            // Twice: what is left of an image almost inside the span is
            // rounding error, and only the second projection makes it orthogonal.
            let right_hand_sides = remove_span(builder, vectors, images)?;
            let right_hand_sides = remove_span(builder, vectors, right_hand_sides)?;
            let restricted = self.restricted_operator(dtype)?;
            let algorithm = &self.op.algorithm;
            let solver = Linsolve {
                parameters: self.operands.len() + 2,
                shifted: false,
                relative: true,
                algorithm: Gmres::new(
                    algorithm.get_krylovdim(),
                    algorithm.get_maxiter(),
                    algorithm.get_tol(),
                )
                .orth(algorithm.get_orth())
                .into(),
                unconverged: Unconverged::Error,
            };
            let mut columns = Vec::with_capacity(howmany);
            for index in 0..howmany {
                let right_hand_side = column(builder, right_hand_sides, index, howmany)?;
                let right_hand_side = builder.add_op(CoreSemanticOp::Neg, &[right_hand_side])?[0];
                let value = column(builder, values, index, howmany)?;
                let value = convert(builder, value, dtype)?;
                let mut operands = vec![right_hand_side];
                operands.extend_from_slice(self.operands);
                operands.extend([vectors, value]);
                let parameters = solver.parameters;
                columns.push(solve(builder, &solver, parameters, &operands, &restricted)?);
            }
            // The solutions lie in the complement already. The projections are for the
            // transpose, where they prepare the right-hand sides as above.
            let outside = stack(builder, &columns)?;
            let outside = remove_span(builder, vectors, outside)?;
            let outside = remove_span(builder, vectors, outside)?;
            let mut tangent = builder.add_op(CoreSemanticOp::Add, &[inside, outside])?[0];
            if dtype == DType::C64 {
                let tol = algorithm.get_tol();
                let op = Arc::new(KrylovOp::PhaseFree(Phase { tol }));
                tangent = builder.add_extension(op, &[tangent, vectors])?[0];
            }
            result[1] = AdValue::Value(tangent);
        }
        Ok(result)
    }

    /// `(x, θ, captures, V, ε) ↦ P·(A(θ) − ε)·P·x + V·Vᴴ·x`, all of them
    /// parameters. The last term does not change a solution in the complement
    /// of `V`; without it the operator would be singular on the span, where
    /// rounding errors have components.
    fn restricted_operator(&self, dtype: DType) -> Result<Subprogram, SemanticAdTransformError> {
        let program = self.operator.program();
        let mut builder = SemanticProgramBuilder::new();
        // `V` and `ε` come last, so that the shapes of the others keep their meaning.
        let mut inputs = program
            .inputs()
            .iter()
            .map(|&input| {
                let metadata = program.value_metadata(input)?.clone();
                Ok(builder.input(ProgramInputSpec::from_metadata(metadata))?)
            })
            .collect::<Result<Vec<_>, SemanticAdTransformError>>()?;
        let rank = builder.value_metadata(inputs[0])?.shape().len();
        let vectors = stacked_input(&mut builder, dtype, inputs.len(), rank, self.op.howmany)?;
        let value = builder.input(ProgramInputSpec::new(dtype, vec![]))?;
        let x = inputs[0];
        let outside = remove_span(&mut builder, vectors, x)?;
        let inside = builder.add_op(CoreSemanticOp::Sub, &[x, outside])?[0];
        inputs[0] = outside;
        let image = builder.inline(self.operator, &inputs)?[0];
        let shifted = scale(&mut builder, value, outside)?;
        let image = builder.add_op(CoreSemanticOp::Sub, &[image, shifted])?[0];
        let image = remove_span(&mut builder, vectors, image)?;
        let output = builder.add_op(CoreSemanticOp::Add, &[image, inside])?[0];
        let recorded = Subprogram::close(builder.finish(&[output])?)?;
        Ok(recorded.subprogram().clone())
    }
}

/// Writes the cotangents of the active operands of an eigensolve into `result`:
/// the transpose of [`EigenTangents`], which is built as a program of its own.
fn eigsolve_cotangents(
    op: &Eigsolve,
    request: &SemanticLinearTransposeRequest<'_>,
    builder: &mut SemanticProgramBuilder,
    result: &mut [AdValue],
) -> Result<(), SemanticAdTransformError> {
    // Operand 0, the start vector, counts as constant.
    let active = &request.active_inputs()[1..];
    let cotangents = &request.cotangent_outputs()[..2];
    let wanted = [
        cotangents[0].value().is_some(),
        cotangents[1].value().is_some(),
    ];
    if !active.contains(&true) || !wanted.contains(&true) {
        return Ok(());
    }

    // The inputs of the map: the outputs of the eigensolve it reads, the
    // operands, and a tangent of each active operand.
    let mut primals = (0..=RequireConverged::INPUTS)
        .map(|output| request.primal_output_value(output))
        .collect::<Result<Vec<_>, _>>()?;
    let outputs = primals.len();
    for input in 0..active.len() {
        primals.push(request.primal_input_value(input + 1)?);
    }
    let seeds = active.iter().zip(&primals[outputs..]);
    let seeds: Vec<_> = seeds
        .filter_map(|(&a, &operand)| a.then_some(operand))
        .collect();

    let mut map = SemanticProgramBuilder::new();
    let mut inputs = Vec::with_capacity(primals.len() + seeds.len());
    for (index, &value) in primals.iter().chain(&seeds).enumerate() {
        let metadata = builder.value_metadata(value)?;
        let (dtype, rank) = (metadata.dtype(), metadata.shape().len());
        inputs.push(match index {
            0..=2 => stacked_input(&mut map, dtype, index, rank - 1, op.howmany)?,
            _ => map.input(ProgramInputSpec::new(
                dtype,
                DimExpr::input_shape(index, rank),
            ))?,
        });
    }
    let mut tangents = inputs[primals.len()..].iter().copied();
    let tangents: Vec<_> = active
        .iter()
        .map(|&active| match active.then(|| tangents.next()).flatten() {
            Some(tangent) => AdValue::Value(tangent),
            None => AdValue::Absent,
        })
        .collect();
    let images = EigenTangents {
        op,
        ad: request.subprogram_ad(),
        operator: &request.subprograms()[0],
        outputs: &inputs[..outputs],
        operands: &inputs[outputs..primals.len()],
    }
    .emit(&mut map, &tangents, wanted)?;
    let images: Vec<_> = images.iter().filter_map(|image| image.value()).collect();
    if images.is_empty() {
        return Ok(());
    }
    let map = Subprogram::close(map.finish(&images)?)?;

    let mut map_active = vec![false; primals.len()];
    map_active.resize(inputs.len(), true);
    let outputs = vec![true; images.len()];
    let pullback = request
        .subprogram_ad()
        .vjp(map.subprogram(), &map_active, &outputs)?;
    // The map is linear in the tangents, so its pullback does not read them:
    // the operands, which have the same dtypes and shapes, stand in for them.
    let map_inputs = [primals.as_slice(), &seeds].concat();
    let cotangents: Vec<_> = cotangents.iter().filter_map(|c| c.value()).collect();
    let pulled = apply_derivative(builder, pullback, &map_inputs, &cotangents)?;
    let targets = result[1..]
        .iter_mut()
        .zip(active)
        .filter(|(_, active)| **active);
    for ((target, _), &cotangent) in targets.zip(&pulled[primals.len()..]) {
        *target = cotangent;
    }
    Ok(())
}

/// Input `index` of a program: `howmany` values of rank `rank`, stacked along a
/// new last axis.
fn stacked_input(
    builder: &mut SemanticProgramBuilder,
    dtype: DType,
    index: usize,
    rank: usize,
    howmany: usize,
) -> Result<ProgramValue, SemanticAdError> {
    let mut shape = DimExpr::input_shape(index, rank);
    shape.push(howmany.into());
    Ok(builder.input(ProgramInputSpec::new(dtype, shape))?)
}

/// Column `index` of `stacked`, its slice along the last axis: a contraction
/// with a unit vector, which needs no extent of the other axes.
fn column(
    builder: &mut SemanticProgramBuilder,
    stacked: ProgramValue,
    index: usize,
    howmany: usize,
) -> Result<ProgramValue, SemanticAdError> {
    let metadata = builder.value_metadata(stacked)?;
    let (dtype, last) = (metadata.dtype(), metadata.shape().len() - 1);
    let unit = unit_vector(builder, index, howmany, dtype)?;
    dot(builder, (stacked, &[last]), (unit, &[0]), &[])
}

/// The `columns` along a new last axis, the inverse of [`column`]: a sum of
/// products with unit vectors. The transpose of a concatenation would need the
/// extents of the columns, which are symbolic here.
fn stack(
    builder: &mut SemanticProgramBuilder,
    columns: &[ProgramValue],
) -> Result<ProgramValue, SemanticAdError> {
    let dtype = builder.value_metadata(columns[0])?.dtype();
    let unit = unit_vector(builder, 0, columns.len(), dtype)?;
    let mut stacked = contract(builder, columns[0], unit, &[])?;
    for (index, &column) in columns.iter().enumerate().skip(1) {
        let unit = unit_vector(builder, index, columns.len(), dtype)?;
        let term = contract(builder, column, unit, &[])?;
        stacked = builder.add_op(CoreSemanticOp::Add, &[stacked, term])?[0];
    }
    Ok(stacked)
}

/// The unit vector `index` of length `len`.
fn unit_vector(
    builder: &mut SemanticProgramBuilder,
    index: usize,
    len: usize,
    dtype: DType,
) -> Result<ProgramValue, SemanticAdError> {
    let one = filled(builder, 1.0, dtype, 1)?;
    let pad = CoreSemanticOp::Pad(PadConfig {
        edge_padding_low: vec![index as i64],
        edge_padding_high: vec![(len - 1 - index) as i64],
        interior_padding: vec![0],
    });
    Ok(builder.add_op(pad, &[one])?[0])
}

/// `Vᴴ·y`, for one vector `y` or stacked ones.
fn overlaps(
    builder: &mut SemanticProgramBuilder,
    vectors: ProgramValue,
    y: ProgramValue,
) -> Result<ProgramValue, SemanticAdError> {
    let last = builder.value_metadata(vectors)?.shape().len() - 1;
    let axes: Vec<usize> = (0..last).collect();
    let conjugate = builder.add_op(CoreSemanticOp::Conj, &[vectors])?[0];
    contract(builder, conjugate, y, &axes)
}

/// `V·c`, for one vector `c` of coefficients or a matrix of them.
fn combine(
    builder: &mut SemanticProgramBuilder,
    vectors: ProgramValue,
    coefficients: ProgramValue,
) -> Result<ProgramValue, SemanticAdError> {
    let last = builder.value_metadata(vectors)?.shape().len() - 1;
    dot(builder, (vectors, &[last]), (coefficients, &[0]), &[])
}

/// `P·y = y − V·Vᴴ·y`, for one vector `y` or stacked ones.
fn remove_span(
    builder: &mut SemanticProgramBuilder,
    vectors: ProgramValue,
    y: ProgramValue,
) -> Result<ProgramValue, SemanticAdError> {
    let coefficients = overlaps(builder, vectors, y)?;
    let inside = combine(builder, vectors, coefficients)?;
    Ok(builder.add_op(CoreSemanticOp::Sub, &[y, inside])?[0])
}

/// `F` of the module documentation, `F64`.
fn pair_weights(
    builder: &mut SemanticProgramBuilder,
    values: ProgramValue,
    howmany: usize,
) -> Result<ProgramValue, SemanticAdError> {
    let ones = filled(builder, 1.0, DType::F64, howmany)?;
    let rows = contract(builder, values, ones, &[])?;
    let columns = contract(builder, ones, values, &[])?;
    let gap = builder.add_op(CoreSemanticOp::Sub, &[columns, rows])?[0];
    let square = builder.add_op(CoreSemanticOp::Mul, &[gap, gap])?[0];
    // `η²` everywhere and 1 on the diagonal, where the gap is exactly 0.
    let eps = filled(builder, PAIR_EPS * PAIR_EPS, DType::F64, howmany)?;
    let eps = contract(builder, eps, ones, &[])?;
    let (axis_a, axis_b) = (0, 1);
    let diagonal = builder.add_op(CoreSemanticOp::EmbedDiag { axis_a, axis_b }, &[ones])?[0];
    let regularized = builder.add_op(CoreSemanticOp::Add, &[square, eps])?[0];
    let regularized = builder.add_op(CoreSemanticOp::Add, &[regularized, diagonal])?[0];
    Ok(builder.add_op(CoreSemanticOp::Div, &[gap, regularized])?[0])
}

/// The real `value` as a rank-0 constant of `dtype`, `F64` or `C64`.
fn constant(
    builder: &mut SemanticProgramBuilder,
    value: f64,
    dtype: DType,
) -> Result<ProgramValue, SemanticAdError> {
    let mut bytes = value.to_le_bytes().to_vec();
    if dtype == DType::C64 {
        bytes.extend(0.0_f64.to_le_bytes());
    }
    Ok(builder.add_op(CoreSemanticOp::Constant { dtype, bytes }, &[])?[0])
}

/// The real `value` repeated `len` times.
fn filled(
    builder: &mut SemanticProgramBuilder,
    value: f64,
    dtype: DType,
    len: usize,
) -> Result<ProgramValue, SemanticAdError> {
    let value = constant(builder, value, dtype)?;
    let broadcast = CoreSemanticOp::BroadcastInDim {
        shape: vec![len.into()],
        dims: vec![],
    };
    Ok(builder.add_op(broadcast, &[value])?[0])
}

fn convert(
    builder: &mut SemanticProgramBuilder,
    value: ProgramValue,
    to: DType,
) -> Result<ProgramValue, SemanticAdError> {
    let from = builder.value_metadata(value)?.dtype();
    if from == to {
        return Ok(value);
    }
    Ok(builder.add_op(CoreSemanticOp::Convert { from, to }, &[value])?[0])
}
