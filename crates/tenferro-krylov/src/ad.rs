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

use std::sync::Arc;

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
use tenferro_tensor::DotGeneralConfig;

use crate::ops::{KrylovOp, Linsolve, RequireConverged};
use crate::{Unconverged, KRYLOV_EXTENSION_FAMILY_ID};

/// The autodiff rules of the traced linear solves, for the
/// [`AdContext`](tenferro_ad::AdContext) that differentiates a program with
/// them. An operator that contains extension operations needs their rules too.
///
/// [`linsolve`](crate::TracedKrylovOps::linsolve) and
/// [`shifted_linsolve`](crate::TracedKrylovOps::shifted_linsolve) are
/// differentiable in the right-hand side, the parameters and the shift
/// coefficients, forward, reverse and to higher order. Tensors that the
/// operator captured are constants. A derivative is one more solve, with the
/// same algorithm, limits and absolute tolerance as the original one; it
/// always fails when it does not converge.
///
/// The rules differentiate the exact solution. If
/// [`Unconverged::Return`] let a solve return an iterate that has not
/// converged, running its derivative fails with
/// [`Error::NotConverged`](crate::Error::NotConverged).
///
/// The convergence data ([`TracedSolveInfo`](crate::TracedSolveInfo)) has no
/// derivative: it counts as constant.
/// [`eigsolve`](crate::TracedKrylovOps::eigsolve) has no rule yet, and
/// differentiating it is an error.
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

fn eigsolve_unsupported(role: SemanticAdRuleRole) -> SemanticAdError {
    unsupported(role, "eigsolve has no derivative yet (tenferro-sci-rs#3)")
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
        // Only output 0 has a derivative; the others are convergence data.
        if active && request.active_outputs().contains(&true) {
            tangents[0] = match op {
                KrylovOp::Eigsolve(_) => return Err(eigsolve_unsupported(role)),
                KrylovOp::Linsolve(op) => linsolve_tangent(op, request, builder)?,
                KrylovOp::RequireConverged(op) => match request.tangent_inputs()[0] {
                    AdValue::Absent => AdValue::Absent,
                    AdValue::Value(tangent) => {
                        let info = &request.primal_inputs()[1..];
                        AdValue::Value(require_converged(builder, *op, tangent, info)?)
                    }
                },
            };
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
            Some(KrylovOp::RequireConverged(_)) => ResidualSpec::all_inputs(),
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
        // Only output 0 has a derivative; the others are convergence data.
        match (payload(request.op(), role)?, request.cotangent_outputs()[0]) {
            (KrylovOp::Eigsolve(_), _) => return Err(eigsolve_unsupported(role)),
            (_, AdValue::Absent) => {}
            (KrylovOp::Linsolve(op), AdValue::Value(cotangent)) => {
                linsolve_cotangents(op, cotangent, &request, builder, &mut result)?;
            }
            (KrylovOp::RequireConverged(op), AdValue::Value(cotangent)) => {
                if request.active_inputs()[0] {
                    let info = (1..RequireConverged::INPUTS)
                        .map(|input| request.primal_input_value(input))
                        .collect::<Result<Vec<_>, _>>()?;
                    let checked = require_converged(builder, *op, cotangent, &info)?;
                    result[0] = AdValue::Value(checked);
                }
            }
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
    let config = DotGeneralConfig {
        lhs_contracting_dims: axes.into(),
        rhs_contracting_dims: axes.into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };
    Ok(builder.add_op(CoreSemanticOp::DotGeneral { config }, &[lhs, rhs])?[0])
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
