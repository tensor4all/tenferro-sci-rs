//! Semantic autodiff rules for the `tenferro-special` extension family.

use std::sync::Arc;

use tenferro_ad::extension::ExtensionOp;
use tenferro_ad::semantic_extension::{
    AdValue, ResidualSpec, SemanticAdError, SemanticAdRuleRole, SemanticExtensionRegistryError,
    SemanticExtensionRuleSet, SemanticLinearTransposeRequest, SemanticLinearTransposeRule,
    SemanticLinearizeRequest, SemanticLinearizeResult, SemanticLinearizeRule,
    SemanticPrimalVjpRequest, SemanticPrimalVjpRule,
};
use tenferro_runtime::program::{CoreSemanticOp, ProgramValue, SemanticProgramBuilder};
use tenferro_runtime::{DType, ShapeExtent};
use tenferro_tensor::CompareDir;

use crate::{SpecialOp, SPECIAL_EXTENSION_FAMILY_ID};

/// Return the semantic-program AD rule set for [`SpecialOp`].
///
/// The one rule registers definitional linearization, its linear transpose and
/// the direct primal VJP for the whole family. Every reverse rule reads the
/// primal input `x`; only those of [`SpecialOp::I0e`] and [`SpecialOp::I1e`]
/// also read the saved primal output 0, so only they declare it as a residual.
///
/// # Errors
///
/// Returns [`SemanticExtensionRegistryError`] if the family identifier is
/// malformed or a rule is already registered.
///
/// # Examples
///
/// ```
/// let rules = tenferro_special::semantic_ad_rules().unwrap();
/// let family = tenferro_special::SPECIAL_EXTENSION_FAMILY_ID;
/// assert!(rules.lookup_linearize(family).is_some());
/// assert!(rules.lookup_linear_transpose(family).is_some());
/// assert!(rules.lookup_primal_vjp(family).is_some());
/// ```
pub fn semantic_ad_rules() -> Result<SemanticExtensionRuleSet, SemanticExtensionRegistryError> {
    SemanticExtensionRuleSet::new()
        .with_linearize(Arc::new(SpecialAdRule))?
        .with_linear_transpose(Arc::new(SpecialAdRule))?
        .with_primal_vjp(Arc::new(SpecialAdRule))
}

#[derive(Debug)]
struct SpecialAdRule;

fn payload(op: &dyn ExtensionOp) -> Option<SpecialOp> {
    op.as_any().downcast_ref::<SpecialOp>().copied()
}

/// Whether the derivative of `op` reads the saved primal output 0.
fn reads_output(op: SpecialOp) -> bool {
    match op {
        SpecialOp::I0e | SpecialOp::I1e => true,
        SpecialOp::Lgamma | SpecialOp::Digamma | SpecialOp::Polygamma(_) => false,
    }
}

/// The conservative mask covering every op of the family.
fn family_mask() -> ResidualSpec {
    ResidualSpec::input(0).with_output(0)
}

/// The residuals of one op, falling back to [`family_mask`] for a payload
/// that is not a [`SpecialOp`].
fn op_mask(op: &dyn ExtensionOp) -> ResidualSpec {
    match payload(op) {
        Some(op) if !reads_output(op) => ResidualSpec::input(0),
        _ => family_mask(),
    }
}

impl SemanticLinearizeRule for SpecialAdRule {
    fn family_id(&self) -> &'static str {
        SPECIAL_EXTENSION_FAMILY_ID
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = payload(request.op()).ok_or_else(|| unsupported("incompatible payload"))?;
        let tangent = match request.tangent_inputs()[0] {
            AdValue::Absent => AdValue::Absent,
            AdValue::Value(tangent) => {
                let x = request.primal_inputs()[0];
                let output = request.primal_outputs()[0];
                let gradient =
                    gradient(builder, op, x, Some(output), SemanticAdRuleRole::Linearize)?;
                AdValue::Value(builder.add_op(CoreSemanticOp::Mul, &[tangent, gradient])?[0])
            }
        };
        Ok(SemanticLinearizeResult::new([tangent], []))
    }
}

impl SemanticLinearTransposeRule for SpecialAdRule {
    fn family_id(&self) -> &'static str {
        SPECIAL_EXTENSION_FAMILY_ID
    }

    fn residual_mask(&self) -> ResidualSpec {
        family_mask()
    }

    fn residual_mask_for_op(&self, op: &dyn ExtensionOp) -> ResidualSpec {
        op_mask(op)
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = payload(request.op()).ok_or_else(|| unsupported("incompatible payload"))?;
        let cotangent = if request.active_inputs()[0] {
            vjp(
                builder,
                op,
                request.primal_input_value(0)?,
                reads_output(op)
                    .then(|| request.primal_output_value(0))
                    .transpose()?,
                request.cotangent_outputs()[0],
                SemanticAdRuleRole::LinearTranspose,
            )?
        } else {
            AdValue::Absent
        };
        Ok([cotangent].into())
    }
}

impl SemanticPrimalVjpRule for SpecialAdRule {
    fn family_id(&self) -> &'static str {
        SPECIAL_EXTENSION_FAMILY_ID
    }

    fn residual_mask(&self) -> ResidualSpec {
        family_mask()
    }

    fn residual_mask_for_op(&self, op: &dyn ExtensionOp) -> ResidualSpec {
        op_mask(op)
    }

    fn primal_vjp(
        &self,
        request: SemanticPrimalVjpRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = payload(request.op()).ok_or_else(|| unsupported("incompatible payload"))?;
        let cotangent = if request.active_inputs()[0] {
            vjp(
                builder,
                op,
                request.primal_input_value(0)?,
                reads_output(op)
                    .then(|| request.primal_output_value(0))
                    .transpose()?,
                request.cotangent_outputs()[0],
                SemanticAdRuleRole::PrimalVjp,
            )?
        } else {
            AdValue::Absent
        };
        Ok([cotangent].into())
    }
}

fn vjp(
    builder: &mut SemanticProgramBuilder,
    op: SpecialOp,
    x: ProgramValue,
    output: Option<ProgramValue>,
    cotangent: AdValue,
    role: SemanticAdRuleRole,
) -> Result<AdValue, SemanticAdError> {
    let AdValue::Value(cotangent) = cotangent else {
        return Ok(AdValue::Absent);
    };
    let gradient = gradient(builder, op, x, output, role)?;
    Ok(AdValue::Value(
        builder.add_op(CoreSemanticOp::Mul, &[cotangent, gradient])?[0],
    ))
}

/// The analytic derivative of `op` at `x`, built from extension and core
/// semantic operations.
///
/// `output` must be present for the ops selected by [`reads_output`].
fn gradient(
    builder: &mut SemanticProgramBuilder,
    op: SpecialOp,
    x: ProgramValue,
    output: Option<ProgramValue>,
    role: SemanticAdRuleRole,
) -> Result<ProgramValue, SemanticAdError> {
    match op {
        SpecialOp::Lgamma => Ok(extension(builder, SpecialOp::Digamma, x)?),
        SpecialOp::Digamma => Ok(extension(builder, SpecialOp::Polygamma(1), x)?),
        SpecialOp::Polygamma(n) => {
            let next = n.checked_add(1).ok_or_else(|| {
                unsupported(format!(
                    "polygamma order {n} has no representable derivative"
                ))
            })?;
            Ok(extension(builder, SpecialOp::Polygamma(next), x)?)
        }
        SpecialOp::I0e => {
            // i0e'(x) = i1e(x) - sign(x) i0e(x); `output` is the saved i0e(x).
            let output = saved(output)?;
            let i1e = extension(builder, SpecialOp::I1e, x)?;
            let sign = builder.add_op(CoreSemanticOp::Sign, &[x])?[0];
            let product = builder.add_op(CoreSemanticOp::Mul, &[sign, output])?[0];
            Ok(builder.add_op(CoreSemanticOp::Sub, &[i1e, product])?[0])
        }
        SpecialOp::I1e => {
            // i1e'(x) = i0e(x) - i1e(x)/x - sign(x) i1e(x); `output` is the
            // saved i1e(x). Near zero the quotient loses precision when i1e(x)
            // rounds to zero (including subnormal x), so use the even Taylor
            // expansion 1/2 - |x| + 15/16 x^2 below 1e-8 (truncation error
            // O(x^3)).
            let output = saved(output)?;
            let i0e = extension(builder, SpecialOp::I0e, x)?;
            let sign = builder.add_op(CoreSemanticOp::Sign, &[x])?[0];
            let quotient = builder.add_op(CoreSemanticOp::Div, &[output, x])?[0];
            let sign_term = builder.add_op(CoreSemanticOp::Mul, &[sign, output])?[0];
            let first = builder.add_op(CoreSemanticOp::Sub, &[i0e, quotient])?[0];
            let formula = builder.add_op(CoreSemanticOp::Sub, &[first, sign_term])?[0];
            let abs_x = builder.add_op(CoreSemanticOp::Abs, &[x])?[0];
            let half = real_constant_like(builder, x, 0.5, role)?;
            let linear = builder.add_op(CoreSemanticOp::Sub, &[half, abs_x])?[0];
            let x_square = builder.add_op(CoreSemanticOp::Mul, &[x, x])?[0];
            let quadratic_coefficient = real_constant_like(builder, x, 15.0 / 16.0, role)?;
            let quadratic =
                builder.add_op(CoreSemanticOp::Mul, &[x_square, quadratic_coefficient])?[0];
            let small = builder.add_op(CoreSemanticOp::Add, &[linear, quadratic])?[0];
            let threshold = real_constant_like(builder, x, 1e-8, role)?;
            let is_small =
                builder.add_op(CoreSemanticOp::Compare(CompareDir::Lt), &[abs_x, threshold])?[0];
            Ok(builder.add_op(CoreSemanticOp::Select, &[is_small, small, formula])?[0])
        }
    }
}

fn saved(output: Option<ProgramValue>) -> Result<ProgramValue, SemanticAdError> {
    output.ok_or_else(|| unsupported("the saved primal output 0 is missing"))
}

fn extension(
    builder: &mut SemanticProgramBuilder,
    op: SpecialOp,
    input: ProgramValue,
) -> Result<ProgramValue, SemanticAdError> {
    Ok(builder.add_extension(Arc::new(op), &[input])?[0])
}

/// Build the real constant `value` shaped like `anchor`.
///
/// Adapted from the constant-broadcasting helper in `tenferro-ad` 0.14.0
/// `src/semantic_transform.rs` (`zero_constant_like`/`broadcast_scalar_like`;
/// MIT OR Apache-2.0, the same dual license as this crate).
fn real_constant_like(
    builder: &mut SemanticProgramBuilder,
    anchor: ProgramValue,
    value: f64,
    role: SemanticAdRuleRole,
) -> Result<ProgramValue, SemanticAdError> {
    let metadata = builder.value_metadata(anchor)?.clone();
    let dtype = metadata.dtype();
    let bytes = match dtype {
        DType::F32 => (value as f32).to_le_bytes().to_vec(),
        DType::F64 => value.to_le_bytes().to_vec(),
        _ => {
            return Err(unsupported(format!(
                "tenferro-special requires F32 or F64, got {dtype:?} ({role:?})"
            )))
        }
    };
    let mut shape = Vec::with_capacity(metadata.shape().len());
    let mut dynamic_axes = Vec::new();
    for (axis, extent) in metadata.shape().iter().enumerate() {
        match extent {
            ShapeExtent::Exact(expr) => shape.push(expr.clone()),
            ShapeExtent::UpperBound(expr) => {
                shape.push(expr.clone());
                dynamic_axes.push(axis);
            }
            ShapeExtent::Unknown => {
                return Err(unsupported(format!(
                    "tenferro-special input extent on axis {axis} is unknown"
                )))
            }
        }
    }
    let scalar = builder.add_op(CoreSemanticOp::Constant { dtype, bytes }, &[])?[0];
    if shape.is_empty() {
        return Ok(scalar);
    }
    let mut inputs = vec![scalar];
    let shape = builder.translate_input_shape_payload(&shape, &mut inputs);
    let mut broadcast = builder.add_op(
        CoreSemanticOp::BroadcastInDim {
            shape,
            dims: Vec::new(),
        },
        &inputs,
    )?[0];
    for axis in dynamic_axes {
        let size = builder.add_op(CoreSemanticOp::ShapeOf { axis }, &[anchor])?[0];
        broadcast =
            builder.add_op(CoreSemanticOp::DynamicTruncate { axis }, &[broadcast, size])?[0];
    }
    Ok(broadcast)
}

fn unsupported(message: impl Into<String>) -> SemanticAdError {
    SemanticAdError::Unsupported {
        family_id: SPECIAL_EXTENSION_FAMILY_ID,
        role: SemanticAdRuleRole::Linearize,
        message: message.into(),
    }
}
