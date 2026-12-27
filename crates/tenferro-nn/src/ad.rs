//! Semantic-program AD rules for [`GeluTanh`](crate::GeluTanh) and
//! [`Silu`](crate::Silu).
//!
//! Each rule serves linearization, linear transpose and direct primal VJP,
//! saving only `x` (`ResidualSpec::input(0)`), never the output `y`, and
//! emitting the derivative over core semantic ops so higher derivatives
//! linearize the emitted graph in turn.
//!
//! The `GeluTanh` emission order mirrors tenferro-ad's core `GeluTanh` rule in
//! `crates/tenferro-ad/src/semantic_transform.rs` (tenferro-ad `0.15.1`,
//! originating at tenferro-rs `314e686a`; MIT OR Apache-2.0, the same dual
//! license as this crate), so the extension and core paths evaluate the same
//! operations in the same order. `Silu` uses an overflow- and cancellation-safe
//! bounded-exponential form (`a = exp(-max(-x, 0))`, `b = exp(-max(x, 0))`,
//! `s = a / (a + b)`, `c = b / (a + b)`, `silu'(x) = s + x * s * c`).

use std::sync::Arc;

use tenferro_ad::semantic_extension::{
    AdValue, ResidualSpec, SemanticAdError, SemanticAdRuleRole, SemanticExtensionRegistryError,
    SemanticExtensionRuleSet, SemanticLinearTransposeRequest, SemanticLinearTransposeRule,
    SemanticLinearizeRequest, SemanticLinearizeResult, SemanticLinearizeRule,
    SemanticPrimalVjpRequest, SemanticPrimalVjpRule,
};
use tenferro_runtime::program::{CoreSemanticOp, ProgramValue, SemanticProgramBuilder};
use tenferro_runtime::{DType, ShapeExtent};

use crate::{GELU_TANH_FAMILY_ID, SILU_FAMILY_ID};

/// `sqrt(2 / pi)`, the GELU tanh-approximation scale (matching tenferro's core
/// `gelu_tanh` rule and `tenferro_runtime::composite`).
const SQRT_2_OVER_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2;
/// Cubic coefficient of the GELU tanh approximation.
const GELU_TANH_CUBIC: f64 = 0.044_715;

/// Return the semantic-program AD rule set for [`GeluTanh`](crate::GeluTanh)
/// and [`Silu`](crate::Silu).
///
/// Each op registers linearization, linear transpose and direct primal VJP;
/// every role reads only the primal input `x`.
///
/// # Errors
///
/// Returns [`SemanticExtensionRegistryError::MalformedFamilyId`] if a family
/// identifier is invalid, or
/// [`SemanticExtensionRegistryError::DuplicateRule`] if a role is already
/// registered.
///
/// # Examples
///
/// ```
/// let rules = tenferro_nn::semantic_ad_rules().unwrap();
/// for family in [tenferro_nn::GELU_TANH_FAMILY_ID, tenferro_nn::SILU_FAMILY_ID] {
///     assert!(rules.lookup_linearize(family).is_some());
///     assert!(rules.lookup_linear_transpose(family).is_some());
///     assert!(rules.lookup_primal_vjp(family).is_some());
/// }
/// ```
pub fn semantic_ad_rules() -> Result<SemanticExtensionRuleSet, SemanticExtensionRegistryError> {
    SemanticExtensionRuleSet::new()
        .with_linearize(Arc::new(GeluTanhAdRule))?
        .with_linear_transpose(Arc::new(GeluTanhAdRule))?
        .with_primal_vjp(Arc::new(GeluTanhAdRule))?
        .with_linearize(Arc::new(SiluAdRule))?
        .with_linear_transpose(Arc::new(SiluAdRule))?
        .with_primal_vjp(Arc::new(SiluAdRule))
}

#[derive(Debug)]
struct GeluTanhAdRule;

impl SemanticLinearizeRule for GeluTanhAdRule {
    fn family_id(&self) -> &'static str {
        GELU_TANH_FAMILY_ID
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let tangent = match request.tangent_inputs()[0] {
            AdValue::Absent => AdValue::Absent,
            AdValue::Value(tangent) => {
                let x = request.primal_inputs()[0];
                let gradient = gelu_tanh_gradient(builder, x, SemanticAdRuleRole::Linearize)?;
                AdValue::Value(builder.add_op(CoreSemanticOp::Mul, &[tangent, gradient])?[0])
            }
        };
        Ok(SemanticLinearizeResult::new([tangent], []))
    }
}

impl SemanticLinearTransposeRule for GeluTanhAdRule {
    fn family_id(&self) -> &'static str {
        GELU_TANH_FAMILY_ID
    }

    fn residual_mask(&self) -> ResidualSpec {
        // gelu_tanh'(x) depends only on the primal input x.
        ResidualSpec::input(0)
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let cotangent = if request.active_inputs()[0] {
            vjp(
                builder,
                request.primal_input_value(0)?,
                request.cotangent_outputs()[0],
                SemanticAdRuleRole::LinearTranspose,
            )?
        } else {
            AdValue::Absent
        };
        Ok([cotangent].into())
    }
}

impl SemanticPrimalVjpRule for GeluTanhAdRule {
    fn family_id(&self) -> &'static str {
        GELU_TANH_FAMILY_ID
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::input(0)
    }

    fn primal_vjp(
        &self,
        request: SemanticPrimalVjpRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let cotangent = if request.active_inputs()[0] {
            vjp(
                builder,
                request.primal_input_value(0)?,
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
    x: ProgramValue,
    cotangent: AdValue,
    role: SemanticAdRuleRole,
) -> Result<AdValue, SemanticAdError> {
    let AdValue::Value(cotangent) = cotangent else {
        return Ok(AdValue::Absent);
    };
    let gradient = gelu_tanh_gradient(builder, x, role)?;
    Ok(AdValue::Value(
        builder.add_op(CoreSemanticOp::Mul, &[cotangent, gradient])?[0],
    ))
}

/// `gelu_tanh'(x)` for `gelu_tanh(x) = 0.5 x (1 + tanh(k (x + c x^3)))`,
/// with `k = sqrt(2/pi)` and `c = 0.044715`:
/// `0.5 (1 + t) + 0.5 x (1 - t^2) k (1 + 3 c x^2)`, `t = tanh(u)`.
///
/// The emission order mirrors tenferro's core `GeluTanh` rule so the two paths
/// evaluate the same operations.
fn gelu_tanh_gradient(
    builder: &mut SemanticProgramBuilder,
    x: ProgramValue,
    role: SemanticAdRuleRole,
) -> Result<ProgramValue, SemanticAdError> {
    let square = builder.add_op(CoreSemanticOp::Mul, &[x, x])?[0];
    let cube = builder.add_op(CoreSemanticOp::Mul, &[square, x])?[0];
    let cubic = real_constant_like(
        builder,
        x,
        GELU_TANH_CUBIC,
        role,
        GELU_TANH_FAMILY_ID,
        "GeluTanh",
    )?;
    let cube_term = builder.add_op(CoreSemanticOp::Mul, &[cube, cubic])?[0];
    let polynomial = builder.add_op(CoreSemanticOp::Add, &[x, cube_term])?[0];
    let scale = real_constant_like(
        builder,
        x,
        SQRT_2_OVER_PI,
        role,
        GELU_TANH_FAMILY_ID,
        "GeluTanh",
    )?;
    let inner = builder.add_op(CoreSemanticOp::Mul, &[polynomial, scale])?[0];
    let tanh = builder.add_op(CoreSemanticOp::Tanh, &[inner])?[0];
    let one = real_constant_like(builder, x, 1.0, role, GELU_TANH_FAMILY_ID, "GeluTanh")?;
    let gate = builder.add_op(CoreSemanticOp::Add, &[one, tanh])?[0];
    let tanh_square = builder.add_op(CoreSemanticOp::Mul, &[tanh, tanh])?[0];
    let sech_square = builder.add_op(CoreSemanticOp::Sub, &[one, tanh_square])?[0];
    let triple_cubic = real_constant_like(
        builder,
        x,
        3.0 * GELU_TANH_CUBIC,
        role,
        GELU_TANH_FAMILY_ID,
        "GeluTanh",
    )?;
    let slope_term = builder.add_op(CoreSemanticOp::Mul, &[square, triple_cubic])?[0];
    let slope = builder.add_op(CoreSemanticOp::Add, &[one, slope_term])?[0];
    let inner_slope = builder.add_op(CoreSemanticOp::Mul, &[slope, scale])?[0];
    let chain = builder.add_op(CoreSemanticOp::Mul, &[sech_square, inner_slope])?[0];
    let tail = builder.add_op(CoreSemanticOp::Mul, &[x, chain])?[0];
    let sum = builder.add_op(CoreSemanticOp::Add, &[gate, tail])?[0];
    let half = real_constant_like(builder, x, 0.5, role, GELU_TANH_FAMILY_ID, "GeluTanh")?;
    Ok(builder.add_op(CoreSemanticOp::Mul, &[sum, half])?[0])
}

/// Build the real constant `value` shaped like `anchor`.
fn real_constant_like(
    builder: &mut SemanticProgramBuilder,
    anchor: ProgramValue,
    value: f64,
    role: SemanticAdRuleRole,
    family_id: &'static str,
    op_name: &str,
) -> Result<ProgramValue, SemanticAdError> {
    let metadata = builder.value_metadata(anchor)?.clone();
    let dtype = metadata.dtype();
    let bytes = match dtype {
        DType::F32 => (value as f32).to_le_bytes().to_vec(),
        DType::F64 => value.to_le_bytes().to_vec(),
        _ => {
            return Err(unsupported(
                family_id,
                role,
                format!("{op_name} requires F32 or F64, got {dtype:?}"),
            ))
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
                return Err(unsupported(
                    family_id,
                    role,
                    format!("{op_name} input extent on axis {axis} is unknown"),
                ));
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

fn unsupported(
    family_id: &'static str,
    role: SemanticAdRuleRole,
    message: impl Into<String>,
) -> SemanticAdError {
    SemanticAdError::Unsupported {
        family_id,
        role,
        message: message.into(),
    }
}

#[derive(Debug)]
struct SiluAdRule;

impl SemanticLinearizeRule for SiluAdRule {
    fn family_id(&self) -> &'static str {
        SILU_FAMILY_ID
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let tangent = match request.tangent_inputs()[0] {
            AdValue::Absent => AdValue::Absent,
            AdValue::Value(tangent) => {
                let x = request.primal_inputs()[0];
                let gradient = silu_gradient(builder, x, SemanticAdRuleRole::Linearize)?;
                AdValue::Value(builder.add_op(CoreSemanticOp::Mul, &[tangent, gradient])?[0])
            }
        };
        Ok(SemanticLinearizeResult::new([tangent], []))
    }
}

impl SemanticLinearTransposeRule for SiluAdRule {
    fn family_id(&self) -> &'static str {
        SILU_FAMILY_ID
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::input(0)
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let cotangent = if request.active_inputs()[0] {
            silu_vjp(
                builder,
                request.primal_input_value(0)?,
                request.cotangent_outputs()[0],
                SemanticAdRuleRole::LinearTranspose,
            )?
        } else {
            AdValue::Absent
        };
        Ok([cotangent].into())
    }
}

impl SemanticPrimalVjpRule for SiluAdRule {
    fn family_id(&self) -> &'static str {
        SILU_FAMILY_ID
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::input(0)
    }

    fn primal_vjp(
        &self,
        request: SemanticPrimalVjpRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let cotangent = if request.active_inputs()[0] {
            silu_vjp(
                builder,
                request.primal_input_value(0)?,
                request.cotangent_outputs()[0],
                SemanticAdRuleRole::PrimalVjp,
            )?
        } else {
            AdValue::Absent
        };
        Ok([cotangent].into())
    }
}

fn silu_vjp(
    builder: &mut SemanticProgramBuilder,
    x: ProgramValue,
    cotangent: AdValue,
    role: SemanticAdRuleRole,
) -> Result<AdValue, SemanticAdError> {
    let AdValue::Value(cotangent) = cotangent else {
        return Ok(AdValue::Absent);
    };
    let gradient = silu_gradient(builder, x, role)?;
    Ok(AdValue::Value(
        builder.add_op(CoreSemanticOp::Mul, &[cotangent, gradient])?[0],
    ))
}

/// `silu'(x) = s + x * (s * c)` computed with bounded exponentials so neither
/// `exp(-x)` overflows on large negative inputs (preventing `0`/`NaN` in higher
/// derivatives) nor `1 - sigmoid(x)` cancels on large positive inputs:
/// `a = exp(-max(-x, 0))`, `b = exp(-max(x, 0))`, `d = a + b`,
/// `s = a / d`, `c = b / d`.
fn silu_gradient(
    builder: &mut SemanticProgramBuilder,
    x: ProgramValue,
    role: SemanticAdRuleRole,
) -> Result<ProgramValue, SemanticAdError> {
    let zero = real_constant_like(builder, x, 0.0, role, SILU_FAMILY_ID, "Silu")?;
    let neg_x = builder.add_op(CoreSemanticOp::Neg, &[x])?[0];
    let max_neg = builder.add_op(CoreSemanticOp::Maximum, &[neg_x, zero])?[0];
    let neg_max_neg = builder.add_op(CoreSemanticOp::Neg, &[max_neg])?[0];
    let a = builder.add_op(CoreSemanticOp::Exp, &[neg_max_neg])?[0];
    let max_pos = builder.add_op(CoreSemanticOp::Maximum, &[x, zero])?[0];
    let neg_max_pos = builder.add_op(CoreSemanticOp::Neg, &[max_pos])?[0];
    let b = builder.add_op(CoreSemanticOp::Exp, &[neg_max_pos])?[0];
    let denom = builder.add_op(CoreSemanticOp::Add, &[a, b])?[0];
    let s = builder.add_op(CoreSemanticOp::Div, &[a, denom])?[0];
    let c = builder.add_op(CoreSemanticOp::Div, &[b, denom])?[0];
    let sc = builder.add_op(CoreSemanticOp::Mul, &[s, c])?[0];
    let x_sc = builder.add_op(CoreSemanticOp::Mul, &[x, sc])?[0];
    Ok(builder.add_op(CoreSemanticOp::Add, &[s, x_sc])?[0])
}
