//! Standard-op lowering of the NN extensions (tenferro-rs#3183, decision D6
//! of tenferro-rs#3181).
//!
//! A peer lowerer such as `tenferro-xla` cannot run an extension runtime; it
//! calls [`ExtensionOp::lower_to_standard_ops`](tenferro_runtime::extension::ExtensionOp::lower_to_standard_ops)
//! and lowers the returned standard graph instead. The NN extensions lower to
//! *primitive* standard ops only (`Constant`, `BroadcastInDim`, `Mul`, `Add`,
//! `Tanh`, `Neg`, `Maximum`, `Exp`, `Div`), never to the core activation ops
//! of tenferro-rs#3144, which are removed in M4.

use computegraph::graph::GraphBuilder;
use computegraph::types::{OperationRole, ValueRef};
use tenferro_runtime::extension::{
    ExtensionLoweringError, ExtensionLoweringResult, ExtensionStandardLowering, SymDim,
};
use tenferro_runtime::{DType, DimExpr, StdTensorOp};

/// `0.044715`, the cubic coefficient of the GELU tanh approximation.
pub(crate) const GELU_TANH_CUBIC: f64 = 0.044_715;

/// `sqrt(2 / pi)`, the inner scale of the GELU tanh approximation.
pub(crate) const SQRT_2_OVER_PI: f64 =
    std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2;

type Value = ValueRef<StdTensorOp>;

/// Graph builder helper: one op, one output.
struct Emit<'a> {
    builder: &'a mut GraphBuilder<StdTensorOp>,
    dtype: DType,
    shape: Vec<usize>,
}

impl Emit<'_> {
    fn op(&mut self, op: StdTensorOp, inputs: Vec<Value>) -> Value {
        let outputs = self
            .builder
            .add_operation(op, inputs, OperationRole::Primary);
        ValueRef::Local(outputs[0])
    }

    fn binary(&mut self, op: StdTensorOp, lhs: &Value, rhs: &Value) -> Value {
        self.op(op, vec![lhs.clone(), rhs.clone()])
    }

    /// `value` of the lowering dtype, broadcast to the input shape: one
    /// `Constant` plus one `BroadcastInDim` (none for a rank-0 input), so the
    /// operands of the following binary op already match.
    fn splat(&mut self, value: f64) -> Value {
        let constant = match self.dtype {
            // The f32 constant is the f64 coefficient rounded once, like the
            // core op's f32 kernel.
            DType::F32 => StdTensorOp::constant(value as f32),
            _ => StdTensorOp::constant(value),
        };
        let scalar = self.op(constant, Vec::new());
        if self.shape.is_empty() {
            return scalar;
        }
        self.op(
            StdTensorOp::BroadcastInDim {
                shape: self.shape.iter().copied().map(DimExpr::Const).collect(),
                dims: Vec::new(),
            },
            vec![scalar],
        )
    }
}

/// The fixed-shape extents of `shape`, or `None` if any extent is symbolic.
fn concrete_shape(shape: &[SymDim]) -> Option<Vec<usize>> {
    shape.iter().map(SymDim::constant_value).collect()
}

/// Lower `gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`.
///
/// The op order is the one of `tenferro_runtime::composite::gelu_tanh` and of
/// the core `GeluTanh` StableHLO lowering in `tenferro-xla`:
/// `((x * (1 + tanh((x + (x * x * x) * c) * k))) * 0.5`, so the lowered graph
/// computes exactly what the core op lowers to.
///
/// Returns [`ExtensionStandardLowering::Unsupported`] for a symbolic input
/// shape; an arity mismatch or a dtype other than `F32`/`F64` is an error.
pub(crate) fn lower_gelu_tanh(
    builder: &mut GraphBuilder<StdTensorOp>,
    inputs: &[Value],
    input_dtypes: &[DType],
    input_shapes: &[&[SymDim]],
) -> ExtensionLoweringResult {
    let ([x], &[dtype], &[shape]) = (inputs, input_dtypes, input_shapes) else {
        return Err(ExtensionLoweringError::new(format!(
            "gelu_tanh extension expects 1 input, got values={}, dtypes={}, shapes={}",
            inputs.len(),
            input_dtypes.len(),
            input_shapes.len()
        )));
    };
    if !matches!(dtype, DType::F32 | DType::F64) {
        return Err(ExtensionLoweringError::new(format!(
            "gelu_tanh is defined for F32 and F64, got {dtype:?}"
        )));
    }
    let Some(shape) = concrete_shape(shape) else {
        return Ok(ExtensionStandardLowering::Unsupported);
    };

    let mut emit = Emit {
        builder,
        dtype,
        shape,
    };
    let square = emit.binary(StdTensorOp::Mul, x, x);
    let cube = emit.binary(StdTensorOp::Mul, &square, x);
    let cubic = emit.splat(GELU_TANH_CUBIC);
    let cube_term = emit.binary(StdTensorOp::Mul, &cube, &cubic);
    let polynomial = emit.binary(StdTensorOp::Add, x, &cube_term);
    let scale = emit.splat(SQRT_2_OVER_PI);
    let inner = emit.binary(StdTensorOp::Mul, &polynomial, &scale);
    let tanh = emit.op(StdTensorOp::Tanh, vec![inner]);
    let one = emit.splat(1.0);
    let gate = emit.binary(StdTensorOp::Add, &one, &tanh);
    let gated = emit.binary(StdTensorOp::Mul, x, &gate);
    let half = emit.splat(0.5);
    let output = emit.binary(StdTensorOp::Mul, &gated, &half);
    Ok(ExtensionStandardLowering::Lowered(vec![output]))
}

/// Lower `silu(x) = x * sigmoid(x)` to primitive standard ops using bounded
/// exponentials (`a = exp(-max(-x, 0))`, `b = exp(-max(x, 0))`,
/// `x * (a / (a + b))`) so representable negative-tail values (e.g. `f32 -89`)
/// are preserved without `exp(-x)` overflow.
///
/// Returns [`ExtensionStandardLowering::Unsupported`] for a symbolic input
/// shape; an arity mismatch or a dtype other than `F32`/`F64` is an error.
pub(crate) fn lower_silu(
    builder: &mut GraphBuilder<StdTensorOp>,
    inputs: &[Value],
    input_dtypes: &[DType],
    input_shapes: &[&[SymDim]],
) -> ExtensionLoweringResult {
    let ([x], &[dtype], &[shape]) = (inputs, input_dtypes, input_shapes) else {
        return Err(ExtensionLoweringError::new(format!(
            "silu extension expects 1 input, got values={}, dtypes={}, shapes={}",
            inputs.len(),
            input_dtypes.len(),
            input_shapes.len()
        )));
    };
    if !matches!(dtype, DType::F32 | DType::F64) {
        return Err(ExtensionLoweringError::new(format!(
            "silu is defined for F32 and F64, got {dtype:?}"
        )));
    }
    let Some(shape) = concrete_shape(shape) else {
        return Ok(ExtensionStandardLowering::Unsupported);
    };

    let mut emit = Emit {
        builder,
        dtype,
        shape,
    };
    let zero = emit.splat(0.0);
    let neg_x = emit.op(StdTensorOp::Neg, vec![x.clone()]);
    let max_neg = emit.binary(StdTensorOp::Maximum, &neg_x, &zero);
    let neg_max_neg = emit.op(StdTensorOp::Neg, vec![max_neg]);
    let a = emit.op(StdTensorOp::Exp, vec![neg_max_neg]);
    let max_pos = emit.binary(StdTensorOp::Maximum, x, &zero);
    let neg_max_pos = emit.op(StdTensorOp::Neg, vec![max_pos]);
    let b = emit.op(StdTensorOp::Exp, vec![neg_max_pos]);
    let denom = emit.binary(StdTensorOp::Add, &a, &b);
    let sig = emit.binary(StdTensorOp::Div, &a, &denom);
    let output = emit.binary(StdTensorOp::Mul, x, &sig);
    Ok(ExtensionStandardLowering::Lowered(vec![output]))
}
