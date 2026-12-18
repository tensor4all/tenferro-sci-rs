//! Neural-network operations for tenferro, as out-of-tree extension ops.
//!
//! This crate uses only the public tenferro API (`tenferro_runtime::extension`
//! and `tenferro_tensor`); it is the first consumer of
//! `ExtensionOp::fusible_elementwise_body` (tenferro-rs#3181, decision D4;
//! spec `docs/spec/extension-op.md` Section 4 in tenferro-rs).
//!
//! The first op is [`gelu_tanh`], the tanh approximation of GELU,
//! `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`. It is one semantic node
//! ([`GeluTanh`]). Its body is built by one constructor,
//! [`gelu_tanh_body`], which serves both paths:
//!
//! - the standalone kernel: the extension runtime in [`runtime`] forwards to
//!   `tenferro_runtime::extension::execute_fusible_body`, which evaluates the
//!   body;
//! - the splice: [`GeluTanh::fusible_elementwise_body`] returns the same body,
//!   so the native planner may fold the op into an adjacent elementwise region
//!   instead of dispatching it as its own command.
//!
//! The two results are therefore bit-identical.
//!
//! [`semantic_ad_rules`] registers the one semantic AD rule for [`GeluTanh`]:
//! it saves only the primal input `x` and emits the tanh-approximation
//! derivative over core ops, so the trace, AD, eager and tracked eager paths
//! match the core `gelu_tanh` op.
//!
//! # Examples
//!
//! ```
//! use tenferro_cpu::CpuEngine;
//! use tenferro_runtime::{
//!     DType, ExecutionEngine, GraphCompiler, Runtime, Tensor, TensorRead, TraceContext,
//! };
//!
//! let engine = CpuEngine::serial();
//! let engine_id = tenferro_cpu::runtime_engine_id()?;
//! let mut builder = Runtime::builder();
//! builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
//! builder.install_extension_module(tenferro_nn::runtime::extension_module::<CpuEngine>(engine_id)?)?;
//! let runtime = builder.build()?;
//!
//! let trace = TraceContext::new();
//! let x = trace.input_concrete_shape(DType::F64, &[3])?;
//! let y = tenferro_nn::gelu_tanh(&x)?;
//! let program = GraphCompiler::new().compile(&[&y], &[&x])?;
//!
//! let mut engine = engine;
//! let input = Tensor::from_vec_col_major(vec![3], vec![-1.0_f64, 0.0, 1.0])?;
//! let reads = [TensorRead::from_tensor(&input)];
//! let prepared = runtime.prepare(&program, &reads, &[engine.target()])?;
//! let out = runtime.run(&mut [&mut engine], &prepared, &reads)?.remove(0).into_tensor(&mut engine)?;
//! let values = out.as_slice::<f64>()?;
//! assert_eq!(values[1], 0.0);
//! assert!((values[2] - 0.8411919906082768).abs() < 1e-15);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![deny(missing_docs)]

mod ad;
pub use ad::semantic_ad_rules;

use std::any::Any;
use std::hash::Hasher;
use std::sync::Arc;

use tenferro_runtime::extension::{
    ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::{DType, SymDim, TracedTensor};
use tenferro_tensor::backend::{ElementwiseFusionInst, ElementwiseFusionOp, ElementwiseFusionPlan};

/// Stable family identifier of [`GeluTanh`] (spec Section 5 format).
///
/// # Examples
///
/// ```
/// use tenferro_runtime::extension::ExtensionOp;
/// assert_eq!(tenferro_nn::GeluTanh.family_id(), tenferro_nn::GELU_TANH_FAMILY_ID);
/// ```
pub const GELU_TANH_FAMILY_ID: &str = "tenferro-nn.gelu_tanh.v1";

const GELU_TANH: &str = "tenferro_nn::gelu_tanh";

/// Errors of the public `tenferro-nn` API.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{DType, TraceContext};
/// let trace = TraceContext::new();
/// let x = trace.input_concrete_shape(DType::I64, &[2])?;
/// let err = tenferro_nn::gelu_tanh(&x).unwrap_err();
/// assert!(matches!(err, tenferro_nn::Error::Runtime(_)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The traced graph rejected the operation (for example an unsupported
    /// input dtype, reported by shape inference).
    #[error(transparent)]
    Runtime(#[from] tenferro_runtime::Error),
    /// The extension produced a different number of outputs than it declares.
    #[error("{op}: expected {expected} output(s), got {actual}")]
    OutputCount {
        /// Operation name.
        op: &'static str,
        /// Declared output count.
        expected: usize,
        /// Outputs actually returned.
        actual: usize,
    },
}

/// Result alias of the `tenferro-nn` API.
pub type Result<T> = std::result::Result<T, Error>;

/// The one constructor of the `gelu_tanh` elementwise body.
///
/// Returns `None` for dtypes other than `F32` and `F64`. The body is a single
/// core `GeluTanh` instruction: the core elementwise program carries no
/// scalar constants, so the `0.044715` and `sqrt(2/pi)` of the formula live in
/// the core op (spec Section 4, last paragraph of "Fusible elementwise body").
///
/// # Examples
///
/// ```
/// use tenferro_runtime::DType;
/// let body = tenferro_nn::gelu_tanh_body(DType::F64).expect("f64 is supported");
/// assert_eq!(body.input_count(), 1);
/// assert_eq!(body.outputs(), &[1]);
/// assert!(tenferro_nn::gelu_tanh_body(DType::I64).is_none());
/// ```
pub fn gelu_tanh_body(dtype: DType) -> Option<ElementwiseFusionPlan> {
    matches!(dtype, DType::F32 | DType::F64).then(|| {
        ElementwiseFusionPlan::new(
            dtype,
            1,
            vec![1],
            vec![ElementwiseFusionInst::new(
                ElementwiseFusionOp::GeluTanh,
                vec![0],
            )],
        )
    })
}

/// `gelu_tanh` as an [`ExtensionOp`]: one input, one output of the same dtype
/// and shape; defined for `F32` and `F64`.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::DType;
/// use tenferro_runtime::extension::ExtensionOp;
/// let op = tenferro_nn::GeluTanh;
/// assert_eq!((op.input_count(), op.output_count()), (1, 1));
/// assert!(op.fusible_elementwise_body(DType::F32).is_some());
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GeluTanh;

impl ExtensionOp for GeluTanh {
    fn family_id(&self) -> &'static str {
        GELU_TANH_FAMILY_ID
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write_u8(0);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(*self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1
    }

    fn output_count(&self) -> usize {
        1
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        let dtype = ctx.input_dtype(0)?;
        if gelu_tanh_body(dtype).is_none() {
            return Err(tenferro_tensor::Error::unsupported_dtype(
                GELU_TANH,
                dtype,
                "gelu_tanh is defined for F32 and F64",
            ));
        }
        Ok(vec![(dtype, ctx.input_shape(0)?.to_vec())])
    }

    fn fusible_elementwise_body(&self, dtype: DType) -> Option<ElementwiseFusionPlan> {
        gelu_tanh_body(dtype)
    }
}

/// Trace `gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`.
///
/// The result is one [`GeluTanh`] extension node. Executing it requires the
/// module from [`runtime::extension_module`] on the runtime.
///
/// # Errors
///
/// [`Error::Runtime`] when the graph rejects the node (for example an input
/// dtype other than `F32`/`F64`).
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{DType, TraceContext};
/// let trace = TraceContext::new();
/// let x = trace.input_concrete_shape(DType::F32, &[4])?;
/// let y = tenferro_nn::gelu_tanh(&x)?;
/// assert_eq!(y.dtype(), DType::F32);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn gelu_tanh(x: &TracedTensor) -> Result<TracedTensor> {
    let mut outputs = tenferro_runtime::extension::apply(Arc::new(GeluTanh), &[x])?;
    let actual = outputs.len();
    match (outputs.pop(), actual) {
        (Some(y), 1) => Ok(y),
        _ => Err(Error::OutputCount {
            op: GELU_TANH,
            expected: 1,
            actual,
        }),
    }
}

/// Extension runtime of the ops in this crate.
///
/// The standalone kernel of [`GeluTanh`] forwards to
/// `tenferro_runtime::extension::execute_fusible_body`, so it evaluates
/// exactly the body that the planner splices.
pub mod runtime {
    use tenferro_runtime::extension::{define_extension_runtime, execute_fusible_body};
    use tenferro_runtime::{ExtensionExecutionContext, Tensor, TensorRead};
    use tenferro_tensor::Engine;

    use super::{GeluTanh, GELU_TANH_FAMILY_ID};

    fn execute_gelu_tanh<B: Engine + ?Sized>(
        op: &GeluTanh,
        inputs: &[TensorRead<'_>],
        context: &mut ExtensionExecutionContext<'_, B>,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        execute_fusible_body(op, inputs, context.backend_mut())
    }

    define_extension_runtime! {
        runtime = GeluTanhRuntime,
        family_id = GELU_TANH_FAMILY_ID,
        op_type = GeluTanh,
        execute_reads = execute_gelu_tanh,
    }
}
