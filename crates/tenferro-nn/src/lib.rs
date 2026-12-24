//! Neural-network operations for tenferro, as out-of-tree extension ops.
//!
//! This crate uses only the public tenferro API (`tenferro_runtime::extension`
//! and `tenferro_tensor`); it is the first consumer of
//! `ExtensionOp::fusible_elementwise_body` (tenferro-rs#3181, decision D4;
//! spec `docs/spec/extension-op.md` Section 4 in tenferro-rs).
//!
//! The first op is [`gelu_tanh`], the tanh approximation of GELU,
//! `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`, exposed across the
//! direct concrete ([`NnOps`]), traced ([`TracedNnOps`] / [`gelu_tanh`]), and
//! eager ([`EagerNnOps`]) layers as one semantic node ([`GeluTanh`]). Its body
//! is built by one constructor, [`gelu_tanh_body`], which serves both paths:
//!
//! - the standalone kernel (direct [`NnOps::gelu_tanh`] and the extension
//!   runtime in [`runtime`]): forwards to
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
//! derivative over core ops, so the direct, untracked eager, tracked eager,
//! trace, and AD paths match the core `gelu_tanh` op.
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
mod lowering;
pub use ad::semantic_ad_rules;

use std::any::Any;
use std::hash::Hasher;
use std::sync::{Arc, LazyLock};

use computegraph::graph::GraphBuilder;
use computegraph::types::ValueRef;
use tenferro_ad::{EagerSession, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    execute_fusible_body, ExtensionAliasDeclaration, ExtensionEffectDeclaration,
    ExtensionLoweringResult, ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::{DType, StdTensorOp, SymDim, TracedTensor};
use tenferro_tensor::backend::{ElementwiseFusionInst, ElementwiseFusionOp, ElementwiseFusionPlan};
use tenferro_tensor::{AsView, Engine, Tensor};

/// Stable family identifier of [`GeluTanh`] (spec Section 5 format).
///
/// # Examples
///
/// ```
/// use tenferro_runtime::extension::ExtensionOp;
/// assert_eq!(tenferro_nn::GeluTanh.family_id(), tenferro_nn::GELU_TANH_FAMILY_ID);
/// ```
pub const GELU_TANH_FAMILY_ID: &str = "tenferro-nn.gelu_tanh.v1";

/// Stable family identifier of [`Silu`] (spec Section 5 format).
///
/// # Examples
///
/// ```
/// use tenferro_runtime::extension::ExtensionOp;
/// assert_eq!(tenferro_nn::Silu.family_id(), tenferro_nn::SILU_FAMILY_ID);
/// ```
pub const SILU_FAMILY_ID: &str = "tenferro-nn.silu.v1";

const GELU_TANH: &str = "tenferro_nn::gelu_tanh";
const SILU: &str = "tenferro_nn::silu";

/// Shared `ExtensionOp` handle for [`GeluTanh`] so traced and eager calls
/// reuse one allocation instead of boxing the zero-sized marker per call.
static GELU_TANH_OP: LazyLock<Arc<dyn ExtensionOp>> = LazyLock::new(|| Arc::new(GeluTanh));

/// Shared `ExtensionOp` handle for [`Silu`] so traced and eager calls
/// reuse one allocation instead of boxing the zero-sized marker per call.
static SILU_OP: LazyLock<Arc<dyn ExtensionOp>> = LazyLock::new(|| Arc::new(Silu));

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

/// The one constructor of the `silu` elementwise body.
///
/// Returns `None` for dtypes other than `F32` and `F64`.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::DType;
/// let body = tenferro_nn::silu_body(DType::F64).expect("f64 is supported");
/// assert_eq!(body.input_count(), 1);
/// assert_eq!(body.outputs(), &[1]);
/// assert!(tenferro_nn::silu_body(DType::I64).is_none());
/// ```
pub fn silu_body(dtype: DType) -> Option<ElementwiseFusionPlan> {
    matches!(dtype, DType::F32 | DType::F64).then(|| {
        ElementwiseFusionPlan::new(
            dtype,
            1,
            vec![1],
            vec![ElementwiseFusionInst::new(
                ElementwiseFusionOp::Silu,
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
        Arc::clone(&GELU_TANH_OP)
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

    /// Lowers to primitive standard ops (`Constant`, `BroadcastInDim`, `Mul`,
    /// `Add`, `Tanh`) in the op order of the core `GeluTanh` lowering, so a
    /// peer lowerer such as `tenferro-xla` can compile the node. Symbolic
    /// input shapes return `Unsupported`.
    fn lower_to_standard_ops(
        &self,
        builder: &mut GraphBuilder<StdTensorOp>,
        inputs: &[ValueRef<StdTensorOp>],
        input_dtypes: &[DType],
        input_shapes: &[&[SymDim]],
    ) -> ExtensionLoweringResult {
        lowering::lower_gelu_tanh(builder, inputs, input_dtypes, input_shapes)
    }
}

/// `silu` (`x / (1 + exp(-x))`) as an [`ExtensionOp`]: one input, one output
/// of the same dtype and shape; defined for `F32` and `F64`.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::DType;
/// use tenferro_runtime::extension::ExtensionOp;
/// let op = tenferro_nn::Silu;
/// assert_eq!((op.input_count(), op.output_count()), (1, 1));
/// assert!(op.fusible_elementwise_body(DType::F64).is_some());
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Silu;

impl ExtensionOp for Silu {
    fn family_id(&self) -> &'static str {
        SILU_FAMILY_ID
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write_u8(1);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::clone(&SILU_OP)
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
        if silu_body(dtype).is_none() {
            return Err(tenferro_tensor::Error::unsupported_dtype(
                SILU,
                dtype,
                "silu is defined for F32 and F64",
            ));
        }
        Ok(vec![(dtype, ctx.input_shape(0)?.to_vec())])
    }

    fn fusible_elementwise_body(&self, dtype: DType) -> Option<ElementwiseFusionPlan> {
        silu_body(dtype)
    }

    fn lower_to_standard_ops(
        &self,
        builder: &mut GraphBuilder<StdTensorOp>,
        inputs: &[ValueRef<StdTensorOp>],
        input_dtypes: &[DType],
        input_shapes: &[&[SymDim]],
    ) -> ExtensionLoweringResult {
        lowering::lower_silu(builder, inputs, input_dtypes, input_shapes)
    }
}

/// Trace `silu(x) = x / (1 + exp(-x))`.
///
/// The result is one [`Silu`] extension node. Executing it requires the
/// module from [`silu_runtime::extension_module`] on the runtime.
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
/// let x = trace.input_concrete_shape(DType::F64, &[4])?;
/// let y = tenferro_nn::silu(&x)?;
/// assert_eq!(y.dtype(), DType::F64);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn silu(x: &TracedTensor) -> Result<TracedTensor> {
    let mut outputs = tenferro_runtime::extension::apply(Arc::clone(&SILU_OP), &[x])?;
    let actual = outputs.len();
    match (outputs.pop(), actual) {
        (Some(y), 1) => Ok(y),
        _ => Err(Error::OutputCount {
            op: SILU,
            expected: 1,
            actual,
        }),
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
    let mut outputs = tenferro_runtime::extension::apply(Arc::clone(&GELU_TANH_OP), &[x])?;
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

/// Concrete (direct) neural-network operations on tensors.
///
/// Implemented for every [`AsView`] type (`Tensor`, `TensorRead`,
/// `TypedTensor`, views). Evaluates [`GeluTanh`] through the same
/// [`gelu_tanh_body`] constructor that the trace planner splices, so the
/// direct and traced paths are bit-identical.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::CpuEngine;
/// use tenferro_nn::NnOps;
/// use tenferro_tensor::Tensor;
///
/// let x = Tensor::from_vec_col_major(vec![3], vec![-1.0_f64, 0.0, 1.0])?;
/// let mut engine = CpuEngine::serial();
/// let y = x.gelu_tanh(&mut engine)?;
/// let values = y.as_slice::<f64>()?;
/// assert_eq!(values[1], 0.0);
/// assert!((values[2] - 0.8411919906082768).abs() < 1e-15);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait NnOps: AsView {
    /// Elementwise GELU tanh approximation:
    /// `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))` for `F32`/`F64`.
    ///
    /// # Errors
    ///
    /// Returns a typed tensor error for an unsupported dtype or backend
    /// execution failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_nn::NnOps;
    /// use tenferro_tensor::Tensor;
    ///
    /// let x = Tensor::from_vec_col_major(vec![2], vec![0.0_f64, 1.0])?;
    /// let y = x.gelu_tanh(&mut CpuEngine::serial())?;
    /// assert_eq!(y.as_slice::<f64>()?[0], 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn gelu_tanh(&self, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;

    /// Elementwise SiLU (`x / (1 + exp(-x))`) for `F32`/`F64`.
    ///
    /// # Errors
    ///
    /// Returns a typed tensor error for an unsupported dtype or backend
    /// execution failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_nn::NnOps;
    /// use tenferro_tensor::Tensor;
    ///
    /// let x = Tensor::from_vec_col_major(vec![2], vec![0.0_f64, 1.0])?;
    /// let y = x.silu(&mut CpuEngine::serial())?;
    /// assert_eq!(y.as_slice::<f64>()?[0], 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn silu(&self, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
}

impl<X: AsView + ?Sized> NnOps for X {
    fn gelu_tanh(&self, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        let mut outputs = execute_fusible_body(&GeluTanh, &[self.as_read()], engine)?;
        outputs.pop().ok_or_else(|| {
            tenferro_tensor::Error::runtime_state(
                GELU_TANH,
                "gelu_tanh extension produced no output",
            )
        })
    }

    fn silu(&self, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        let mut outputs = execute_fusible_body(&Silu, &[self.as_read()], engine)?;
        outputs.pop().ok_or_else(|| {
            tenferro_tensor::Error::runtime_state(SILU, "silu extension produced no output")
        })
    }
}

/// Traced neural-network operations on [`TracedTensor`].
///
/// Each call records one [`GeluTanh`] extension node.
///
/// # Examples
///
/// ```
/// use tenferro_nn::TracedNnOps;
/// use tenferro_runtime::{DType, TraceContext};
///
/// let trace = TraceContext::new();
/// let x = trace.input_concrete_shape(DType::F64, &[4])?;
/// let y = TracedNnOps::gelu_tanh(&x)?;
/// assert_eq!(y.dtype(), DType::F64);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait TracedNnOps {
    /// Trace [`GeluTanh`] on `self`.
    ///
    /// # Errors
    ///
    /// [`Error::Runtime`] when the graph rejects the node (for example an
    /// unsupported dtype).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_nn::TracedNnOps;
    /// use tenferro_runtime::{DType, TraceContext};
    ///
    /// let trace = TraceContext::new();
    /// let x = trace.input_concrete_shape(DType::F32, &[2])?;
    /// let y = TracedNnOps::gelu_tanh(&x)?;
    /// assert_eq!(y.dtype(), DType::F32);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn gelu_tanh(&self) -> Result<TracedTensor>;

    /// Trace [`Silu`] on `self`.
    ///
    /// # Errors
    ///
    /// [`Error::Runtime`] when the graph rejects the node (for example an
    /// unsupported dtype).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_nn::TracedNnOps;
    /// use tenferro_runtime::{DType, TraceContext};
    ///
    /// let trace = TraceContext::new();
    /// let x = trace.input_concrete_shape(DType::F64, &[2])?;
    /// let y = TracedNnOps::silu(&x)?;
    /// assert_eq!(y.dtype(), DType::F64);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn silu(&self) -> Result<TracedTensor>;
}

impl TracedNnOps for TracedTensor {
    fn gelu_tanh(&self) -> Result<TracedTensor> {
        gelu_tanh(self)
    }

    fn silu(&self) -> Result<TracedTensor> {
        silu(self)
    }
}

/// Eager neural-network operations on [`EagerSession`].
///
/// Executes [`GeluTanh`] on the session's engine and records it for AD when
/// the input requires gradients or trace capture is active. The runtime must
/// carry [`semantic_ad_rules`] for reverse-mode AD; execution installs the
/// CPU extension module on first use when needed.
///
/// # Examples
///
/// ```
/// use tenferro_ad::EagerRuntime;
/// use tenferro_cpu::CpuEngine;
/// use tenferro_nn::EagerNnOps;
/// use tenferro_tensor::Tensor;
///
/// let runtime = EagerRuntime::new()?;
/// let x = runtime.constant_from(Tensor::from_vec_col_major(vec![2], vec![0.0_f64, 1.0])?)?;
/// let y = runtime.with_eager_session(&mut CpuEngine::serial(), |s| EagerNnOps::gelu_tanh(s, &x))?;
/// assert_eq!(y.value()?.as_slice::<f64>()?[0], 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait EagerNnOps {
    /// Elementwise GELU tanh approximation inside an eager session.
    ///
    /// # Errors
    ///
    /// Returns a context mismatch, an unsupported dtype or backend, or a
    /// backend execution error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::EagerRuntime;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_nn::EagerNnOps;
    /// use tenferro_tensor::Tensor;
    ///
    /// let runtime = EagerRuntime::new()?;
    /// let x = runtime.constant_from(Tensor::from_vec_col_major(vec![2], vec![0.0_f64, 1.0])?)?;
    /// let y = runtime.with_eager_session(&mut CpuEngine::serial(), |s| EagerNnOps::gelu_tanh(s, &x))?;
    /// assert!((y.value()?.as_slice::<f64>()?[1] - 0.8411919906082768).abs() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn gelu_tanh(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor>;

    /// Elementwise SiLU (`x / (1 + exp(-x))`) inside an eager session.
    ///
    /// # Errors
    ///
    /// Returns a context mismatch, an unsupported dtype or backend, or a
    /// backend execution error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::EagerRuntime;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_nn::EagerNnOps;
    /// use tenferro_tensor::Tensor;
    ///
    /// let runtime = EagerRuntime::new()?;
    /// let x = runtime.constant_from(Tensor::from_vec_col_major(vec![2], vec![0.0_f64, 1.0])?)?;
    /// let y = runtime.with_eager_session(&mut CpuEngine::serial(), |s| EagerNnOps::silu(s, &x))?;
    /// assert!((y.value()?.as_slice::<f64>()?[1] - 0.7310585786300049).abs() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn silu(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor>;
}

fn missing_extension_module(error: &tenferro_ad::Error) -> bool {
    error.to_string().contains("missing extension module")
}

fn eager_extension_module(
    target: tenferro_ad::extension::EagerExtensionTarget,
) -> tenferro_runtime::Result<Arc<dyn tenferro_runtime::ExtensionModule>> {
    match target.backend_kind() {
        tenferro_ad::extension::EagerExtensionBackendKind::Cpu => {
            runtime::extension_module::<CpuEngine>(target.into_engine_id()).map_err(|source| {
                tenferro_runtime::Error::runtime_state_source(
                    GELU_TANH,
                    tenferro_runtime::ErrorPhase::Execution,
                    source,
                )
            })
        }
        other => Err(tenferro_runtime::Error::unsupported(
            GELU_TANH,
            tenferro_runtime::ErrorPhase::Execution,
            format!("tenferro-nn eager execution does not yet support backend {other:?}"),
        )),
    }
}

fn eager_silu_extension_module(
    target: tenferro_ad::extension::EagerExtensionTarget,
) -> tenferro_runtime::Result<Arc<dyn tenferro_runtime::ExtensionModule>> {
    match target.backend_kind() {
        tenferro_ad::extension::EagerExtensionBackendKind::Cpu => {
            silu_runtime::extension_module::<CpuEngine>(target.into_engine_id()).map_err(|source| {
                tenferro_runtime::Error::runtime_state_source(
                    SILU,
                    tenferro_runtime::ErrorPhase::Execution,
                    source,
                )
            })
        }
        other => Err(tenferro_runtime::Error::unsupported(
            SILU,
            tenferro_runtime::ErrorPhase::Execution,
            format!("tenferro-nn eager execution does not yet support backend {other:?}"),
        )),
    }
}

impl EagerNnOps for EagerSession<'_> {
    fn gelu_tanh(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor> {
        // Validate that `input` belongs to this session's runtime before
        // taking the fast `apply_eager` path (which avoids per-call module
        // construction and double snapshot validation once installed).
        let _ = self.detach(input)?;
        let mut outputs = match tenferro_ad::extension::apply_eager(
            self.engine(),
            Arc::clone(&GELU_TANH_OP),
            &[input],
        ) {
            Ok(outputs) => outputs,
            Err(error) if missing_extension_module(&error) => {
                tenferro_ad::extension::apply_eager_with_targeted_extension_in_session(
                    self,
                    Arc::clone(&GELU_TANH_OP),
                    &[input],
                    eager_extension_module,
                )?
            }
            Err(error) => return Err(error),
        };
        match (outputs.pop(), outputs.len()) {
            (Some(output), 0) => Ok(output),
            _ => Err(tenferro_ad::Error::runtime_state(
                GELU_TANH,
                tenferro_runtime::ErrorPhase::Execution,
                "gelu_tanh extension declares exactly one output",
            )),
        }
    }

    fn silu(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor> {
        let _ = self.detach(input)?;
        let mut outputs = match tenferro_ad::extension::apply_eager(
            self.engine(),
            Arc::clone(&SILU_OP),
            &[input],
        ) {
            Ok(outputs) => outputs,
            Err(error) if missing_extension_module(&error) => {
                tenferro_ad::extension::apply_eager_with_targeted_extension_in_session(
                    self,
                    Arc::clone(&SILU_OP),
                    &[input],
                    eager_silu_extension_module,
                )?
            }
            Err(error) => return Err(error),
        };
        match (outputs.pop(), outputs.len()) {
            (Some(output), 0) => Ok(output),
            _ => Err(tenferro_ad::Error::runtime_state(
                SILU,
                tenferro_runtime::ErrorPhase::Execution,
                "silu extension declares exactly one output",
            )),
        }
    }
}

/// Extension runtime of the ops in this crate.
///
/// The standalone kernel of [`GeluTanh`] forwards to
/// `tenferro_runtime::extension::execute_fusible_body`, so it evaluates
/// exactly the body that the planner splices.
pub mod runtime {
    use tenferro_runtime::extension::{
        define_extension_runtime, execute_fusible_body, ExtensionCacheStore,
    };
    use tenferro_runtime::{Tensor, TensorRead};
    use tenferro_tensor::Engine;

    use super::{GeluTanh, GELU_TANH_FAMILY_ID};

    // `define_extension_runtime!` invokes `borrowed_engine_supported::<B>(&self.op)`.
    #[allow(clippy::extra_unused_type_parameters)]
    fn borrowed_engine_supported<B: Engine + 'static>(_op: &GeluTanh) -> bool {
        true
    }

    fn execute_gelu_tanh(
        op: &GeluTanh,
        engine: &mut dyn Engine,
        _caches: &mut ExtensionCacheStore,
        inputs: &[TensorRead<'_>],
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        execute_fusible_body(op, inputs, engine)
    }

    define_extension_runtime! {
        runtime = GeluTanhRuntime,
        family_id = GELU_TANH_FAMILY_ID,
        op_type = GeluTanh,
        execute_on_borrowed_engine = execute_gelu_tanh,
        borrowed_engine_supported = borrowed_engine_supported,
    }
}

/// Extension runtime for [`Silu`].
///
/// The standalone kernel forwards to
/// `tenferro_runtime::extension::execute_fusible_body`, so it evaluates
/// exactly the body that the planner splices.
pub mod silu_runtime {
    use tenferro_runtime::extension::{
        define_extension_runtime, execute_fusible_body, ExtensionCacheStore,
    };
    use tenferro_runtime::{Tensor, TensorRead};
    use tenferro_tensor::Engine;

    use super::{Silu, SILU_FAMILY_ID};

    #[allow(clippy::extra_unused_type_parameters)]
    fn borrowed_engine_supported<B: Engine + 'static>(_op: &Silu) -> bool {
        true
    }

    fn execute_silu(
        op: &Silu,
        engine: &mut dyn Engine,
        _caches: &mut ExtensionCacheStore,
        inputs: &[TensorRead<'_>],
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        execute_fusible_body(op, inputs, engine)
    }

    define_extension_runtime! {
        runtime = SiluRuntime,
        family_id = SILU_FAMILY_ID,
        op_type = Silu,
        execute_on_borrowed_engine = execute_silu,
        borrowed_engine_supported = borrowed_engine_supported,
    }
}
