//! Neural-network operations for tenferro, as out-of-tree extension ops.
//!
//! This crate uses only the public tenferro API (`tenferro_runtime::extension`
//! and `tenferro_tensor`); it is the first consumer of
//! `ExtensionOp::fusible_elementwise_body` (tenferro-rs#3181, decision D4;
//! spec `docs/spec/extension-op.md` Section 4 in tenferro-rs).
//!
//! The ops are [`gelu_tanh`] (`0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`)
//! and [`silu`] (`x * sigmoid(x)`), exposed across the direct concrete
//! ([`NnOps`]), traced ([`TracedNnOps`] / [`gelu_tanh`] / [`silu`]), and eager
//! ([`EagerNnOps`]) layers as single semantic nodes ([`GeluTanh`], [`Silu`]).
//! Each op's body is built by one constructor ([`gelu_tanh_body`],
//! [`silu_body`]), which serves both paths:
//!
//! - the standalone kernel (direct [`NnOps`] and the extension runtimes in
//!   [`runtime`] and [`silu_runtime`]): forwards to
//!   `tenferro_runtime::extension::execute_fusible_body`, which evaluates the
//!   body;
//! - the splice: `fusible_elementwise_body` returns the same body, so the
//!   native planner may fold the op into an adjacent elementwise region
//!   instead of dispatching it as its own command.
//!
//! The CPU backend in tenferro 0.19 executes regions containing these
//! activations per operation. The standalone and planned paths use the same
//! kernel. To execute both traced activations, install both runtime modules.
//!
//! [`semantic_ad_rules`] registers the semantic AD rules for both [`GeluTanh`]
//! and [`Silu`]: each saves only the primal input `x` and emits the derivative
//! over core semantic ops.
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
//! builder.install_extension_module(tenferro_nn::runtime::extension_module::<CpuEngine>(engine_id.clone())?)?;
//! builder.install_extension_module(tenferro_nn::silu_runtime::extension_module::<CpuEngine>(engine_id)?)?;
//! let runtime = builder.build()?;
//!
//! let trace = TraceContext::new();
//! let x = trace.input_concrete_shape(DType::F64, &[3])?;
//! let y = tenferro_nn::gelu_tanh(&x)?;
//! let z = tenferro_nn::silu(&x)?;
//! let program = GraphCompiler::new().compile(&[&y, &z], &[&x])?;
//!
//! let mut engine = engine;
//! let input = Tensor::from_vec_col_major(vec![3], vec![-1.0_f64, 0.0, 1.0])?;
//! let reads = [TensorRead::from_tensor(&input)];
//! let prepared = runtime.prepare(&program, &reads, &[engine.target()])?;
//! let mut outputs = runtime.run(&mut [&mut engine], &prepared, &reads)?;
//! let gelu = outputs.remove(0).into_tensor(&mut engine)?;
//! let silu = outputs.remove(0).into_tensor(&mut engine)?;
//! let values = gelu.as_slice::<f64>()?;
//! assert_eq!(values[1], 0.0);
//! assert!((values[2] - 0.8411919906082768).abs() < 1e-15);
//! assert!((silu.as_slice::<f64>()?[2] - 0.7310585786300049).abs() < 1e-15);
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
use tenferro_tensor::fusible::{FusibleBody, FusibleOp};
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
/// assert_eq!(body.output_count(), 1);
/// assert!(tenferro_nn::gelu_tanh_body(DType::I64).is_none());
/// ```
pub fn gelu_tanh_body(dtype: DType) -> Option<FusibleBody> {
    activation_body(dtype, FusibleOp::GeluTanh)
}

fn activation_body(dtype: DType, op: FusibleOp) -> Option<FusibleBody> {
    if !matches!(dtype, DType::F32 | DType::F64) {
        return None;
    }
    let mut body = FusibleBody::builder(dtype, 1);
    let x = body.input(0).ok()?;
    let y = body.apply(op, &[x]).ok()?;
    body.finish(&[y]).ok()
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
/// assert_eq!(body.output_count(), 1);
/// assert!(tenferro_nn::silu_body(DType::I64).is_none());
/// ```
pub fn silu_body(dtype: DType) -> Option<FusibleBody> {
    activation_body(dtype, FusibleOp::Silu)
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

    fn fusible_elementwise_body(&self, dtype: DType) -> Option<FusibleBody> {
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

    fn fusible_elementwise_body(&self, dtype: DType) -> Option<FusibleBody> {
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
    trace_activation(x, &SILU_OP, SILU)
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
    trace_activation(x, &GELU_TANH_OP, GELU_TANH)
}

fn trace_activation(
    x: &TracedTensor,
    op: &Arc<dyn ExtensionOp>,
    name: &'static str,
) -> Result<TracedTensor> {
    let mut outputs = tenferro_runtime::extension::apply(Arc::clone(op), &[x])?;
    let actual = outputs.len();
    match (outputs.pop(), actual) {
        (Some(y), 1) => Ok(y),
        _ => Err(Error::OutputCount {
            op: name,
            expected: 1,
            actual,
        }),
    }
}

/// Concrete (direct) neural-network operations on tensors.
///
/// Implemented for every [`AsView`] type (`Tensor`, `TensorRead`,
/// `TypedTensor`, views). Direct and traced execution use the same
/// [`gelu_tanh_body`] and [`silu_body`] constructors for [`GeluTanh`] and [`Silu`].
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
    fn silu(&self, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        let mut outputs = execute_fusible_body(&Silu, &[self.as_read()], engine)?;
        outputs.pop().ok_or_else(|| {
            tenferro_tensor::Error::runtime_state(SILU, "silu extension produced no output")
        })
    }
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
/// Each call records one [`GeluTanh`] or [`Silu`] extension node.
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
    ///
    /// The default implementation returns an unsupported error so that adding
    /// `silu` does not require existing out-of-tree implementers to change;
    /// override it to provide SiLU tracing.
    fn silu(&self) -> Result<TracedTensor> {
        Err(Error::Runtime(tenferro_runtime::Error::unsupported(
            SILU,
            tenferro_runtime::ErrorPhase::Execution,
            "silu is not implemented for this TracedNnOps implementation",
        )))
    }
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
/// Executes [`GeluTanh`] or [`Silu`] on the session's engine and records it
/// for AD when the input requires gradients or trace capture is active. The
/// runtime must carry [`semantic_ad_rules`] for reverse-mode AD; execution
/// installs the corresponding CPU extension module on first use when needed.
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
    ///
    /// The default implementation returns an unsupported error so that adding
    /// `silu` does not require existing out-of-tree implementers to change;
    /// override it to provide eager SiLU execution.
    fn silu(&mut self, _input: &EagerTensor) -> tenferro_ad::Result<EagerTensor> {
        Err(tenferro_ad::Error::unsupported(
            SILU,
            tenferro_ad::ErrorPhase::Execution,
            "silu is not implemented for this EagerNnOps implementation",
        ))
    }
}

fn eager_activation(
    session: &mut EagerSession<'_>,
    input: &EagerTensor,
    op: &Arc<dyn ExtensionOp>,
    name: &'static str,
    module: impl FnOnce(
        tenferro_runtime::EngineId,
    ) -> std::result::Result<
        Arc<dyn tenferro_runtime::ExtensionModule>,
        tenferro_runtime::RuntimeConfigError,
    >,
) -> tenferro_ad::Result<EagerTensor> {
    use tenferro_ad::extension::{
        apply_eager, apply_eager_with_targeted_extension_in_session, EagerExtensionBackendKind,
    };
    use tenferro_runtime::ErrorPhase;

    // Validate session ownership before apply_eager uses the input's runtime.
    // On a cache hit, avoid rebuilding the module and validating two snapshots.
    let _ = session.detach(input)?;
    let mut outputs = match apply_eager(session.engine(), Arc::clone(op), &[input]) {
        Ok(outputs) => outputs,
        Err(tenferro_ad::Error::TensorRuntime(tenferro_tensor::Error::Validation {
            op: "extension",
            source:
                tenferro_tensor::ValidationError::InvalidArgument {
                    argument: "extension_module",
                    ..
                },
        })) => apply_eager_with_targeted_extension_in_session(
            session,
            Arc::clone(op),
            &[input],
            |target| match target.backend_kind() {
                EagerExtensionBackendKind::Cpu => {
                    module(target.into_engine_id()).map_err(|source| {
                        tenferro_runtime::Error::runtime_state_source(
                            name,
                            ErrorPhase::Execution,
                            source,
                        )
                    })
                }
                other => Err(tenferro_runtime::Error::unsupported(
                    name,
                    ErrorPhase::Execution,
                    format!("tenferro-nn eager execution does not yet support backend {other:?}"),
                )),
            },
        )?,
        Err(error) => return Err(error),
    };
    match (outputs.pop(), outputs.len()) {
        (Some(output), 0) => Ok(output),
        _ => Err(tenferro_ad::Error::runtime_state(
            name,
            ErrorPhase::Execution,
            "activation extension declares exactly one output",
        )),
    }
}

impl EagerNnOps for EagerSession<'_> {
    fn gelu_tanh(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor> {
        eager_activation(
            self,
            input,
            &GELU_TANH_OP,
            GELU_TANH,
            runtime::extension_module::<CpuEngine>,
        )
    }

    fn silu(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor> {
        eager_activation(
            self,
            input,
            &SILU_OP,
            SILU,
            silu_runtime::extension_module::<CpuEngine>,
        )
    }
}

/// Extension runtime for [`GeluTanh`].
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

    // INVARIANT: define_extension_runtime! supplies B for every engine.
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

    // INVARIANT: define_extension_runtime! supplies B for every engine.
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
