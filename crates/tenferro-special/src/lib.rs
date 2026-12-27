//! Special-function extension operations for tenferro.
//!
//! This crate wraps the real scalar kernels of [`tsci_specials`] as
//! elementwise tenferro [`ExtensionOp`]s on concrete and traced tensors.
//! It depends on tenferro only through the released public crates.
//!
//! The five operations are [`lgamma`](SpecialOp::Lgamma),
//! [`digamma`](SpecialOp::Digamma),
//! [`polygamma`](SpecialOp::Polygamma) (integer order `n >= 0`, so `n = 0` is
//! `digamma` and `n = 1` is `trigamma`), [`i0e`](SpecialOp::I0e) and
//! [`i1e`](SpecialOp::I1e). They accept `F32` and `F64` tensors of any shape
//! and preserve dtype and shape. `F32` inputs are evaluated through the `f64`
//! scalar kernel and rounded to `F32`.
//!
//! The domain and special values follow [`tsci_specials`]: `lgamma` is
//! `ln|Γ(x)|` (`+∞` at non-positive integer poles), `digamma` has poles at
//! non-positive integers (`∓∞` at `±0`, NaN at negative integers and `-∞`), and
//! `polygamma(n, x)` for `n >= 2` follows the signed-infinity convention
//! documented on [`tsci_specials::polygamma`]. `i0e` and `i1e` are the scaled
//! Bessel functions (`0` at `±∞`, NaN at NaN); `i0e` has a cusp at `0`.
//!
//! # Cargo features
//!
//! The default features enable the full CPU kernel set and `autodiff`, which
//! exposes `EagerSpecialOps` and `semantic_ad_rules`. For forward-only CPU
//! evaluation, disable this crate's default features. The CPU backend
//! requires a dtype feature to build. Enable `dtype-f64` on your
//! `tenferro-cpu` dependency for `F64` inputs.
//!
//! Autodiff rules:
//!
//! * `lgamma'(x) = digamma(x)`
//! * `digamma'(x) = polygamma(1, x)`
//! * `polygamma(n, x)' = polygamma(n + 1, x)`
//! * `i0e'(x) = i1e(x) - sign(x) i0e(x)`: `i0e` has a cusp at `x = 0`
//!   (right derivative `-1`, left derivative `+1`), and the rule uses
//!   `sign(0) = 0`; use one-sided derivatives at the cusp.
//! * `i1e'(x) = i0e(x) - i1e(x)/x - sign(x) i1e(x)` for `x != 0`, with the
//!   removable limit `i1e'(0) = 1/2`.
//!
//! The derivatives are emitted as the same extension ops and core arithmetic,
//! so higher-order traced AD composes. GPU execution is not implemented.
//!
//! # SciPy mapping
//!
//! | `scipy.special` | tenferro-special | Domain and accuracy |
//! | --- | --- | --- |
//! | `gammaln(x)` | [`SpecialOps::lgamma`], [`TracedSpecialOps::lgamma`], `EagerSpecialOps::lgamma` | `ln\|Γ(x)\|`; `+∞` at `±0` and negative integers, `-∞` at `-∞`, NaN at NaN. `f64` checked at `1e-15` absolute near zeros and relative otherwise; `f32` at `1.2e-7` relative + `1e-7` absolute. |
//! | `digamma(x)`, `psi(x)` | [`SpecialOps::digamma`], [`TracedSpecialOps::digamma`], `EagerSpecialOps::digamma` | `∓∞` at `±0`, NaN at negative integers and `-∞`, `+∞` at `+∞`. `f64` checked at `2e-15` relative + `1e-15` absolute; `f32` as above. |
//! | `polygamma(n, x)`, integer `n >= 0` | [`SpecialOps::polygamma`], [`TracedSpecialOps::polygamma`], `EagerSpecialOps::polygamma` | `n = 0` is digamma, `n = 1` is trigamma; `n >= 2` uses the signed-infinity pole convention and `+∞` signed-zero convention of [`tsci_specials::polygamma`]. `f64` checked at `5e-13` relative + `1e-15` absolute; negative non-integers use the shifted Hurwitz-zeta identity. `f32` as above. |
//! | `i0e(x)` | [`SpecialOps::i0e`], [`TracedSpecialOps::i0e`], `EagerSpecialOps::i0e` | Even, `1` at `0`, `0` at `±∞`, NaN at NaN. `f64` checked at `1e-15` relative + `1e-15` absolute; `f32` as above. |
//! | `i1e(x)` | [`SpecialOps::i1e`], [`TracedSpecialOps::i1e`], `EagerSpecialOps::i1e` | Odd away from zero; `+0` at both `±0` (the f64 kernel convention preserved by f32), `0` at `+∞`, `-0` at `-∞`, NaN at NaN. `f64` checked at `1e-15` relative + `1e-15` absolute; `f32` as above. |
//!
//! # Examples
//!
//! Concrete evaluation:
//!
//! ```
//! use tenferro_cpu::CpuEngine;
//! use tenferro_special::SpecialOps;
//! use tenferro_tensor::Tensor;
//!
//! let x = Tensor::from_vec_col_major(vec![2], vec![0.5_f64, 1.0])?;
//! let mut engine = CpuEngine::serial();
//! let y = x.lgamma(&mut engine)?;
//! let values = y.as_slice::<f64>()?;
//! assert!((values[0] - 0.5723649429247001).abs() < 1e-15);
//! assert_eq!(values[1], 0.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#[cfg(feature = "autodiff")]
mod ad;

#[cfg(feature = "autodiff")]
pub use ad::semantic_ad_rules;

use std::any::Any;
use std::hash::Hasher;
use std::sync::Arc;

#[cfg(feature = "autodiff")]
use tenferro_ad::{EagerSession, EagerTensor};
#[cfg(feature = "autodiff")]
use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::{DType, SymDim, TracedTensor};
use tenferro_tensor::{AsView, Engine, Tensor, TensorRead};

/// Stable extension family identifier.
///
/// # Examples
///
/// ```
/// assert_eq!(
///     tenferro_special::SPECIAL_EXTENSION_FAMILY_ID,
///     "tenferro-special.specials.v1"
/// );
/// ```
pub const SPECIAL_EXTENSION_FAMILY_ID: &str = "tenferro-special.specials.v1";

#[cfg(feature = "autodiff")]
const OP_NAME: &str = "tenferro-special";

/// One elementwise special function in the `tenferro-special` extension family.
///
/// Every variant is unary, preserves shape and accepts `F32` and `F64`
/// inputs.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::extension::ExtensionOp;
/// use tenferro_special::SpecialOp;
///
/// let op = SpecialOp::Polygamma(1);
/// assert_eq!(op.family_id(), tenferro_special::SPECIAL_EXTENSION_FAMILY_ID);
/// assert_eq!((op.input_count(), op.output_count()), (1, 1));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpecialOp {
    /// `ln|Γ(x)|` (`scipy.special.gammaln`).
    Lgamma,
    /// The digamma function `ψ(x)`.
    Digamma,
    /// The polygamma function `ψ⁽ⁿ⁾(x)` for integer order `n >= 0`; `n = 0` is
    /// `digamma`, `n = 1` is `trigamma`.
    Polygamma(usize),
    /// `exp(-|x|) I_0(x)` (`scipy.special.i0e`).
    I0e,
    /// `exp(-|x|) I_1(x)` (`scipy.special.i1e`).
    I1e,
}

impl SpecialOp {
    fn scalar_f64(self, x: f64) -> f64 {
        match self {
            Self::Lgamma => tsci_specials::lgamma(x),
            Self::Digamma => tsci_specials::digamma(x),
            Self::Polygamma(n) => tsci_specials::polygamma(n, x),
            Self::I0e => tsci_specials::i0e(x),
            Self::I1e => tsci_specials::i1e(x),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Lgamma => "lgamma",
            Self::Digamma => "digamma",
            Self::Polygamma(_) => "polygamma",
            Self::I0e => "i0e",
            Self::I1e => "i1e",
        }
    }
}

impl ExtensionOp for SpecialOp {
    fn family_id(&self) -> &'static str {
        SPECIAL_EXTENSION_FAMILY_ID
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        match self {
            Self::Lgamma => hasher.write_u8(0),
            Self::Digamma => hasher.write_u8(1),
            Self::Polygamma(n) => {
                hasher.write_u8(2);
                hasher.write_usize(*n);
            }
            Self::I0e => hasher.write_u8(3),
            Self::I1e => hasher.write_u8(4),
        }
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>() == Some(self)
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
        if !matches!(dtype, DType::F32 | DType::F64) {
            return Err(tenferro_tensor::Error::unsupported_dtype(
                self.name(),
                dtype,
                "F32 or F64",
            ));
        }
        Ok(vec![(dtype, ctx.input_shape(0)?.to_vec())])
    }
}

fn execute_reads<B: Engine + ?Sized>(
    op: &SpecialOp,
    inputs: &[TensorRead<'_>],
    engine: &mut B,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    if inputs.len() != 1 {
        return Err(tenferro_tensor::Error::invalid_argument(
            op.name(),
            "inputs",
            format!("expected 1 input, got {}", inputs.len()),
        ));
    }
    let input = engine.to_contiguous_read(inputs[0].clone())?;
    let shape = input.shape().to_vec();
    let output = match input.dtype() {
        DType::F64 => {
            let values = input.as_slice::<f64>()?;
            let out: Vec<f64> = values.iter().map(|&x| op.scalar_f64(x)).collect();
            Tensor::from_vec_col_major(shape, out)?
        }
        DType::F32 => {
            let values = input.as_slice::<f32>()?;
            let out: Vec<f32> = values
                .iter()
                .map(|&x| op.scalar_f64(f64::from(x)) as f32)
                .collect();
            Tensor::from_vec_col_major(shape, out)?
        }
        dtype => {
            return Err(tenferro_tensor::Error::unsupported_dtype(
                op.name(),
                dtype,
                "F32 or F64",
            ))
        }
    };
    Ok(vec![output])
}

fn apply_traced(op: SpecialOp, input: &TracedTensor) -> tenferro_runtime::Result<TracedTensor> {
    let mut outputs = tenferro_runtime::extension::apply(Arc::new(op), &[input])?;
    match (outputs.pop(), outputs.len()) {
        (Some(output), 0) => Ok(output),
        _ => Err(tenferro_runtime::Error::runtime_state(
            op.name(),
            tenferro_runtime::ErrorPhase::GraphBuild,
            "special extension declares exactly one output",
        )),
    }
}

#[cfg(feature = "autodiff")]
fn missing_extension_module(error: &tenferro_ad::Error) -> bool {
    error.to_string().contains("missing extension module")
}

#[cfg(feature = "autodiff")]
fn apply_eager_in_session(
    session: &mut EagerSession<'_>,
    op: SpecialOp,
    input: &EagerTensor,
) -> tenferro_ad::Result<EagerTensor> {
    // `EagerSession` exposes no runtime-id accessor, so validate that `input`
    // belongs to this session through the public context-checked `detach`
    // (which shares the value instead of copying it).
    let _ = session.detach(input)?;
    let engine = session.engine();
    let op: Arc<dyn ExtensionOp> = Arc::new(op);
    let mut outputs = match tenferro_ad::extension::apply_eager(engine, Arc::clone(&op), &[input]) {
        Ok(outputs) => outputs,
        Err(error) if missing_extension_module(&error) => {
            let engine_id = engine.target().engine_id().clone();
            let module = extension_module::<CpuEngine>(engine_id).map_err(|source| {
                tenferro_ad::Error::runtime_state_source(
                    OP_NAME,
                    tenferro_runtime::ErrorPhase::Execution,
                    source,
                )
            })?;
            input.runtime().install_extension_module(module)?;
            tenferro_ad::extension::apply_eager(engine, op, &[input])?
        }
        Err(error) => return Err(error),
    };
    match (outputs.pop(), outputs.len()) {
        (Some(output), 0) => Ok(output),
        _ => Err(tenferro_ad::Error::runtime_state(
            "tenferro-special",
            tenferro_runtime::ErrorPhase::Execution,
            "special extension declares exactly one output",
        )),
    }
}

/// Elementwise special functions on concrete tensors.
///
/// Implemented for every [`AsView`] type (`Tensor`, `TensorRead`,
/// `TypedTensor`, views). Each method takes the caller's engine and returns an
/// owned [`Tensor`] of the same shape and dtype.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::CpuEngine;
/// use tenferro_special::SpecialOps;
/// use tenferro_tensor::Tensor;
///
/// let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
/// let mut engine = CpuEngine::serial();
/// let y = x.i0e(&mut engine)?;
/// assert_eq!(y.shape(), &[2]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait SpecialOps: AsView {
    /// `ln|Γ(x)|`, elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_special::SpecialOps;
    /// use tenferro_tensor::Tensor;
    /// let x = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// let y = x.lgamma(&mut CpuEngine::serial())?;
    /// assert_eq!(y.as_slice::<f64>()?, &[0.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed tensor error for a dtype other than `F32`/`F64`, a
    /// non-host placement, or a backend failure.
    fn lgamma(&self, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;

    /// The digamma function `ψ(x)`, elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_special::SpecialOps;
    /// use tenferro_tensor::Tensor;
    /// let x = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// let y = x.digamma(&mut CpuEngine::serial())?;
    /// assert!((y.as_slice::<f64>()?[0] + 0.5772156649015329).abs() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`SpecialOps::lgamma`].
    fn digamma(&self, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;

    /// The polygamma function `ψ⁽ⁿ⁾(x)` for integer order `n >= 0`,
    /// elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_special::SpecialOps;
    /// use tenferro_tensor::Tensor;
    /// let x = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// let y = x.polygamma(1, &mut CpuEngine::serial())?;
    /// assert!((y.as_slice::<f64>()?[0] - core::f64::consts::PI.powi(2) / 6.0).abs() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`SpecialOps::lgamma`].
    fn polygamma(&self, n: usize, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;

    /// `exp(-|x|) I_0(x)`, elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_special::SpecialOps;
    /// use tenferro_tensor::Tensor;
    /// let x = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// let y = x.i0e(&mut CpuEngine::serial())?;
    /// assert!((y.as_slice::<f64>()?[0] - 0.46575960759364043).abs() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`SpecialOps::lgamma`].
    fn i0e(&self, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;

    /// `exp(-|x|) I_1(x)`, elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_special::SpecialOps;
    /// use tenferro_tensor::Tensor;
    /// let x = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// let y = x.i1e(&mut CpuEngine::serial())?;
    /// assert!((y.as_slice::<f64>()?[0] - 0.20791041534970844).abs() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`SpecialOps::lgamma`].
    fn i1e(&self, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
}

impl<X: AsView + ?Sized> SpecialOps for X {
    fn lgamma(&self, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        concrete(SpecialOp::Lgamma, self.as_read(), engine)
    }

    fn digamma(&self, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        concrete(SpecialOp::Digamma, self.as_read(), engine)
    }

    fn polygamma(&self, n: usize, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        concrete(SpecialOp::Polygamma(n), self.as_read(), engine)
    }

    fn i0e(&self, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        concrete(SpecialOp::I0e, self.as_read(), engine)
    }

    fn i1e(&self, engine: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        concrete(SpecialOp::I1e, self.as_read(), engine)
    }
}

fn concrete(
    op: SpecialOp,
    input: TensorRead<'_>,
    engine: &mut dyn Engine,
) -> tenferro_tensor::Result<Tensor> {
    let mut outputs = execute_reads(&op, &[input], engine)?;
    outputs.pop().ok_or_else(|| {
        tenferro_tensor::Error::runtime_state(op.name(), "special extension has no output")
    })
}

/// Elementwise special functions on traced tensors.
///
/// Each call records one extension node.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::TraceContext;
/// use tenferro_special::TracedSpecialOps;
///
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![2], vec![0.5_f64, 1.0])?;
/// let y = x.lgamma()?;
/// assert_eq!(y.try_concrete_shape(), Some(vec![2]));
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
pub trait TracedSpecialOps {
    /// `ln|Γ(x)|`, elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::TraceContext;
    /// use tenferro_special::TracedSpecialOps;
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// let _ = x.lgamma()?;
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a graph-build error for a dtype other than `F32`/`F64`.
    fn lgamma(&self) -> tenferro_runtime::Result<TracedTensor>;

    /// The digamma function `ψ(x)`, elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::TraceContext;
    /// use tenferro_special::TracedSpecialOps;
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// let _ = x.digamma()?;
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`TracedSpecialOps::lgamma`].
    fn digamma(&self) -> tenferro_runtime::Result<TracedTensor>;

    /// The polygamma function `ψ⁽ⁿ⁾(x)` for integer order `n >= 0`,
    /// elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::TraceContext;
    /// use tenferro_special::TracedSpecialOps;
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// let _ = x.polygamma(2)?;
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`TracedSpecialOps::lgamma`].
    fn polygamma(&self, n: usize) -> tenferro_runtime::Result<TracedTensor>;

    /// `exp(-|x|) I_0(x)`, elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::TraceContext;
    /// use tenferro_special::TracedSpecialOps;
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// let _ = x.i0e()?;
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`TracedSpecialOps::lgamma`].
    fn i0e(&self) -> tenferro_runtime::Result<TracedTensor>;

    /// `exp(-|x|) I_1(x)`, elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::TraceContext;
    /// use tenferro_special::TracedSpecialOps;
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// let _ = x.i1e()?;
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`TracedSpecialOps::lgamma`].
    fn i1e(&self) -> tenferro_runtime::Result<TracedTensor>;
}

impl TracedSpecialOps for TracedTensor {
    fn lgamma(&self) -> tenferro_runtime::Result<TracedTensor> {
        apply_traced(SpecialOp::Lgamma, self)
    }

    fn digamma(&self) -> tenferro_runtime::Result<TracedTensor> {
        apply_traced(SpecialOp::Digamma, self)
    }

    fn polygamma(&self, n: usize) -> tenferro_runtime::Result<TracedTensor> {
        apply_traced(SpecialOp::Polygamma(n), self)
    }

    fn i0e(&self) -> tenferro_runtime::Result<TracedTensor> {
        apply_traced(SpecialOp::I0e, self)
    }

    fn i1e(&self) -> tenferro_runtime::Result<TracedTensor> {
        apply_traced(SpecialOp::I1e, self)
    }
}

/// Elementwise special functions on eager tensors, with the session as
/// receiver.
///
/// Each call executes on the session's engine and records the operation for
/// reverse-mode autodiff. The extension runtime must have been built with
/// [`semantic_ad_rules`] rules for AD; execution itself
/// installs the extension module on first use.
///
/// # Examples
///
/// ```
/// use tenferro_ad::EagerRuntime;
/// use tenferro_cpu::CpuEngine;
/// use tenferro_special::EagerSpecialOps;
/// use tenferro_tensor::Tensor;
///
/// let runtime = EagerRuntime::new()?;
/// let x = runtime.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
/// let y = runtime.with_eager_session(&mut CpuEngine::serial(), |s| s.lgamma(&x))?;
/// assert_eq!(y.value()?.as_slice::<f64>()?, &[0.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg(feature = "autodiff")]
pub trait EagerSpecialOps {
    /// `ln|Γ(x)|`, elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::EagerRuntime;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_special::EagerSpecialOps;
    /// use tenferro_tensor::Tensor;
    /// let runtime = EagerRuntime::new()?;
    /// let x = runtime.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    /// let y = runtime.with_eager_session(&mut CpuEngine::serial(), |s| s.lgamma(&x))?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[0.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a context mismatch, an unsupported dtype or engine, or a
    /// backend error.
    fn lgamma(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor>;

    /// The digamma function `ψ(x)`, elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::EagerRuntime;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_special::EagerSpecialOps;
    /// use tenferro_tensor::Tensor;
    /// let runtime = EagerRuntime::new()?;
    /// let x = runtime.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    /// let y = runtime.with_eager_session(&mut CpuEngine::serial(), |s| s.digamma(&x))?;
    /// assert!((y.value()?.as_slice::<f64>()?[0] + 0.5772156649015329).abs() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`EagerSpecialOps::lgamma`].
    fn digamma(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor>;

    /// The polygamma function `ψ⁽ⁿ⁾(x)` for integer order `n >= 0`,
    /// elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::EagerRuntime;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_special::EagerSpecialOps;
    /// use tenferro_tensor::Tensor;
    /// let runtime = EagerRuntime::new()?;
    /// let x = runtime.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    /// let y = runtime.with_eager_session(&mut CpuEngine::serial(), |s| s.polygamma(1, &x))?;
    /// assert!((y.value()?.as_slice::<f64>()?[0] - core::f64::consts::PI.powi(2) / 6.0).abs() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`EagerSpecialOps::lgamma`].
    fn polygamma(&mut self, n: usize, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor>;

    /// `exp(-|x|) I_0(x)`, elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::EagerRuntime;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_special::EagerSpecialOps;
    /// use tenferro_tensor::Tensor;
    /// let runtime = EagerRuntime::new()?;
    /// let x = runtime.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    /// let y = runtime.with_eager_session(&mut CpuEngine::serial(), |s| s.i0e(&x))?;
    /// assert!((y.value()?.as_slice::<f64>()?[0] - 0.46575960759364043).abs() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`EagerSpecialOps::lgamma`].
    fn i0e(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor>;

    /// `exp(-|x|) I_1(x)`, elementwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::EagerRuntime;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_special::EagerSpecialOps;
    /// use tenferro_tensor::Tensor;
    /// let runtime = EagerRuntime::new()?;
    /// let x = runtime.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    /// let y = runtime.with_eager_session(&mut CpuEngine::serial(), |s| s.i1e(&x))?;
    /// assert!((y.value()?.as_slice::<f64>()?[0] - 0.20791041534970844).abs() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`EagerSpecialOps::lgamma`].
    fn i1e(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor>;
}

#[cfg(feature = "autodiff")]
impl EagerSpecialOps for EagerSession<'_> {
    fn lgamma(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor> {
        apply_eager_in_session(self, SpecialOp::Lgamma, input)
    }

    fn digamma(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor> {
        apply_eager_in_session(self, SpecialOp::Digamma, input)
    }

    fn polygamma(&mut self, n: usize, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor> {
        apply_eager_in_session(self, SpecialOp::Polygamma(n), input)
    }

    fn i0e(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor> {
        apply_eager_in_session(self, SpecialOp::I0e, input)
    }

    fn i1e(&mut self, input: &EagerTensor) -> tenferro_ad::Result<EagerTensor> {
        apply_eager_in_session(self, SpecialOp::I1e, input)
    }
}

fn execute_special<B: Engine + ?Sized>(
    op: &SpecialOp,
    inputs: &[TensorRead<'_>],
    context: &mut tenferro_runtime::ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    execute_reads(op, inputs, context.backend_mut())
}

tenferro_runtime::extension::define_extension_runtime! {
    runtime = SpecialRuntime,
    family_id = SPECIAL_EXTENSION_FAMILY_ID,
    op_type = SpecialOp,
    execute_reads = execute_special,
}
