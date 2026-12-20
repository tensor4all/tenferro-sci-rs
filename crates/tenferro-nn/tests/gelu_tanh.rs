// `gelu_tanh` as an out-of-tree extension with a fusible elementwise body
// (tenferro-rs#3181 D4; spec `docs/spec/extension-op.md` Section 4 in tenferro-rs).
//
// The library runtime (`tenferro_nn::runtime`) checks values. Tests that must see
// whether the extension kernel ran install a test runtime for the same op that
// counts its calls and forwards to the same standalone kernel.

use std::any::Any;
use std::hash::Hasher;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tenferro_ad::semantic_extension::SemanticExtensionRuleSet;
use tenferro_ad::{AdContext, EagerRuntime, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_nn::{gelu_tanh, EagerNnOps, GeluTanh, NnOps, TracedNnOps, GELU_TANH_FAMILY_ID};
use tenferro_runtime::extension::{
    apply, define_extension_runtime, execute_fusible_body, ExtensionAliasDeclaration,
    ExtensionEffectDeclaration, ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::{
    CompiledGraph, CoreOps, DType, ExecutionEngine, ExtensionExecutionContext, ExtensionModule,
    GraphCompiler, Runtime, SymDim, Tensor, TensorRead, TraceContext, TracedTensor,
};
use tenferro_tensor::Engine;

/// Above the CPU fused executor's 16 Ki-element floor, so regions fuse.
const FUSED_LEN: usize = 32 * 1024;
/// Below that floor: the engine declines fusion and both paths run per op.
const PER_OP_LEN: usize = 1000;

const OPAQUE_FAMILY: &str = "tenferro-nn-tests.opaque_gelu_tanh.v1";

static COUNTED_CALLS: AtomicUsize = AtomicUsize::new(0);
static OPAQUE_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Tests that read a call counter run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn counted_gelu_tanh<B: Engine + ?Sized>(
    op: &GeluTanh,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    COUNTED_CALLS.fetch_add(1, Ordering::SeqCst);
    execute_fusible_body(op, inputs, context.backend_mut())
}

mod counted_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = CountedGeluTanhRuntime,
        family_id = GELU_TANH_FAMILY_ID,
        op_type = GeluTanh,
        execute_reads = counted_gelu_tanh,
    }
}

/// The same arithmetic as `GeluTanh`, with no fusible body: a fusion boundary.
#[derive(Clone, Debug)]
struct OpaqueGeluTanh;

impl ExtensionOp for OpaqueGeluTanh {
    fn family_id(&self) -> &'static str {
        OPAQUE_FAMILY
    }
    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write_u8(0);
    }
    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }
    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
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
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
}

fn opaque_gelu_tanh<B: Engine + ?Sized>(
    _op: &OpaqueGeluTanh,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    OPAQUE_CALLS.fetch_add(1, Ordering::SeqCst);
    execute_fusible_body(&GeluTanh, inputs, context.backend_mut())
}

mod opaque_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = OpaqueGeluTanhRuntime,
        family_id = OPAQUE_FAMILY,
        op_type = OpaqueGeluTanh,
        execute_reads = opaque_gelu_tanh,
    }
}

/// The library runtime (`counted == false`) or the counting test runtime.
fn runtime(engine: &CpuEngine, counted: bool) -> Runtime {
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    let gelu: Arc<dyn ExtensionModule> = if counted {
        counted_runtime::extension_module::<CpuEngine>(engine_id.clone()).unwrap()
    } else {
        tenferro_nn::runtime::extension_module::<CpuEngine>(engine_id.clone()).unwrap()
    };
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(engine).unwrap())
        .unwrap();
    builder.install_extension_module(gelu).unwrap();
    builder
        .install_extension_module(opaque_runtime::extension_module::<CpuEngine>(engine_id).unwrap())
        .unwrap();
    builder.build().unwrap()
}

fn compile(
    dtype: DType,
    len: usize,
    build: impl FnOnce(&TracedTensor) -> Vec<TracedTensor>,
) -> CompiledGraph {
    let trace = TraceContext::new();
    let input = trace.input_concrete_shape(dtype, &[len]).unwrap();
    let outputs = build(&input);
    let refs = outputs.iter().collect::<Vec<_>>();
    GraphCompiler::new().compile(&refs, &[&input]).unwrap()
}

/// Outputs of one run, with the planner's view of it.
struct Ran {
    outputs: Vec<Tensor>,
    /// Planned elementwise regions and the instructions they cover.
    regions: (usize, usize),
    /// Regions run as one fused command, and regions that fell back to
    /// per-instruction dispatch.
    executed: (usize, usize),
}

fn run_planned(
    runtime: &Runtime,
    engine: &mut CpuEngine,
    program: &CompiledGraph,
    input: &Tensor,
) -> Ran {
    let reads = [TensorRead::from_tensor(input)];
    let target = engine.target();
    let prepared = runtime
        .prepare(program, &reads, std::slice::from_ref(&target))
        .unwrap();
    let outputs = runtime
        .run(&mut [&mut *engine], &prepared, &reads)
        .unwrap()
        .into_iter()
        .map(|output| output.into_tensor(engine).unwrap())
        .collect();
    Ran {
        outputs,
        regions: prepared.elementwise_region_summary(),
        executed: prepared.elementwise_region_execution_counts(),
    }
}

fn run(
    runtime: &Runtime,
    engine: &mut CpuEngine,
    program: &CompiledGraph,
    input: &Tensor,
) -> Vec<Tensor> {
    run_planned(runtime, engine, program, input).outputs
}

/// Fixed inputs on [-6, 6], with a small irregular offset.
fn values(len: usize) -> Vec<f64> {
    (0..len)
        .map(|index| (index as f64 / len as f64) * 12.0 - 6.0 + 1.0e-3 * (index % 7) as f64)
        .collect()
}

fn tensor(values: Vec<f64>) -> Tensor {
    Tensor::from_vec_col_major(vec![values.len()], values).unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u64> {
    tensor
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn reference(x: f64) -> f64 {
    let sqrt_2_over_pi = (2.0 / std::f64::consts::PI).sqrt();
    0.5 * x * (1.0 + (sqrt_2_over_pi * (x + 0.044715 * x * x * x)).tanh())
}

fn reference_gradient(x: f64) -> f64 {
    let sqrt_2_over_pi = (2.0 / std::f64::consts::PI).sqrt();
    let cubic = 0.044715_f64;
    let u = sqrt_2_over_pi * (x + cubic * x * x * x);
    let t = u.tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * sqrt_2_over_pi * (1.0 + 3.0 * cubic * x * x)
}

fn gelu(x: &TracedTensor) -> TracedTensor {
    gelu_tanh(x).unwrap()
}

/// The non-fused path on fixed inputs: the formula to 4e-16 relative, and
/// bitwise parity with core `TracedTensor::gelu_tanh` (tenferro-rs#3144).
#[test]
fn gelu_tanh_matches_formula_and_core_op_on_fixed_inputs() {
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine, false);
    let xs = vec![-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0];
    let n = xs.len();
    let input = tensor(xs.clone());
    let ext = run(
        &runtime,
        &mut engine,
        &compile(DType::F64, n, |x| vec![gelu(x)]),
        &input,
    )
    .remove(0);
    let core = run(
        &runtime,
        &mut engine,
        &compile(DType::F64, n, |x| vec![x.gelu_tanh().unwrap()]),
        &input,
    )
    .remove(0);
    assert_eq!(bits(&ext), bits(&core));
    let out = ext.as_slice::<f64>().unwrap();
    println!("gelu_tanh({xs:?}) = {out:?}");
    assert_eq!(out[3], 0.0);
    for (&x, &y) in xs.iter().zip(out) {
        let expected = reference(x);
        assert!(
            (y - expected).abs() <= 4.0e-16 * expected.abs().max(1.0),
            "x = {x}: {y} vs {expected}"
        );
    }
}

#[test]
fn gelu_tanh_f32_matches_core_op() {
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine, false);
    let xs: Vec<f32> = vec![-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0];
    let input = Tensor::from_vec_col_major(vec![xs.len()], xs.clone()).unwrap();
    let ext = run(
        &runtime,
        &mut engine,
        &compile(DType::F32, xs.len(), |x| vec![gelu(x)]),
        &input,
    )
    .remove(0);
    let core = run(
        &runtime,
        &mut engine,
        &compile(DType::F32, xs.len(), |x| vec![x.gelu_tanh().unwrap()]),
        &input,
    )
    .remove(0);
    let ext = ext.as_slice::<f32>().unwrap();
    let core = core.as_slice::<f32>().unwrap();
    assert_eq!(
        ext.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        core.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn gelu_tanh_rejects_integer_input() {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::I64, &[2]).unwrap();
    assert!(matches!(gelu_tanh(&x), Err(tenferro_nn::Error::Runtime(_))));
}

/// Whether the extension kernel ran as it should for a region that covers it:
/// never when the engine ran the region as one fused command, once per region
/// when the engine declined it and dispatched per instruction.
///
/// On the CPU engine at the pinned tenferro commit, `strided_fused` has no
/// `GeluTanh` instruction, so the engine declines every region that contains
/// it (the core `gelu_tanh` op included) and the fallback branch runs.
fn assert_kernel_calls_match_execution(ran: &Ran, calls: usize) {
    match ran.executed {
        (1, 0) => assert_eq!(calls, 0, "a fused region evaluates the spliced body"),
        (0, 1) => assert_eq!(
            calls, 1,
            "a declined region runs the extension's own kernel"
        ),
        other => panic!("expected one planned region, got executed = {other:?}"),
    }
}

/// The standalone kernel on `-x` and the spliced region `gelu_tanh(neg(x))` on
/// `x` agree bitwise. `neg` is exact, so the two see the same operand.
fn standalone_and_spliced_agree(len: usize) {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine, true);
    let xs = values(len);
    let x = tensor(xs.clone());
    let negated = tensor(xs.iter().map(|value| -value).collect());

    let standalone_program = compile(DType::F64, len, |x| vec![gelu(x)]);
    let spliced_program = compile(DType::F64, len, |x| vec![gelu(&x.neg().unwrap())]);

    let calls = COUNTED_CALLS.load(Ordering::SeqCst);
    let standalone = run_planned(&runtime, &mut engine, &standalone_program, &negated);
    assert_eq!(standalone.regions, (0, 0), "a lone extension is no region");
    assert_eq!(
        COUNTED_CALLS.load(Ordering::SeqCst),
        calls + 1,
        "a lone extension runs as its own command"
    );

    let calls = COUNTED_CALLS.load(Ordering::SeqCst);
    let spliced = run_planned(&runtime, &mut engine, &spliced_program, &x);
    assert_eq!(
        spliced.regions,
        (1, 2),
        "the planner splices the body into the neg region"
    );
    assert_kernel_calls_match_execution(&spliced, COUNTED_CALLS.load(Ordering::SeqCst) - calls);
    assert_eq!(bits(&standalone.outputs[0]), bits(&spliced.outputs[0]));

    // The region also matches the core op composed with neg.
    let core = run(
        &runtime,
        &mut engine,
        &compile(DType::F64, len, |x| {
            vec![x.neg().unwrap().gelu_tanh().unwrap()]
        }),
        &x,
    )
    .remove(0);
    assert_eq!(bits(&spliced.outputs[0]), bits(&core));
}

#[test]
fn fused_and_per_op_are_bit_identical_above_fusion_floor() {
    standalone_and_spliced_agree(FUSED_LEN);
}

#[test]
fn fused_and_per_op_are_bit_identical_below_fusion_floor() {
    standalone_and_spliced_agree(PER_OP_LEN);
}

#[test]
fn library_runtime_matches_counted_runtime() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut engine = CpuEngine::serial();
    let library = runtime(&engine, false);
    let counted = runtime(&engine, true);
    let x = tensor(values(FUSED_LEN));
    let program = compile(DType::F64, FUSED_LEN, |x| {
        vec![gelu(&x.neg().unwrap()).exp().unwrap()]
    });
    let a = run(&library, &mut engine, &program, &x).remove(0);
    let b = run(&counted, &mut engine, &program, &x).remove(0);
    assert_eq!(bits(&a), bits(&b));
}

#[test]
fn op_without_body_stays_a_fusion_boundary() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine, true);
    let x = tensor(values(FUSED_LEN));

    // neg -> opaque -> exp: the opaque op splits neg and exp; neither side is
    // a multi-instruction region, so nothing is planned around it.
    let opaque = compile(DType::F64, FUSED_LEN, |x| {
        let y = apply(Arc::new(OpaqueGeluTanh), &[&x.neg().unwrap()])
            .unwrap()
            .remove(0);
        vec![y.exp().unwrap()]
    });
    let before = OPAQUE_CALLS.load(Ordering::SeqCst);
    let boundary = run_planned(&runtime, &mut engine, &opaque, &x);
    assert_eq!(boundary.regions, (0, 0), "no region crosses the opaque op");
    assert_eq!(OPAQUE_CALLS.load(Ordering::SeqCst), before + 1);

    // The same graph with the fusible op is one region of three instructions,
    // matching the core `gelu_tanh` op's planning and execution counts.
    let fused = compile(DType::F64, FUSED_LEN, |x| {
        vec![gelu(&x.neg().unwrap()).exp().unwrap()]
    });
    let before = COUNTED_CALLS.load(Ordering::SeqCst);
    let spliced = run_planned(&runtime, &mut engine, &fused, &x);
    let core_fused = compile(DType::F64, FUSED_LEN, |x| {
        vec![x.neg().unwrap().gelu_tanh().unwrap().exp().unwrap()]
    });
    let core_spliced = run_planned(&runtime, &mut engine, &core_fused, &x);
    assert_eq!(
        spliced.regions,
        (1, 3),
        "neg, gelu_tanh and exp in one region"
    );
    assert_eq!(spliced.regions, core_spliced.regions);
    assert_eq!(spliced.executed, core_spliced.executed);
    assert_kernel_calls_match_execution(&spliced, COUNTED_CALLS.load(Ordering::SeqCst) - before);
    assert_eq!(bits(&boundary.outputs[0]), bits(&spliced.outputs[0]));
    assert_eq!(bits(&spliced.outputs[0]), bits(&core_spliced.outputs[0]));
}

/// A spliced output that another consumer (here the program output, as an AD
/// residual would be) still reads stays materialized.
#[test]
fn spliced_value_another_consumer_needs_is_kept() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine, true);
    let x = tensor(values(FUSED_LEN));
    let program = compile(DType::F64, FUSED_LEN, |x| {
        let y = gelu(&x.neg().unwrap());
        let z = y.exp().unwrap();
        vec![y, z]
    });
    let before = COUNTED_CALLS.load(Ordering::SeqCst);
    let ran = run_planned(&runtime, &mut engine, &program, &x);
    assert_eq!(ran.regions, (1, 3), "y is spliced into the region");
    assert_kernel_calls_match_execution(&ran, COUNTED_CALLS.load(Ordering::SeqCst) - before);
    assert_eq!(ran.outputs.len(), 2);

    let only_y = compile(DType::F64, FUSED_LEN, |x| vec![gelu(&x.neg().unwrap())]);
    let reference_y = run(&runtime, &mut engine, &only_y, &x).remove(0);
    assert_eq!(bits(&ran.outputs[0]), bits(&reference_y));
    let only_z = compile(DType::F64, FUSED_LEN, |x| {
        vec![x.neg().unwrap().gelu_tanh().unwrap().exp().unwrap()]
    });
    let reference_z = run(&runtime, &mut engine, &only_z, &x).remove(0);
    assert_eq!(bits(&ran.outputs[1]), bits(&reference_z));
}

fn eager_values(tensor: &EagerTensor) -> Vec<f64> {
    tensor.value().unwrap().as_slice::<f64>().unwrap().to_vec()
}

fn host_values(tensor: &Tensor) -> Vec<f64> {
    tensor.as_slice::<f64>().unwrap().to_vec()
}

/// Fixed-input parity with the core `gelu_tanh` op (#3144) on all four paths:
/// direct (concrete tensor), eager untracked, eager tracked (value and
/// gradient) and trace (value and AD gradient).
#[test]
fn gelu_tanh_four_path_parity_with_core_op_on_fixed_inputs() {
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine, false);
    let xs = vec![-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0];
    let n = xs.len();
    let input = tensor(xs.clone());
    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_nn::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();

    // 1. Direct (concrete tensor) path: NnOps::gelu_tanh vs CoreOps::gelu_tanh.
    let direct_ext = NnOps::gelu_tanh(&input, &mut engine).unwrap();
    let direct_core = CoreOps::gelu_tanh(&input, &mut engine).unwrap();
    assert_eq!(
        bits(&direct_ext),
        bits(&direct_core),
        "direct concrete value differs from core gelu_tanh"
    );
    let xs_f32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
    let input_f32 = Tensor::from_vec_col_major(vec![n], xs_f32).unwrap();
    let direct_ext_f32 = NnOps::gelu_tanh(&input_f32, &mut engine).unwrap();
    let direct_core_f32 = CoreOps::gelu_tanh(&input_f32, &mut engine).unwrap();
    assert_eq!(
        direct_ext_f32
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        direct_core_f32
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "direct concrete f32 value differs from core gelu_tanh"
    );
    let i64_input = Tensor::from_vec_col_major(vec![2], vec![1_i64, 2]).unwrap();
    assert!(NnOps::gelu_tanh(&i64_input, &mut engine).is_err());

    // 2. Trace + AD path: extension `gelu_tanh` against core `gelu_tanh`.
    let trace_ext = TraceContext::new();
    let x_ext = trace_ext.input_concrete_shape(DType::F64, &[n]).unwrap();
    let y_ext = TracedNnOps::gelu_tanh(&x_ext).unwrap();
    let g_ext = ad.grad(&y_ext.reduce_sum(None).unwrap(), &x_ext).unwrap();
    let program_ext = GraphCompiler::new()
        .compile(&[&y_ext, &g_ext], &[&x_ext])
        .unwrap();
    let mut results = run(&runtime, &mut engine, &program_ext, &input);
    let ext_value = results.remove(0);
    let ext_grad = results.remove(0);

    let trace_core = TraceContext::new();
    let x_core = trace_core.input_concrete_shape(DType::F64, &[n]).unwrap();
    let y_core = x_core.gelu_tanh().unwrap();
    let g_core = ad.grad(&y_core.reduce_sum(None).unwrap(), &x_core).unwrap();
    let program_core = GraphCompiler::new()
        .compile(&[&y_core, &g_core], &[&x_core])
        .unwrap();
    let mut results = run(&runtime, &mut engine, &program_core, &input);
    let core_value = results.remove(0);
    let core_grad = results.remove(0);

    assert_eq!(
        bits(&ext_value),
        bits(&core_value),
        "trace value differs from core gelu_tanh"
    );
    assert_eq!(
        bits(&direct_ext),
        bits(&ext_value),
        "direct and trace values differ"
    );
    assert_eq!(
        bits(&ext_grad),
        bits(&core_grad),
        "AD gradient differs from core gelu_tanh"
    );
    let values = ext_value.as_slice::<f64>().unwrap();
    let gradients = ext_grad.as_slice::<f64>().unwrap();
    for ((&x, &y), &g) in xs.iter().zip(values).zip(gradients) {
        let want_y = reference(x);
        let want_g = reference_gradient(x);
        assert!(
            (y - want_y).abs() <= 4.0e-16 * want_y.abs().max(1.0),
            "value at {x}: {y} vs {want_y}"
        );
        assert!(
            (g - want_g).abs() <= 2.0e-15 * want_g.abs().max(1.0),
            "gradient at {x}: {g} vs {want_g}"
        );
    }

    // 3. Eager, untracked (auto-installs extension module on first call).
    let ctx = EagerRuntime::with_ad_context(&ad).unwrap();
    let x_untracked = ctx.constant_from(tensor(xs.clone())).unwrap();
    let untracked = ctx
        .with_eager_session(&mut engine, |session| {
            EagerNnOps::gelu_tanh(session, &x_untracked)
        })
        .unwrap();
    let untracked_core = ctx
        .with_eager_session(&mut engine, |session| {
            let x = session.constant_from(tensor(xs.clone()))?;
            let y = session.gelu_tanh(&x)?;
            session.duplicate_value(&y)
        })
        .unwrap();
    assert_eq!(
        eager_values(&untracked),
        host_values(&untracked_core),
        "untracked eager value differs from core gelu_tanh"
    );

    // Cross-runtime mismatch is rejected by EagerNnOps.
    let other_ctx = EagerRuntime::new().unwrap();
    let foreign = other_ctx.constant_from(tensor(xs.clone())).unwrap();
    let mismatch = ctx
        .with_eager_session(&mut engine, |session| {
            EagerNnOps::gelu_tanh(session, &foreign)
        })
        .unwrap_err();
    assert!(matches!(
        mismatch,
        tenferro_ad::Error::ContextMismatch { .. }
    ));

    // 4. Eager, tracked: value and gradient through `backward`.
    let x_var = ctx.variable_from(tensor(xs.clone())).unwrap();
    let (tracked, tracked_loss) = ctx
        .with_eager_session(&mut engine, |session| {
            let y = EagerNnOps::gelu_tanh(session, &x_var)?;
            let value = session.duplicate_value(&y)?;
            let loss = session.reduce_sum(&y, None)?;
            Ok::<_, tenferro_ad::Error>((value, loss))
        })
        .unwrap();
    ctx.with_eager_session(&mut engine, |session| session.backward(&tracked_loss))
        .unwrap();
    let tracked_grad = x_var
        .grad()
        .unwrap()
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .to_vec();

    let core_var = ctx.variable_from(tensor(xs.clone())).unwrap();
    let (tracked_core, core_loss) = ctx
        .with_eager_session(&mut engine, |session| {
            let y = session.gelu_tanh(&core_var)?;
            let value = session.duplicate_value(&y)?;
            let loss = session.reduce_sum(&y, None)?;
            Ok::<_, tenferro_ad::Error>((value, loss))
        })
        .unwrap();
    ctx.with_eager_session(&mut engine, |session| session.backward(&core_loss))
        .unwrap();
    let core_tracked_grad = core_var
        .grad()
        .unwrap()
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .to_vec();

    assert_eq!(
        host_values(&tracked),
        host_values(&tracked_core),
        "tracked eager value differs from core gelu_tanh"
    );
    assert_eq!(
        tracked_grad, core_tracked_grad,
        "tracked eager gradient differs from core gelu_tanh"
    );
}

#[test]
fn gelu_tanh_eager_respects_no_grad_capture_trace_and_dtype_validation() {
    let mut engine = CpuEngine::serial();
    let xs = vec![-2.0, -0.5, 0.0, 0.5, 2.0];
    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_nn::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();
    let ctx = EagerRuntime::with_ad_context(&ad).unwrap();

    // `no_grad` suppresses recording even on a tracked variable.
    let x_var = ctx.variable_from(tensor(xs.clone())).unwrap();
    {
        let _no_grad = ctx.no_grad();
        let y = ctx
            .with_eager_session(&mut engine, |session| {
                EagerNnOps::gelu_tanh(session, &x_var)
            })
            .unwrap();
        assert!(!y.tracks_grad());
    }

    // `capture_trace` records an untracked constant so functional grad works
    // and matches core `gelu_tanh` bitwise.
    let x_const = ctx.constant_from(tensor(xs.clone())).unwrap();
    let (ext_grad, core_grad) = {
        let _capture = ctx.capture_trace();
        ctx.with_eager_session(&mut engine, |session| {
            let y_ext = EagerNnOps::gelu_tanh(session, &x_const)?;
            let loss_ext = session.reduce_sum(&y_ext, None)?;
            let g_ext = session.grad(&loss_ext, &x_const)?;
            let y_core = session.gelu_tanh(&x_const)?;
            let loss_core = session.reduce_sum(&y_core, None)?;
            let g_core = session.grad(&loss_core, &x_const)?;
            Ok::<_, tenferro_ad::Error>((
                session.duplicate_value(&g_ext)?,
                session.duplicate_value(&g_core)?,
            ))
        })
        .unwrap()
    };
    assert_eq!(
        bits(&ext_grad),
        bits(&core_grad),
        "captured eager gradient differs from core gelu_tanh"
    );

    // Unsupported dtype is rejected with a typed error in eager mode.
    let i64_x = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1_i64, 2]).unwrap())
        .unwrap();
    let err = ctx
        .with_eager_session(&mut engine, |session| {
            EagerNnOps::gelu_tanh(session, &i64_x)
        })
        .unwrap_err();
    assert!(
        err.to_string().contains("I64") || err.to_string().contains("unsupported"),
        "unexpected eager dtype error: {err}"
    );
}

/// The one AD rule declares only `x` (primal input 0) as a saved tensor; it
/// never reads the output `y` or any other intermediate.
#[test]
fn gelu_tanh_ad_rule_saves_only_x() {
    let rules = tenferro_nn::semantic_ad_rules().unwrap();
    for mask in [
        rules
            .lookup_linear_transpose(GELU_TANH_FAMILY_ID)
            .unwrap()
            .residual_mask(),
        rules
            .lookup_primal_vjp(GELU_TANH_FAMILY_ID)
            .unwrap()
            .residual_mask(),
    ] {
        assert!(mask.declares_input(0));
        assert!(!mask.declares_input(1));
        assert!(!mask.declares_output(0));
    }
}

/// Reverse mode through `linearize` + `linear_transpose` (without the direct
/// primal-VJP hook) produces the same fixed-input gradient graph as the direct
/// rule and the core op.
#[test]
fn gelu_tanh_fallback_transpose_path_matches_primal_vjp() {
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine, false);
    let xs = vec![-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0];
    let n = xs.len();
    let rules = tenferro_nn::semantic_ad_rules().unwrap();
    let fallback_rules = SemanticExtensionRuleSet::new()
        .with_linearize(rules.lookup_linearize(GELU_TANH_FAMILY_ID).unwrap())
        .unwrap()
        .with_linear_transpose(rules.lookup_linear_transpose(GELU_TANH_FAMILY_ID).unwrap())
        .unwrap();
    let fallback_ad = AdContext::builder()
        .with_semantic_extension_rules(fallback_rules)
        .unwrap()
        .build()
        .unwrap();

    let trace_fallback = TraceContext::new();
    let x_fallback = trace_fallback
        .input_concrete_shape(DType::F64, &[n])
        .unwrap();
    let y_fallback = gelu(&x_fallback);
    let g_fallback = fallback_ad
        .grad(&y_fallback.reduce_sum(None).unwrap(), &x_fallback)
        .unwrap();
    let program_fallback = GraphCompiler::new()
        .compile(&[&g_fallback], &[&x_fallback])
        .unwrap();
    let g_fallback = run(
        &runtime,
        &mut engine,
        &program_fallback,
        &tensor(xs.clone()),
    )
    .remove(0);

    let trace_core = TraceContext::new();
    let x_core = trace_core.input_concrete_shape(DType::F64, &[n]).unwrap();
    let y_core = x_core.gelu_tanh().unwrap();
    let g_core = fallback_ad
        .grad(&y_core.reduce_sum(None).unwrap(), &x_core)
        .unwrap();
    let program_core = GraphCompiler::new()
        .compile(&[&g_core], &[&x_core])
        .unwrap();
    let g_core = run(&runtime, &mut engine, &program_core, &tensor(xs)).remove(0);

    assert_eq!(bits(&g_fallback), bits(&g_core));
}

#[test]
fn gelu_tanh_f32_ad_matches_core_op_on_fixed_inputs() {
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine, false);
    let xs: Vec<f32> = vec![-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0];
    let n = xs.len();
    let input = Tensor::from_vec_col_major(vec![n], xs).unwrap();
    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_nn::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();

    let trace_ext = TraceContext::new();
    let x_ext = trace_ext.input_concrete_shape(DType::F32, &[n]).unwrap();
    let y_ext = gelu(&x_ext);
    let g_ext = ad.grad(&y_ext.reduce_sum(None).unwrap(), &x_ext).unwrap();
    let program_ext = GraphCompiler::new()
        .compile(&[&y_ext, &g_ext], &[&x_ext])
        .unwrap();
    let mut results = run(&runtime, &mut engine, &program_ext, &input);
    let ext_value = results.remove(0);
    let ext_grad = results.remove(0);

    let trace_core = TraceContext::new();
    let x_core = trace_core.input_concrete_shape(DType::F32, &[n]).unwrap();
    let y_core = x_core.gelu_tanh().unwrap();
    let g_core = ad.grad(&y_core.reduce_sum(None).unwrap(), &x_core).unwrap();
    let program_core = GraphCompiler::new()
        .compile(&[&y_core, &g_core], &[&x_core])
        .unwrap();
    let mut results = run(&runtime, &mut engine, &program_core, &input);
    let core_value = results.remove(0);
    let core_grad = results.remove(0);

    let f32_bits = |tensor: &Tensor| {
        tensor
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(f32_bits(&ext_value), f32_bits(&core_value));
    assert_eq!(f32_bits(&ext_grad), f32_bits(&core_grad));
}

#[test]
fn gelu_tanh_jvp_matches_core_op_on_fixed_inputs() {
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine, false);
    let xs = vec![-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0];
    let dxs = vec![1.5, -0.75, 0.25, 1.0, -2.0, 0.5, -1.25];
    let n = xs.len();
    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_nn::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();

    let trace_ext = TraceContext::new();
    let x_ext = trace_ext.input_concrete_shape(DType::F64, &[n]).unwrap();
    let dx_ext = trace_ext
        .from_tensor_concrete_shape(tensor(dxs.clone()))
        .unwrap();
    let dy_ext = ad.jvp(&gelu(&x_ext), &x_ext, &dx_ext).unwrap();
    let program_ext = GraphCompiler::new().compile(&[&dy_ext], &[&x_ext]).unwrap();
    let ext_dy = run(&runtime, &mut engine, &program_ext, &tensor(xs.clone())).remove(0);

    let trace_core = TraceContext::new();
    let x_core = trace_core.input_concrete_shape(DType::F64, &[n]).unwrap();
    let dx_core = trace_core
        .from_tensor_concrete_shape(tensor(dxs.clone()))
        .unwrap();
    let dy_core = ad
        .jvp(&x_core.gelu_tanh().unwrap(), &x_core, &dx_core)
        .unwrap();
    let program_core = GraphCompiler::new()
        .compile(&[&dy_core], &[&x_core])
        .unwrap();
    let core_dy = run(&runtime, &mut engine, &program_core, &tensor(xs.clone())).remove(0);

    assert_eq!(bits(&ext_dy), bits(&core_dy));
    for ((&x, &dx), &dy) in xs.iter().zip(&dxs).zip(ext_dy.as_slice::<f64>().unwrap()) {
        let want = reference_gradient(x) * dx;
        assert!(
            (dy - want).abs() <= 3.0e-15 * want.abs().max(1.0),
            "jvp at {x} with tangent {dx}: {dy} vs {want}"
        );
    }
}

#[test]
fn gelu_tanh_symbolic_shape_ad_matches_core_op() {
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine, false);
    let input = tensor(vec![-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0]);
    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_nn::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();

    let trace_ext = TraceContext::new();
    let x_ext = trace_ext.input_symbolic_shape(DType::F64, 1).unwrap();
    let y_ext = gelu(&x_ext);
    let g_ext = ad.grad(&y_ext.reduce_sum(None).unwrap(), &x_ext).unwrap();
    let program_ext = GraphCompiler::new()
        .compile(&[&y_ext, &g_ext], &[&x_ext])
        .unwrap();
    let mut results = run(&runtime, &mut engine, &program_ext, &input);
    let ext_value = results.remove(0);
    let ext_grad = results.remove(0);

    let trace_core = TraceContext::new();
    let x_core = trace_core.input_symbolic_shape(DType::F64, 1).unwrap();
    let y_core = x_core.gelu_tanh().unwrap();
    let g_core = ad.grad(&y_core.reduce_sum(None).unwrap(), &x_core).unwrap();
    let program_core = GraphCompiler::new()
        .compile(&[&y_core, &g_core], &[&x_core])
        .unwrap();
    let mut results = run(&runtime, &mut engine, &program_core, &input);
    let core_value = results.remove(0);
    let core_grad = results.remove(0);

    assert_eq!(bits(&ext_value), bits(&core_value));
    assert_eq!(
        bits(&ext_grad),
        bits(&core_grad),
        "AD gradient differs from core gelu_tanh"
    );
}

#[test]
fn gelu_tanh_ad_bounded_shape_truncates_and_unknown_extent_is_rejected() {
    use tenferro_ad::semantic_extension::{SemanticAdError, SemanticAdRuleRole};
    use tenferro_ad::semantic_transform::SemanticAdTransformError;
    use tenferro_runtime::program::{
        CoreSemanticOp, ProgramInputSpec, ProgramValueMetadata, SemanticOpRef,
        SemanticProgramBuilder,
    };
    use tenferro_runtime::{DimExpr, ShapeExtent};

    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_nn::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();
    let build = |extent: ShapeExtent<DimExpr>| {
        let mut builder = SemanticProgramBuilder::new();
        let meta = ProgramValueMetadata::from_extents(DType::F64, [extent]);
        let x = builder
            .input(ProgramInputSpec::from_metadata(meta))
            .unwrap();
        let y = builder.add_extension(Arc::new(GeluTanh), &[x]).unwrap()[0];
        builder.finish(&[y]).unwrap()
    };

    let bounded = build(ShapeExtent::UpperBound(DimExpr::Const(8)));
    let vjp = ad.vjp_program(&bounded, &[true], &[true]).unwrap();
    assert!(vjp.frozen().program.operations().any(|operation| matches!(
        operation.op(),
        SemanticOpRef::Core(CoreSemanticOp::DynamicTruncate { axis: 0 })
    )));

    let unknown = build(ShapeExtent::Unknown);
    let error = ad.vjp_program(&unknown, &[true], &[true]).unwrap_err();
    match error {
        SemanticAdTransformError::Extension(SemanticAdError::Unsupported {
            family_id,
            role,
            message,
        }) => {
            assert_eq!(family_id, GELU_TANH_FAMILY_ID);
            assert_eq!(role, SemanticAdRuleRole::PrimalVjp);
            assert!(message.contains("unknown"), "{message}");
        }
        other => panic!("expected typed unsupported error, got {other}"),
    }
}

fn prepared_average(
    runtime: &Runtime,
    engine: &mut CpuEngine,
    program: &CompiledGraph,
    input: &Tensor,
    rounds: usize,
    iters: usize,
) -> std::time::Duration {
    let reads = [TensorRead::from_tensor(input)];
    let target = engine.target();
    let prepared = runtime
        .prepare(program, &reads, std::slice::from_ref(&target))
        .unwrap();
    let mut best = std::time::Duration::MAX;
    for _ in 0..rounds {
        for _ in 0..20 {
            let out = runtime.run(&mut [&mut *engine], &prepared, &reads).unwrap();
            std::hint::black_box(out);
        }
        let start = std::time::Instant::now();
        for _ in 0..iters {
            let out = runtime.run(&mut [&mut *engine], &prepared, &reads).unwrap();
            std::hint::black_box(out);
        }
        best = best.min(start.elapsed() / iters as u32);
    }
    best
}

/// D5 timing smoke test (not run in CI): small fixed input, extension path
/// against core `gelu_tanh`, all measured on the same CPU engine with one
/// worker thread. Run with `--ignored --nocapture --release`, ideally pinned
/// to one CPU (`taskset -c 0`).
#[test]
#[ignore = "timing check; run explicitly, not in CI"]
fn d5_small_input_timing() {
    use std::time::{Duration, Instant};

    const N: usize = 256;
    const ROUNDS: usize = 3;
    const ITERS: usize = 200;
    let xs = values(N);
    let input = tensor(xs.clone());
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine, false);
    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_nn::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();
    let ctx = EagerRuntime::with_ad_context(&ad).unwrap();

    // Direct (concrete tensor): NnOps::gelu_tanh vs CoreOps::gelu_tanh.
    let mut ext_direct_t = Duration::MAX;
    let mut core_direct_t = Duration::MAX;
    for _ in 0..ROUNDS {
        for _ in 0..20 {
            std::hint::black_box(NnOps::gelu_tanh(&input, &mut engine).unwrap());
        }
        let start = Instant::now();
        for _ in 0..ITERS {
            std::hint::black_box(NnOps::gelu_tanh(&input, &mut engine).unwrap());
        }
        ext_direct_t = ext_direct_t.min(start.elapsed() / ITERS as u32);

        for _ in 0..20 {
            std::hint::black_box(CoreOps::gelu_tanh(&input, &mut engine).unwrap());
        }
        let start = Instant::now();
        for _ in 0..ITERS {
            std::hint::black_box(CoreOps::gelu_tanh(&input, &mut engine).unwrap());
        }
        core_direct_t = core_direct_t.min(start.elapsed() / ITERS as u32);
    }

    // Traced forward value and AD value+gradient programs.
    let compile_one = |core: bool, with_grad: bool| {
        let trace = TraceContext::new();
        let x = trace.input_concrete_shape(DType::F64, &[N]).unwrap();
        let y = if core {
            x.gelu_tanh().unwrap()
        } else {
            gelu(&x)
        };
        if with_grad {
            let g = ad.grad(&y.reduce_sum(None).unwrap(), &x).unwrap();
            GraphCompiler::new().compile(&[&y, &g], &[&x]).unwrap()
        } else {
            GraphCompiler::new().compile(&[&y], &[&x]).unwrap()
        }
    };
    let ext_value = compile_one(false, false);
    let core_value = compile_one(true, false);
    let ext_ad = compile_one(false, true);
    let core_ad = compile_one(true, true);

    let mut time_trace =
        |program| prepared_average(&runtime, &mut engine, program, &input, ROUNDS, ITERS);
    let ext_value_t = time_trace(&ext_value);
    let core_value_t = time_trace(&core_value);
    let ext_ad_t = time_trace(&ext_ad);
    let core_ad_t = time_trace(&core_ad);

    // Eager untracked: EagerNnOps::gelu_tanh inside a session, matching core.
    let x_untracked_ext = ctx.constant_from(tensor(xs.clone())).unwrap();
    // Warm up once so module installation is outside the timed loop.
    let _ = ctx
        .with_eager_session(&mut engine, |session| {
            EagerNnOps::gelu_tanh(session, &x_untracked_ext)
        })
        .unwrap();
    let mut ext_eager_t = Duration::MAX;
    for _ in 0..ROUNDS {
        let elapsed = ctx
            .with_eager_session(&mut engine, |session| {
                for _ in 0..20 {
                    let y = EagerNnOps::gelu_tanh(session, &x_untracked_ext)?;
                    std::hint::black_box(y);
                }
                let start = Instant::now();
                for _ in 0..ITERS {
                    let y = EagerNnOps::gelu_tanh(session, &x_untracked_ext)?;
                    std::hint::black_box(y);
                }
                Ok::<_, tenferro_ad::Error>(start.elapsed())
            })
            .unwrap();
        ext_eager_t = ext_eager_t.min(elapsed / ITERS as u32);
    }
    let mut core_eager_t = Duration::MAX;
    for _ in 0..ROUNDS {
        let elapsed = ctx
            .with_eager_session(&mut engine, |session| {
                let x = session.constant_from(tensor(xs.clone()))?;
                for _ in 0..20 {
                    let y = session.gelu_tanh(&x)?;
                    std::hint::black_box(y);
                }
                let start = Instant::now();
                for _ in 0..ITERS {
                    let y = session.gelu_tanh(&x)?;
                    std::hint::black_box(y);
                }
                Ok::<_, tenferro_ad::Error>(start.elapsed())
            })
            .unwrap();
        core_eager_t = core_eager_t.min(elapsed / ITERS as u32);
    }

    // Eager tracked gradient: forward, sum and reverse derivative inside one session.
    let mut time_eager_tracked = |core: bool| {
        let x = ctx.variable_from(tensor(xs.clone())).unwrap();
        let mut best = Duration::MAX;
        for _ in 0..ROUNDS {
            let step = |engine: &mut CpuEngine| -> tenferro_ad::Result<()> {
                ctx.with_eager_session(engine, |session| {
                    let y = if core {
                        session.gelu_tanh(&x)?
                    } else {
                        EagerNnOps::gelu_tanh(session, &x)?
                    };
                    let loss = session.reduce_sum(&y, None)?;
                    std::hint::black_box(session.grad(&loss, &x)?);
                    Ok::<_, tenferro_ad::Error>(())
                })
            };
            for _ in 0..10 {
                step(&mut engine).unwrap();
            }
            let start = Instant::now();
            for _ in 0..ITERS {
                step(&mut engine).unwrap();
            }
            best = best.min(start.elapsed() / ITERS as u32);
        }
        best
    };
    let ext_tracked_t = time_eager_tracked(false);
    let core_tracked_t = time_eager_tracked(true);

    let ratio = |ext: Duration, core: Duration| ext.as_secs_f64() / core.as_secs_f64();
    let us = |duration: Duration| duration.as_secs_f64() * 1.0e6;
    println!(
        "D5 timing (n = {N}, f64, CPU, rounds = {ROUNDS}, iters = {ITERS}):\n\
         direct concrete:    ext {:.2} us, core {:.2} us, ratio {:.3}\n\
         trace value:        ext {:.2} us, core {:.2} us, ratio {:.3}\n\
         AD value+gradient:  ext {:.2} us, core {:.2} us, ratio {:.3}\n\
         eager untracked:    ext {:.2} us, core {:.2} us, ratio {:.3}\n\
         eager tracked grad: ext {:.2} us, core {:.2} us, ratio {:.3}",
        us(ext_direct_t),
        us(core_direct_t),
        ratio(ext_direct_t, core_direct_t),
        us(ext_value_t),
        us(core_value_t),
        ratio(ext_value_t, core_value_t),
        us(ext_ad_t),
        us(core_ad_t),
        ratio(ext_ad_t, core_ad_t),
        us(ext_eager_t),
        us(core_eager_t),
        ratio(ext_eager_t, core_eager_t),
        us(ext_tracked_t),
        us(core_tracked_t),
        ratio(ext_tracked_t, core_tracked_t),
    );
    // The direct, traced, AD and tracked-eager paths are within 1.5x. Untracked
    // eager still crosses tenferro-ad's per-call `prepare_extension_immediate`
    // dispatch boundary (tracked as an upstream tenferro-rs overhead).
    for (name, ext, core, factor) in [
        ("direct concrete", ext_direct_t, core_direct_t, 1.5),
        ("trace value", ext_value_t, core_value_t, 1.5),
        ("AD value+gradient", ext_ad_t, core_ad_t, 1.5),
        ("eager untracked", ext_eager_t, core_eager_t, 2.5),
        ("eager tracked grad", ext_tracked_t, core_tracked_t, 1.5),
    ] {
        assert!(
            ext <= core.mul_f64(factor),
            "{name}: ext {:.2} us exceeds {factor}x core {:.2} us",
            us(ext),
            us(core)
        );
    }
}
