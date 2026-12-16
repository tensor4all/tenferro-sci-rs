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

use tenferro_cpu::CpuEngine;
use tenferro_nn::{gelu_tanh, GeluTanh, GELU_TANH_FAMILY_ID};
use tenferro_runtime::extension::{
    apply, define_extension_runtime, execute_fusible_body, ExtensionAliasDeclaration,
    ExtensionEffectDeclaration, ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::{
    CompiledGraph, DType, ExecutionEngine, ExtensionExecutionContext, ExtensionModule,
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

    // The same graph with the fusible op is one region of three instructions.
    let fused = compile(DType::F64, FUSED_LEN, |x| {
        vec![gelu(&x.neg().unwrap()).exp().unwrap()]
    });
    let before = COUNTED_CALLS.load(Ordering::SeqCst);
    let spliced = run_planned(&runtime, &mut engine, &fused, &x);
    assert_eq!(
        spliced.regions,
        (1, 3),
        "neg, gelu_tanh and exp in one region"
    );
    assert_kernel_calls_match_execution(&spliced, COUNTED_CALLS.load(Ordering::SeqCst) - before);
    assert_eq!(bits(&boundary.outputs[0]), bits(&spliced.outputs[0]));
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
