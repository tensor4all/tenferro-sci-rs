//! Tests for `tenferro_nn::Silu`: direct `F64`/`F32`, planned `silu(neg(x))`
//! regions above and below the fusion threshold, eager weighted VJP, traced JVP and
//! second derivative (including overflow-prone tails), unsupported dtypes, and
//! primitive standard-op lowering.

mod common;

use std::sync::Arc;

use common::{evaluate, lowered};
use computegraph::graph::GraphBuilder;
use computegraph::types::ValueRef;
use tenferro_ad::semantic_extension::SemanticExtensionRuleSet;
use tenferro_ad::{AdContext, EagerRuntime};
use tenferro_cpu::CpuEngine;
use tenferro_nn::{semantic_ad_rules, silu, EagerNnOps, NnOps, Silu, TracedNnOps, SILU_FAMILY_ID};
use tenferro_runtime::extension::{ExtensionOp, ExtensionStandardLowering, SymDim};
use tenferro_runtime::{
    DType, ExecutionEngine, GraphCompiler, Runtime, StdTensorOp, Tensor, TensorInputKey,
    TensorRead, TraceContext,
};

fn silu_ref(x: f64) -> f64 {
    if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        x * (e / (1.0 + e))
    }
}

// Use a single exponential and the symmetry of the logistic density,
// independently of the two Maximum nodes emitted by the AD rule.
fn sigmoid_and_slope(x: f64) -> (f64, f64) {
    let e = (-x.abs()).exp();
    let denom = 1.0 + e;
    let s = if x < 0.0 { e / denom } else { 1.0 / denom };
    (s, e / (denom * denom))
}

fn silu_grad_ref(x: f64) -> f64 {
    let (s, slope) = sigmoid_and_slope(x);
    s + x * slope
}

fn silu_hess_ref(x: f64) -> f64 {
    let (s, slope) = sigmoid_and_slope(x);
    slope * (2.0 + x * (1.0 - 2.0 * s))
}

fn build_silu_runtime(
    engine: &CpuEngine,
    module: Arc<dyn tenferro_runtime::ExtensionModule>,
) -> Runtime {
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(engine).unwrap())
        .unwrap();
    builder.install_extension_module(module).unwrap();
    builder.build().unwrap()
}

fn silu_runtime(engine: &CpuEngine) -> Runtime {
    let id = tenferro_cpu::runtime_engine_id().unwrap();
    build_silu_runtime(
        engine,
        tenferro_nn::silu_runtime::extension_module::<CpuEngine>(id).unwrap(),
    )
}

fn ad_context(rules: SemanticExtensionRuleSet) -> AdContext {
    AdContext::builder()
        .with_semantic_extension_rules(rules)
        .unwrap()
        .build()
        .unwrap()
}

fn run_single(
    runtime: &Runtime,
    eng: &mut CpuEngine,
    prog: &tenferro_runtime::CompiledGraph,
    input: &Tensor,
) -> Tensor {
    let reads = [TensorRead::from_tensor(input)];
    let prepared = runtime.prepare(prog, &reads, &[eng.target()]).unwrap();
    runtime
        .run(&mut [eng], &prepared, &reads)
        .unwrap()
        .remove(0)
        .into_tensor(eng)
        .unwrap()
}

#[test]
fn silu_direct_f64_and_f32_match_formula_including_tails() {
    let xs = [-710.0_f64, -50.0, -2.0, -1.0, 0.0, 1.0, 2.0, 37.0, 710.0];
    let x = Tensor::from_vec_col_major(vec![xs.len()], xs.to_vec()).unwrap();
    let mut eng = CpuEngine::serial();
    let y = x.silu(&mut eng).unwrap();
    for (&xv, &yv) in xs.iter().zip(y.as_slice::<f64>().unwrap()) {
        let want = silu_ref(xv);
        assert!(yv.is_finite(), "non-finite f64 silu at x={xv}: {yv}");
        assert!(
            (yv - want).abs() <= 1e-14 * want.abs().max(1e-306),
            "x={xv}: {yv} vs {want}"
        );
    }

    let xs32: Vec<f32> = [-89.0_f32, -50.0, -2.0, -1.0, 0.0, 1.0, 2.0, 37.0, 89.0].to_vec();
    let x32 = Tensor::from_vec_col_major(vec![xs32.len()], xs32.clone()).unwrap();
    let y32 = x32.silu(&mut eng).unwrap();
    for (&xv, &yv) in xs32.iter().zip(y32.as_slice::<f32>().unwrap()) {
        let want = silu_ref(xv as f64);
        assert!(yv.is_finite(), "non-finite f32 silu at x={xv}: {yv}");
        assert!(
            ((yv as f64) - want).abs() <= 1e-6 * want.abs().max(1e-38),
            "f32 x={xv}: {yv} vs {want}"
        );
    }

    let integers = Tensor::from_vec_col_major(vec![2], vec![1_i64, 2]).unwrap();
    assert!(matches!(
        integers.silu(&mut eng),
        Err(tenferro_tensor::Error::UnsupportedDType {
            dtype: DType::I64,
            ..
        })
    ));
    let trace = TraceContext::new();
    let xi = trace.input_concrete_shape(DType::I64, &[2]).unwrap();
    let tenferro_nn::Error::Runtime(err) = silu(&xi).unwrap_err() else {
        panic!("expected a runtime dtype error")
    };
    assert_eq!(
        err.kind(),
        tenferro_tensor::ErrorKind::Unsupported,
        "{err:?}"
    );
}

// Only the region test installs this module, so other tests cannot
// contribute to its call count.
mod counted_runtime {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tenferro_nn::{Silu, SILU_FAMILY_ID};
    use tenferro_runtime::extension::{define_extension_runtime, execute_fusible_body};
    use tenferro_runtime::{ExtensionExecutionContext, Tensor, TensorRead};
    use tenferro_tensor::Engine;

    static CALLS: AtomicUsize = AtomicUsize::new(0);

    pub(super) fn calls() -> usize {
        CALLS.load(Ordering::Relaxed)
    }

    fn counted_silu<B: Engine + ?Sized>(
        op: &Silu,
        inputs: &[TensorRead<'_>],
        context: &mut ExtensionExecutionContext<'_, B>,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        CALLS.fetch_add(1, Ordering::Relaxed);
        execute_fusible_body(op, inputs, context.backend_mut())
    }

    define_extension_runtime! {
        runtime = CountedSiluRuntime,
        family_id = SILU_FAMILY_ID,
        op_type = Silu,
        execute_reads = counted_silu,
    }
}

#[test]
fn silu_splices_into_neg_region_above_and_below_fusion_floor() {
    let mut eng = CpuEngine::serial();
    let id = tenferro_cpu::runtime_engine_id().unwrap();
    let runtime = build_silu_runtime(
        &eng,
        counted_runtime::extension_module::<CpuEngine>(id).unwrap(),
    );

    for n in [32 * 1024_usize, 1000_usize] {
        let data: Vec<f64> = (0..n)
            .map(|i| -4.0 + 8.0 * (i as f64) / (n as f64))
            .collect();
        let neg_data: Vec<f64> = data.iter().map(|v| -v).collect();
        let input = Tensor::from_vec_col_major(vec![n], data).unwrap();
        let neg_input = Tensor::from_vec_col_major(vec![n], neg_data).unwrap();

        let trace = TraceContext::new();
        let x = trace.input_concrete_shape(DType::F64, &[n]).unwrap();
        let y = silu(&x.neg().unwrap()).unwrap();
        let program = GraphCompiler::new().compile(&[&y], &[&x]).unwrap();

        let reads = [TensorRead::from_tensor(&input)];
        let prepared = runtime.prepare(&program, &reads, &[eng.target()]).unwrap();
        assert_eq!(
            prepared.elementwise_region_summary(),
            (1, 2),
            "neg and silu, n={n}"
        );
        let before = counted_runtime::calls();
        let output = runtime
            .run(&mut [&mut eng], &prepared, &reads)
            .unwrap()
            .remove(0)
            .into_tensor(&mut eng)
            .unwrap();
        let calls = counted_runtime::calls() - before;
        // The CPU executor in tenferro 0.19 declines regions with SiLU
        // even above the size floor. A fused run must skip the kernel.
        let (fused, fallback) = prepared.elementwise_region_execution_counts();
        eprintln!("n={n} fused={fused} fallback={fallback} silu_kernel_calls={calls}");
        match (fused, fallback) {
            (1, 0) => assert_eq!(calls, 0, "fused region, n={n}"),
            (0, 1) => assert_eq!(calls, 1, "per-op fallback, n={n}"),
            other => panic!("expected one executed region, got {other:?} for n={n}"),
        }
        let got = output.as_slice::<f64>().unwrap();
        assert_eq!(got.len(), n);
        let standalone = neg_input.silu(&mut eng).unwrap();
        for (&a, &b) in got.iter().zip(standalone.as_slice::<f64>().unwrap()) {
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch for n={n}");
        }
    }
}

#[test]
fn silu_ad_vjp_jvp_and_second_derivative_are_stable_on_tails() {
    let ad = ad_context(semantic_ad_rules().unwrap());
    let rt = EagerRuntime::with_ad_context(&ad).unwrap();
    let mut eng = CpuEngine::serial();
    let runtime = silu_runtime(&eng);

    // Weighted eager VJP against the analytical derivative.
    let xs = [-710.0_f64, -50.0, -3.0, -1.0, 0.0, 1.0, 3.0, 37.0, 710.0];
    let ws = [1.0_f64, 1.0, -1.5, 0.75, 2.0, -0.5, 1.25, 1.0, -1.0];
    let x = rt
        .variable_from(Tensor::from_vec_col_major(vec![xs.len()], xs.to_vec()).unwrap())
        .unwrap();
    let w = rt
        .constant_from(Tensor::from_vec_col_major(vec![ws.len()], ws.to_vec()).unwrap())
        .unwrap();
    let (y_val, loss) = rt
        .with_eager_session(&mut eng, |s| {
            let y = EagerNnOps::silu(s, &x)?;
            let val = s.duplicate_value(&y)?;
            let wy = s.mul(&y, &w)?;
            let loss = s.reduce_sum(&wy, None)?;
            Ok::<_, tenferro_ad::Error>((val, loss))
        })
        .unwrap();
    rt.with_eager_session(&mut eng, |s| s.backward(&loss))
        .unwrap();
    let g_vjp = x.grad().unwrap().unwrap();
    let y_slice = y_val.as_slice::<f64>().unwrap();
    let g_slice = g_vjp.as_slice::<f64>().unwrap();
    for (i, (&xv, &wv)) in xs.iter().zip(&ws).enumerate() {
        let want_y = silu_ref(xv);
        let want_g = wv * silu_grad_ref(xv);
        assert!((y_slice[i] - want_y).abs() <= 1e-14 * want_y.abs().max(1e-306));
        assert!(g_slice[i].is_finite(), "non-finite VJP at x={xv}");
        assert!(
            (g_slice[i] - want_g).abs() <= 1e-13 * want_g.abs().max(1e-306),
            "vjp x={xv}: {} vs {want_g}",
            g_slice[i]
        );
    }

    // Traced JVP + second-order JVP (no exp overflow / NaN at x=-710 or cancellation at x=+37).
    let dxs = [1.0_f64, 1.0, 1.5, -0.75, 1.0, -2.0, 0.5, 1.0, 1.0];
    let trace = TraceContext::new();
    let tx = trace.input_concrete_shape(DType::F64, &[xs.len()]).unwrap();
    let ty = TracedNnOps::silu(&tx).unwrap();
    let dx = trace
        .from_tensor_concrete_shape(
            Tensor::from_vec_col_major(vec![dxs.len()], dxs.to_vec()).unwrap(),
        )
        .unwrap();
    let ones = trace
        .from_tensor_concrete_shape(
            Tensor::from_vec_col_major(vec![xs.len()], vec![1.0_f64; xs.len()]).unwrap(),
        )
        .unwrap();
    let dy = ad.jvp(&ty, &tx, &dx).unwrap();
    let d1 = ad.jvp(&ty, &tx, &ones).unwrap();
    let d2 = ad.jvp(&d1, &tx, &ones).unwrap();

    let input = Tensor::from_vec_col_major(vec![xs.len()], xs.to_vec()).unwrap();
    let jvp_out = run_single(
        &runtime,
        &mut eng,
        &GraphCompiler::new().compile(&[&dy], &[&tx]).unwrap(),
        &input,
    );
    let hess_out = run_single(
        &runtime,
        &mut eng,
        &GraphCompiler::new().compile(&[&d2], &[&tx]).unwrap(),
        &input,
    );
    let jvp_out = jvp_out.as_slice::<f64>().unwrap();
    let hess_out = hess_out.as_slice::<f64>().unwrap();
    for (i, (&xv, &dxv)) in xs.iter().zip(&dxs).enumerate() {
        let want_dy = silu_grad_ref(xv) * dxv;
        assert!(jvp_out[i].is_finite(), "non-finite JVP at x={xv}");
        assert!(
            (jvp_out[i] - want_dy).abs() <= 1e-13 * want_dy.abs().max(1e-306),
            "jvp x={xv}: {} vs {want_dy}",
            jvp_out[i]
        );
        let want_h = silu_hess_ref(xv);
        assert!(
            hess_out[i].is_finite(),
            "non-finite 2nd deriv at x={xv}: {}",
            hess_out[i]
        );
        assert!(
            (hess_out[i] - want_h).abs() <= 1e-12 * want_h.abs().max(1e-306),
            "hess x={xv}: {} vs {want_h}",
            hess_out[i]
        );
    }
}

#[test]
fn silu_symbolic_f32_transpose_matches_primal_vjp_and_reference() {
    let rules = semantic_ad_rules().unwrap();
    let transpose = rules.lookup_linear_transpose(SILU_FAMILY_ID).unwrap();
    let vjp = rules.lookup_primal_vjp(SILU_FAMILY_ID).unwrap();
    for mask in [transpose.residual_mask(), vjp.residual_mask()] {
        assert!(mask.declares_input(0));
        assert!(!mask.declares_input(1));
        assert!(!mask.declares_output(0));
    }
    let fallback = SemanticExtensionRuleSet::new()
        .with_linearize(rules.lookup_linearize(SILU_FAMILY_ID).unwrap())
        .unwrap()
        .with_linear_transpose(transpose)
        .unwrap();
    let mut engine = CpuEngine::serial();
    let runtime = silu_runtime(&engine);
    let xs = [-89.0_f32, -3.0, -1.0, 0.0, 1.0, 3.0, 37.0, 89.0];
    let input = Tensor::from_vec_col_major(vec![xs.len()], xs.to_vec()).unwrap();
    let [direct, transposed] = [rules, fallback].map(|registry| {
        let ad = ad_context(registry);
        let trace = TraceContext::new();
        let x = trace.input_symbolic_shape(DType::F32, 1).unwrap();
        let loss = silu(&x).unwrap().reduce_sum(None).unwrap();
        let grad = ad.grad(&loss, &x).unwrap();
        let prog = GraphCompiler::new().compile(&[&grad], &[&x]).unwrap();
        run_single(&runtime, &mut engine, &prog, &input)
    });
    let values = direct.as_slice::<f32>().unwrap();
    assert_eq!(values, transposed.as_slice::<f32>().unwrap());
    assert_eq!(values.len(), xs.len());
    for (&x, &got) in xs.iter().zip(values) {
        let want = silu_grad_ref(f64::from(x));
        assert!(
            (f64::from(got) - want).abs() <= 2e-6 * want.abs().max(1e-38),
            "f32 gradient x={x}: {got} vs {want}"
        );
    }
}

#[test]
fn silu_ad_truncates_bounded_axes_and_rejects_unknown_extents() {
    use tenferro_ad::semantic_extension::{SemanticAdError, SemanticAdRuleRole};
    use tenferro_ad::semantic_transform::SemanticAdTransformError;
    use tenferro_runtime::program::{
        CoreSemanticOp, ProgramInputSpec, ProgramValueMetadata, SemanticOpRef,
        SemanticProgramBuilder,
    };
    use tenferro_runtime::{DimExpr, ShapeExtent};

    let ad = ad_context(semantic_ad_rules().unwrap());
    let build = |extent| {
        let mut builder = SemanticProgramBuilder::new();
        let meta = ProgramValueMetadata::from_extents(DType::F64, [extent]);
        let x = builder
            .input(ProgramInputSpec::from_metadata(meta))
            .unwrap();
        let y = builder.add_extension(Arc::new(Silu), &[x]).unwrap()[0];
        builder.finish(&[y]).unwrap()
    };
    let bounded = build(ShapeExtent::UpperBound(DimExpr::Const(8)));
    let vjp = ad.vjp_program(&bounded, &[true], &[true]).unwrap();
    assert!(vjp.frozen().program.operations().any(|op| matches!(
        op.op(),
        SemanticOpRef::Core(CoreSemanticOp::DynamicTruncate { axis: 0 })
    )));
    let unknown = build(ShapeExtent::Unknown);
    let err = ad.vjp_program(&unknown, &[true], &[true]).unwrap_err();
    assert!(
        matches!(&err,
            SemanticAdTransformError::Extension(SemanticAdError::Unsupported {
                family_id: SILU_FAMILY_ID,
                role: SemanticAdRuleRole::PrimalVjp,
                message,
            }) if message.contains("unknown")
        ),
        "{err:?}"
    );
}

#[test]
fn silu_eager_respects_recording_mode_runtime_and_dtype() {
    let mut engine = CpuEngine::serial();
    let ad = ad_context(semantic_ad_rules().unwrap());
    let rt = EagerRuntime::with_ad_context(&ad).unwrap();
    let xs = [-2.0_f64, 0.0, 1.5];
    let tensor = || Tensor::from_vec_col_major(vec![xs.len()], xs.to_vec()).unwrap();
    let tracked = rt.variable_from(tensor()).unwrap();
    {
        let _guard = rt.no_grad();
        let y = rt
            .with_eager_session(&mut engine, |s| EagerNnOps::silu(s, &tracked))
            .unwrap();
        assert!(!y.tracks_grad());
    }
    let constant = rt.constant_from(tensor()).unwrap();
    let grad = {
        let _guard = rt.capture_trace();
        rt.with_eager_session(&mut engine, |s| {
            let y = EagerNnOps::silu(s, &constant)?;
            let loss = s.reduce_sum(&y, None)?;
            let grad = s.grad(&loss, &constant)?;
            s.duplicate_value(&grad)
        })
        .unwrap()
    };
    for (&x, &got) in xs.iter().zip(grad.as_slice::<f64>().unwrap()) {
        let want = silu_grad_ref(x);
        assert!(
            (got - want).abs() <= 1e-14,
            "captured gradient x={x}: {got} vs {want}"
        );
    }
    let foreign = EagerRuntime::new()
        .unwrap()
        .constant_from(tensor())
        .unwrap();
    let err = rt
        .with_eager_session(&mut engine, |s| EagerNnOps::silu(s, &foreign))
        .unwrap_err();
    assert!(
        matches!(err, tenferro_ad::Error::ContextMismatch { .. }),
        "{err:?}"
    );
    let integers = rt
        .constant_from(Tensor::from_vec_col_major(vec![1], vec![1_i64]).unwrap())
        .unwrap();
    let err = rt
        .with_eager_session(&mut engine, |s| EagerNnOps::silu(s, &integers))
        .unwrap_err();
    assert_eq!(
        err.kind(),
        tenferro_tensor::ErrorKind::Unsupported,
        "{err:?}"
    );
}

#[test]
fn silu_lowering_matches_formula_including_tails() {
    // F64 static shape including negative tail.
    let xs = [-710.0_f64, -4.0, -1.0, 0.0, 1.5, 37.0, 710.0];
    let graph = lowered(&Silu, DType::F64, &[xs.len()]);
    let got = evaluate(&graph, &xs);
    for (&xv, &yv) in xs.iter().zip(&got) {
        let want = silu_ref(xv);
        assert!(yv.is_finite());
        assert!((yv - want).abs() <= 1e-14 * want.abs().max(1e-306));
    }

    // F32 static shape including x = -89 negative tail (no underflow to -0).
    let xs32 = [-89.0_f32, -4.0, 0.0, 1.5, 37.0, 89.0];
    let graph32 = lowered(&Silu, DType::F32, &[xs32.len()]);
    let got32 = evaluate(&graph32, &xs32);
    for (&xv, &yv) in xs32.iter().zip(&got32) {
        let want = silu_ref(xv as f64);
        assert!(
            yv.is_finite() && (xv != -89.0 || yv < 0.0),
            "f32 x={xv}: {yv}"
        );
        assert!(((yv as f64) - want).abs() <= 1e-6 * want.abs().max(1e-38));
    }

    let scalar = lowered(&Silu, DType::F32, &[]);
    let value = evaluate(&scalar, &[1.0_f32])[0];
    assert!((f64::from(value) - silu_ref(1.0)).abs() <= 1e-7);
    assert!(evaluate(&scalar, &[f32::NAN])[0].is_nan());
}

#[test]
fn silu_lowering_rejects_bad_metadata_and_defers_symbolic_shapes() {
    let shape = [SymDim::from(2_usize)];
    let mut b_sym = GraphBuilder::<StdTensorOp>::new();
    let x_sym = b_sym.add_input(TensorInputKey::User { id: 0 });
    let sym = vec![SymDim::tensor_axis(0, 0)];
    assert!(matches!(
        Silu.lower_to_standard_ops(
            &mut b_sym,
            &[ValueRef::Local(x_sym)],
            &[DType::F64],
            &[&sym]
        ),
        Ok(ExtensionStandardLowering::Unsupported)
    ));
    assert!(Silu
        .lower_to_standard_ops(
            &mut b_sym,
            &[ValueRef::Local(x_sym)],
            &[DType::I64],
            &[&shape]
        )
        .is_err());
    assert!(Silu
        .lower_to_standard_ops(&mut b_sym, &[], &[DType::F64], &[&shape])
        .is_err());
}
