//! Tests for `tenferro_nn::Silu`: direct `F64`/`F32`, fused `silu(neg(x))`
//! above and below the fusion threshold, eager weighted VJP, traced JVP and
//! second derivative (including overflow-prone tails), unsupported dtypes, and
//! primitive standard-op lowering.

use computegraph::graph::{Graph, GraphBuilder};
use computegraph::types::ValueRef;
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

fn silu_grad_ref(x: f64) -> f64 {
    let a = (-(-x).max(0.0)).exp();
    let b = (-x.max(0.0)).exp();
    let d = a + b;
    let s = a / d;
    let c = b / d;
    s + x * (s * c)
}

fn silu_hess_ref(x: f64) -> f64 {
    let a = (-(-x).max(0.0)).exp();
    let b = (-x.max(0.0)).exp();
    let d = a + b;
    let s = a / d;
    let c = b / d;
    2.0 * s * c + x * (s * c) * (c - s)
}

fn build_silu_runtime(engine: &CpuEngine) -> Runtime {
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(engine).unwrap())
        .unwrap();
    builder
        .install_extension_module(
            tenferro_nn::silu_runtime::extension_module::<CpuEngine>(engine_id).unwrap(),
        )
        .unwrap();
    builder.build().unwrap()
}

fn run_single_f64(
    runtime: &Runtime,
    eng: &mut CpuEngine,
    prog: &tenferro_runtime::CompiledGraph,
    input: &Tensor,
) -> Vec<f64> {
    let reads = [TensorRead::from_tensor(input)];
    let prepared = runtime.prepare(prog, &reads, &[eng.target()]).unwrap();
    runtime
        .run(&mut [eng], &prepared, &reads)
        .unwrap()
        .remove(0)
        .into_tensor(eng)
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .to_vec()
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

    // Unsupported dtype must error loudly.
    let trace = TraceContext::new();
    let xi = trace.input_concrete_shape(DType::I64, &[2]).unwrap();
    assert!(silu(&xi).is_err());
}

#[test]
fn silu_fuses_with_adjacent_neg_above_and_below_floor() {
    let mut eng = CpuEngine::serial();
    let runtime = build_silu_runtime(&eng);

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

        let got = run_single_f64(&runtime, &mut eng, &program, &input);
        let standalone = neg_input.silu(&mut eng).unwrap();
        for (&a, &b) in got.iter().zip(standalone.as_slice::<f64>().unwrap()) {
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch for n={n}");
        }
    }
}

#[test]
fn silu_ad_vjp_jvp_and_second_derivative_are_stable_on_tails() {
    let rules = semantic_ad_rules().unwrap();
    assert!(rules.lookup_linearize(SILU_FAMILY_ID).is_some());
    assert!(rules.lookup_linear_transpose(SILU_FAMILY_ID).is_some());
    assert!(rules.lookup_primal_vjp(SILU_FAMILY_ID).is_some());

    let ad = AdContext::builder()
        .with_semantic_extension_rules(rules)
        .unwrap()
        .build()
        .unwrap();
    let rt = EagerRuntime::with_ad_context(&ad).unwrap();
    let mut eng = CpuEngine::serial();
    let runtime = build_silu_runtime(&eng);

    // Weighted eager VJP (non-unit cotangent weights) + finite differences.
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
    let jvp_out = run_single_f64(
        &runtime,
        &mut eng,
        &GraphCompiler::new().compile(&[&dy], &[&tx]).unwrap(),
        &input,
    );
    let hess_out = run_single_f64(
        &runtime,
        &mut eng,
        &GraphCompiler::new().compile(&[&d2], &[&tx]).unwrap(),
        &input,
    );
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
    assert!(Silu.fusible_elementwise_body(DType::F64).is_some());
}

fn eval_lowered_f64(graph: &Graph<StdTensorOp>, x: &[f64]) -> Vec<f64> {
    let mut values: Vec<Option<Vec<f64>>> = vec![None; graph.values().len()];
    values[graph.inputs()[0]] = Some(x.to_vec());
    let read = |values: &[Option<Vec<f64>>], input: &ValueRef<StdTensorOp>| -> Vec<f64> {
        let ValueRef::Local(id) = input else {
            panic!("external input")
        };
        values[*id].clone().expect("operand evaluated before use")
    };
    for node in graph.operations() {
        let out = match &node.operation {
            StdTensorOp::Constant { dtype, bytes } => {
                assert_eq!(*dtype, DType::F64);
                vec![f64::from_le_bytes(bytes.as_slice().try_into().unwrap())]
            }
            StdTensorOp::BroadcastInDim { shape, dims } => {
                assert!(dims.is_empty());
                assert_eq!(shape.len(), 1);
                vec![read(&values, &node.inputs[0])[0]; x.len()]
            }
            StdTensorOp::Neg => read(&values, &node.inputs[0])
                .into_iter()
                .map(|v| -v)
                .collect(),
            StdTensorOp::Exp => read(&values, &node.inputs[0])
                .into_iter()
                .map(f64::exp)
                .collect(),
            StdTensorOp::Maximum => {
                let a = read(&values, &node.inputs[0]);
                let b = read(&values, &node.inputs[1]);
                assert_eq!(a.len(), b.len());
                a.into_iter().zip(b).map(|(u, v)| u.max(v)).collect()
            }
            StdTensorOp::Add => {
                let a = read(&values, &node.inputs[0]);
                let b = read(&values, &node.inputs[1]);
                assert_eq!(a.len(), b.len());
                a.into_iter().zip(b).map(|(u, v)| u + v).collect()
            }
            StdTensorOp::Div => {
                let a = read(&values, &node.inputs[0]);
                let b = read(&values, &node.inputs[1]);
                assert_eq!(a.len(), b.len());
                a.into_iter().zip(b).map(|(u, v)| u / v).collect()
            }
            StdTensorOp::Mul => {
                let a = read(&values, &node.inputs[0]);
                let b = read(&values, &node.inputs[1]);
                assert_eq!(a.len(), b.len());
                a.into_iter().zip(b).map(|(u, v)| u * v).collect()
            }
            other => panic!("unexpected op in silu lowering: {other:?}"),
        };
        values[node.outputs[0]] = Some(out);
    }
    values[graph.outputs()[0]].clone().unwrap()
}

fn eval_lowered_f32(graph: &Graph<StdTensorOp>, x: &[f32]) -> Vec<f32> {
    let mut values: Vec<Option<Vec<f32>>> = vec![None; graph.values().len()];
    values[graph.inputs()[0]] = Some(x.to_vec());
    let read = |values: &[Option<Vec<f32>>], input: &ValueRef<StdTensorOp>| -> Vec<f32> {
        let ValueRef::Local(id) = input else {
            panic!("external input")
        };
        values[*id].clone().expect("operand evaluated before use")
    };
    for node in graph.operations() {
        let out = match &node.operation {
            StdTensorOp::Constant { dtype, bytes } => {
                assert_eq!(*dtype, DType::F32);
                vec![f32::from_le_bytes(bytes.as_slice().try_into().unwrap())]
            }
            StdTensorOp::BroadcastInDim { shape, dims } => {
                assert!(dims.is_empty());
                assert_eq!(shape.len(), 1);
                vec![read(&values, &node.inputs[0])[0]; x.len()]
            }
            StdTensorOp::Neg => read(&values, &node.inputs[0])
                .into_iter()
                .map(|v| -v)
                .collect(),
            StdTensorOp::Exp => read(&values, &node.inputs[0])
                .into_iter()
                .map(f32::exp)
                .collect(),
            StdTensorOp::Maximum => {
                let a = read(&values, &node.inputs[0]);
                let b = read(&values, &node.inputs[1]);
                assert_eq!(a.len(), b.len());
                a.into_iter().zip(b).map(|(u, v)| u.max(v)).collect()
            }
            StdTensorOp::Add => {
                let a = read(&values, &node.inputs[0]);
                let b = read(&values, &node.inputs[1]);
                assert_eq!(a.len(), b.len());
                a.into_iter().zip(b).map(|(u, v)| u + v).collect()
            }
            StdTensorOp::Div => {
                let a = read(&values, &node.inputs[0]);
                let b = read(&values, &node.inputs[1]);
                assert_eq!(a.len(), b.len());
                a.into_iter().zip(b).map(|(u, v)| u / v).collect()
            }
            StdTensorOp::Mul => {
                let a = read(&values, &node.inputs[0]);
                let b = read(&values, &node.inputs[1]);
                assert_eq!(a.len(), b.len());
                a.into_iter().zip(b).map(|(u, v)| u * v).collect()
            }
            other => panic!("unexpected op in silu lowering: {other:?}"),
        };
        values[node.outputs[0]] = Some(out);
    }
    values[graph.outputs()[0]].clone().unwrap()
}

#[test]
fn silu_lowers_to_stable_primitive_standard_ops_and_rejects_invalid_inputs() {
    // F64 static shape including negative tail.
    let xs = [-710.0_f64, -4.0, -1.0, 0.0, 1.5, 37.0, 710.0];
    let mut builder = GraphBuilder::<StdTensorOp>::new();
    let x = builder.add_input(TensorInputKey::User { id: 0 });
    let shape = vec![SymDim::from(xs.len())];
    let ExtensionStandardLowering::Lowered(outputs) = Silu
        .lower_to_standard_ops(
            &mut builder,
            &[ValueRef::Local(x)],
            &[DType::F64],
            &[&shape],
        )
        .expect("f64 silu lowers")
    else {
        panic!("expected Lowered");
    };
    let ValueRef::Local(out_id) = outputs[0] else {
        panic!("external output");
    };
    builder.set_outputs(vec![out_id]);
    let got = eval_lowered_f64(&builder.build(), &xs);
    for (&xv, &yv) in xs.iter().zip(&got) {
        let want = silu_ref(xv);
        assert!(yv.is_finite());
        assert!((yv - want).abs() <= 1e-14 * want.abs().max(1e-306));
    }

    // F32 static shape including x = -89 negative tail (no underflow to -0).
    let xs32 = [-89.0_f32, -4.0, 0.0, 1.5, 37.0, 89.0];
    let mut b32 = GraphBuilder::<StdTensorOp>::new();
    let x32 = b32.add_input(TensorInputKey::User { id: 0 });
    let s32 = vec![SymDim::from(xs32.len())];
    let ExtensionStandardLowering::Lowered(o32) = Silu
        .lower_to_standard_ops(&mut b32, &[ValueRef::Local(x32)], &[DType::F32], &[&s32])
        .expect("f32 silu lowers")
    else {
        panic!("expected Lowered");
    };
    let ValueRef::Local(out32) = o32[0] else {
        panic!("external output");
    };
    b32.set_outputs(vec![out32]);
    let got32 = eval_lowered_f32(&b32.build(), &xs32);
    for (&xv, &yv) in xs32.iter().zip(&got32) {
        let want = silu_ref(xv as f64);
        assert!(
            yv.is_finite() && (xv != -89.0 || yv < 0.0),
            "f32 x={xv}: {yv}"
        );
        assert!(((yv as f64) - want).abs() <= 1e-6 * want.abs().max(1e-38));
    }

    // Symbolic shape -> Unsupported; invalid dtype / arity -> Err.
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
            &[&s32]
        )
        .is_err());
    assert!(Silu
        .lower_to_standard_ops(&mut b_sym, &[], &[DType::F64], &[&s32])
        .is_err());
}
