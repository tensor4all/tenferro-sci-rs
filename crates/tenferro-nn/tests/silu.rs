//! Tests for `tenferro_nn::Silu` forward, fusion splice, eager, traced, JVP, VJP, lowering, and central FD.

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
    x / (1.0 + (-x).exp())
}

fn silu_grad_ref(x: f64) -> f64 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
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

#[test]
fn silu_direct_f64_and_f32_match_formula() {
    let xs = [-10.0_f64, -2.0, -1.0, 0.0, 1.0, 2.0, 10.0];
    let x = Tensor::from_vec_col_major(vec![xs.len()], xs.to_vec()).unwrap();
    let mut eng = CpuEngine::serial();
    let y = x.silu(&mut eng).unwrap();
    for (&xv, &yv) in xs.iter().zip(y.as_slice::<f64>().unwrap()) {
        assert!((yv - silu_ref(xv)).abs() < 1e-14, "x={xv}: got={yv}");
    }

    let xs32: Vec<f32> = xs.iter().map(|&v| v as f32).collect();
    let x32 = Tensor::from_vec_col_major(vec![xs32.len()], xs32.clone()).unwrap();
    let y32 = x32.silu(&mut eng).unwrap();
    for (&xv, &yv) in xs32.iter().zip(y32.as_slice::<f32>().unwrap()) {
        assert!((yv as f64 - silu_ref(xv as f64)).abs() < 1e-6);
    }
}

#[test]
fn silu_traced_runtime_and_fusion_match_standalone() {
    let mut eng = CpuEngine::serial();
    let runtime = build_silu_runtime(&eng);

    let n = 32 * 1024;
    let data: Vec<f64> = (0..n)
        .map(|i| -4.0 + 8.0 * (i as f64) / (n as f64))
        .collect();
    let input = Tensor::from_vec_col_major(vec![n], data).unwrap();
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[n]).unwrap();
    let y = silu(&x).unwrap();
    let program = GraphCompiler::new().compile(&[&y], &[&x]).unwrap();

    let reads = [TensorRead::from_tensor(&input)];
    let prepared = runtime.prepare(&program, &reads, &[eng.target()]).unwrap();
    let out = runtime
        .run(&mut [&mut eng], &prepared, &reads)
        .unwrap()
        .remove(0)
        .into_tensor(&mut eng)
        .unwrap();
    let standalone = input.silu(&mut eng).unwrap();
    for (&a, &b) in out
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .zip(standalone.as_slice::<f64>().unwrap())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn silu_eager_and_ad_vjp_jvp_match_central_fd() {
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

    let xs = [-3.0_f64, -1.0, 0.0, 1.0, 3.0];
    let x = rt
        .variable_from(Tensor::from_vec_col_major(vec![xs.len()], xs.to_vec()).unwrap())
        .unwrap();
    let (y_val, loss) = rt
        .with_eager_session(&mut eng, |s| {
            let y = EagerNnOps::silu(s, &x)?;
            let val = s.duplicate_value(&y)?;
            let loss = s.reduce_sum(&y, None)?;
            Ok::<_, tenferro_ad::Error>((val, loss))
        })
        .unwrap();
    rt.with_eager_session(&mut eng, |s| s.backward(&loss))
        .unwrap();
    let g_vjp = x.grad().unwrap().unwrap();
    let y_slice = y_val.as_slice::<f64>().unwrap();
    let g_slice = g_vjp.as_slice::<f64>().unwrap();
    let h = 1e-6;
    for (i, &xv) in xs.iter().enumerate() {
        let got_y = y_slice[i];
        let got_g = g_slice[i];
        let fd = (silu_ref(xv + h) - silu_ref(xv - h)) / (2.0 * h);
        assert!((got_y - silu_ref(xv)).abs() < 1e-14);
        assert!((got_g - silu_grad_ref(xv)).abs() < 1e-13);
        assert!((got_g - fd).abs() < 1e-8);
    }

    // Verify TracedNnOps trait + JVP evaluated numerically against silu_grad_ref.
    let dxs = [1.5_f64, -0.75, 1.0, -2.0, 0.5];
    let trace = TraceContext::new();
    let tx = trace.input_concrete_shape(DType::F64, &[xs.len()]).unwrap();
    let ty = TracedNnOps::silu(&tx).unwrap();
    let dx = trace
        .from_tensor_concrete_shape(
            Tensor::from_vec_col_major(vec![dxs.len()], dxs.to_vec()).unwrap(),
        )
        .unwrap();
    let dy = ad.jvp(&ty, &tx, &dx).unwrap();
    let jvp_prog = GraphCompiler::new().compile(&[&dy], &[&tx]).unwrap();
    let input = Tensor::from_vec_col_major(vec![xs.len()], xs.to_vec()).unwrap();
    let reads = [TensorRead::from_tensor(&input)];
    let prepared = runtime.prepare(&jvp_prog, &reads, &[eng.target()]).unwrap();
    let jvp_out = runtime
        .run(&mut [&mut eng], &prepared, &reads)
        .unwrap()
        .remove(0)
        .into_tensor(&mut eng)
        .unwrap();
    for ((&xv, &dxv), &got_dy) in xs.iter().zip(&dxs).zip(jvp_out.as_slice::<f64>().unwrap()) {
        let want = silu_grad_ref(xv) * dxv;
        assert!(
            (got_dy - want).abs() < 1e-13,
            "jvp x={xv}: {got_dy} vs {want}"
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
            StdTensorOp::BroadcastInDim { .. } => vec![read(&values, &node.inputs[0])[0]; x.len()],
            StdTensorOp::Neg => read(&values, &node.inputs[0])
                .into_iter()
                .map(|v| -v)
                .collect(),
            StdTensorOp::Exp => read(&values, &node.inputs[0])
                .into_iter()
                .map(f64::exp)
                .collect(),
            StdTensorOp::Add => read(&values, &node.inputs[0])
                .into_iter()
                .zip(read(&values, &node.inputs[1]))
                .map(|(a, b)| a + b)
                .collect(),
            StdTensorOp::Div => read(&values, &node.inputs[0])
                .into_iter()
                .zip(read(&values, &node.inputs[1]))
                .map(|(a, b)| a / b)
                .collect(),
            other => panic!("unexpected op in silu lowering: {other:?}"),
        };
        values[node.outputs[0]] = Some(out);
    }
    values[graph.outputs()[0]].clone().unwrap()
}

#[test]
fn silu_lowers_to_primitive_standard_ops() {
    let xs = [-4.0_f64, -1.0, 0.0, 1.5, 5.0];
    let mut builder = GraphBuilder::<StdTensorOp>::new();
    let x = builder.add_input(TensorInputKey::User { id: 0 });
    let shape = vec![SymDim::from(xs.len())];
    let outcome = Silu
        .lower_to_standard_ops(
            &mut builder,
            &[ValueRef::Local(x)],
            &[DType::F64],
            &[&shape],
        )
        .expect("silu lowers");
    let ExtensionStandardLowering::Lowered(outputs) = outcome else {
        panic!("silu lowering should support static shape");
    };
    assert_eq!(outputs.len(), 1);
    let ValueRef::Local(output) = outputs[0] else {
        panic!("silu lowering returned external output");
    };
    builder.set_outputs(vec![output]);
    let graph = builder.build();

    let got = eval_lowered_f64(&graph, &xs);
    for (&xv, &yv) in xs.iter().zip(&got) {
        assert!((yv - silu_ref(xv)).abs() < 1e-14, "x={xv}: {yv}");
    }
}
