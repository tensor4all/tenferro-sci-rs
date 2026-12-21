//! Runnable tutorial example for `docs/tutorials/tropical-extension.md`.

use tenferro_ad::AdContext;
use tenferro_cpu::{runtime_engine_id, runtime_engine_registration, CpuEngine};
use tenferro_ext_tropical::{
    einsum::tropical_einsum_with_argmax, extension_modules, traced::tropical_dot_general_fused,
    tropical_semantic_ad_rules, TropicalKind,
};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, Tensor, TraceContext};

fn run_traced(out: &tenferro_runtime::TracedTensor) -> Result<Tensor, Box<dyn std::error::Error>> {
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[out], &[])?;
    let mut engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder.register_engine(runtime_engine_registration(&engine)?)?;
    for module in extension_modules::<CpuEngine>(runtime_engine_id()?)? {
        builder.install_extension_module(module)?;
    }
    let runtime = builder.build()?;
    let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
    let mut outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
    Ok(outputs.remove(0).into_tensor(&mut engine)?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Eager tropical einsum with argmax.
    let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 3.0, 4.0, 0.0])?;
    let b = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, -1.0, 5.0])?;
    let eager = tropical_einsum_with_argmax(TropicalKind::MaxPlus, &[&a, &b], "ij,jk->ik")?;

    // Traced fused tropical matmul and reverse-mode AD through unique winners.
    let trace = TraceContext::new();
    let ta = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64, 3.0, 4.0, 0.0])?;
    let tb = trace.from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, -1.0, 5.0])?;
    let tout = tropical_dot_general_fused(&ta, &tb)?;
    let traced_value = run_traced(&tout)?;
    assert_eq!(
        traced_value.as_slice::<f64>()?,
        eager.output.as_slice::<f64>()?
    );

    let ad = AdContext::builder()
        .with_semantic_extension_rules(tropical_semantic_ad_rules()?)?
        .build()?;
    let loss = tout.reduce_sum(Some(&[0, 1]))?;
    let grad_a = ad.grad(&loss, &ta)?;
    let grad_a_value = run_traced(&grad_a)?;
    assert_eq!(grad_a_value.shape(), &[2, 2]);
    // Winners for C[i,k] = max_j(A[i,j] + B[j,k]):
    // (0,0)->j=1, (1,0)->j=0, (0,1)->j=1, (1,1)->j=1, so col-major grad_A = [0, 1, 2, 1].
    assert_eq!(grad_a_value.as_slice::<f64>()?, &[0.0, 1.0, 2.0, 1.0]);

    Ok(())
}
