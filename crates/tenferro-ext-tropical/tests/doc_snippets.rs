//! Executable source of truth for fragment snippets in `docs/tutorials/tropical-extension.md`.

#[test]
fn tropical_extension_5() -> Result<(), Box<dyn std::error::Error>> {
    // snippet: tropical_extension_5
    use tenferro_ext_tropical::{einsum::tropical_einsum_with_argmax, TropicalKind};
    use tenferro_runtime::Tensor;

    let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 3.0, 4.0, 0.0])?;
    let b = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, -1.0, 5.0])?;
    let out = tropical_einsum_with_argmax(TropicalKind::MaxPlus, &[&a, &b], "ij,jk->ik")?;
    // end-snippet
    assert_eq!(out.output.shape(), &[2, 2]);
    Ok(())
}

#[test]
fn tropical_extension_6() -> Result<(), Box<dyn std::error::Error>> {
    // snippet: tropical_extension_6
    use tenferro_cpu::{runtime_engine_id, runtime_engine_registration, CpuEngine};
    use tenferro_ext_tropical::{extension_modules, traced::tropical_dot_general_fused};
    use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};
    let trace = TraceContext::new();

    let a = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64, 3.0, 4.0, 0.0])?;
    let b = trace.from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, -1.0, 5.0])?;
    let out = tropical_dot_general_fused(&a, &b)?;

    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&out], &[])?;
    let mut engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder.register_engine(runtime_engine_registration(&engine)?)?;
    for module in extension_modules::<CpuEngine>(runtime_engine_id()?)? {
        builder.install_extension_module(module)?;
    }
    let runtime = builder.build()?;
    let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
    let mut outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
    let value = outputs.remove(0).into_tensor(&mut engine)?;
    // end-snippet
    assert_eq!(value.shape(), &[2, 2]);
    Ok(())
}
