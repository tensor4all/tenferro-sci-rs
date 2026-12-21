//! Executable source of truth for fragment snippets in `docs/guides/einsum.md`.

#[test]
fn einsum_12() -> Result<(), Box<dyn std::error::Error>> {
    // snippet: einsum_12
    use num_complex::Complex64;
    use tenferro_cpu::CpuEngine;
    use tenferro_einsum::EinsumOps;
    use tenferro_tensor::{
        Tensor, TensorWrite, TypedTensor, TypedTensorView, TypedTensorViewMut, TypedTensorWrite,
    };

    let lhs = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let rhs = Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let mut engine = CpuEngine::serial();
    let product = [&lhs, &rhs].einsum("ij,jk->ik", &mut engine)?;
    assert_eq!(product.as_slice::<f64>()?, &[22.0, 28.0, 49.0, 64.0]);

    let mut product_out = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    [&lhs, &rhs].einsum_into(
        "ij,jk->ik",
        &tenferro_einsum::EinsumOptions::default(),
        &mut engine,
        tenferro_tensor::Dest::overwrite(TensorWrite::from_tensor(&mut product_out)),
    )?;
    assert_eq!(product_out.as_slice::<f64>()?, &[22.0, 28.0, 49.0, 64.0]);

    let complex_lhs = TypedTensor::<Complex64>::from_vec_col_major(
        vec![2, 2],
        vec![
            Complex64::new(1.0, 1.0),
            Complex64::new(2.0, -1.0),
            Complex64::new(3.0, 0.0),
            Complex64::new(4.0, 2.0),
        ],
    )?;
    let complex_rhs = TypedTensor::<Complex64>::from_vec_col_major(
        vec![2, 1],
        vec![Complex64::new(5.0, 0.0), Complex64::new(6.0, -1.0)],
    )?;
    let complex = [&complex_lhs, &complex_rhs].einsum("ij,jk->ik", &mut engine)?;
    assert_eq!(
        complex.as_slice()?,
        &[Complex64::new(23.0, 2.0), Complex64::new(36.0, 3.0)],
    );

    let borrowed = TypedTensorView::from_slice([2, 2], [1, 2], 0, complex_lhs.as_slice()?)?;
    let borrowed_rhs = complex_rhs.as_view();
    let mut borrowed_storage = [Complex64::new(0.0, 0.0); 4];
    let borrowed_out = TypedTensorViewMut::from_slice([2, 1], [2, 4], 1, &mut borrowed_storage)?;
    [borrowed, borrowed_rhs].einsum_into(
        "ij,jk->ik",
        &tenferro_einsum::EinsumOptions::default(),
        &mut engine,
        tenferro_tensor::Dest::overwrite(TypedTensorWrite::from_view(borrowed_out)),
    )?;
    assert_eq!(
        [borrowed_storage[1], borrowed_storage[3]],
        [Complex64::new(23.0, 2.0), Complex64::new(36.0, 3.0)],
    );
    // end-snippet
    Ok(())
}

#[test]
fn einsum_20() -> Result<(), Box<dyn std::error::Error>> {
    // snippet: einsum_20
    use tenferro_cpu::CpuEngine;
    use tenferro_einsum::{EinsumAxis, EinsumNotation, EinsumOps};
    use tenferro_tensor::Tensor;

    let lhs = Tensor::from_vec_col_major(vec![2, 2, 3], vec![1.0_f64; 12])?;
    let rhs = Tensor::from_vec_col_major(vec![1, 3, 2], vec![1.0_f64; 6])?;
    let notation = EinsumNotation::new(
        &[
            &[
                EinsumAxis::Ellipsis,
                EinsumAxis::Label(0),
                EinsumAxis::Label(1),
            ],
            &[
                EinsumAxis::Ellipsis,
                EinsumAxis::Label(1),
                EinsumAxis::Label(2),
            ],
        ],
        &[
            EinsumAxis::Ellipsis,
            EinsumAxis::Label(0),
            EinsumAxis::Label(2),
        ],
    );
    let mut engine = CpuEngine::serial();
    let string_result = [&lhs, &rhs].einsum("...ij,...jk->...ik", &mut engine)?;
    let programmatic_result = [&lhs, &rhs].einsum(&notation, &mut engine)?;
    assert_eq!(string_result.shape(), &[2, 2, 2]);
    assert_eq!(string_result.as_slice::<f64>()?, &[3.0; 8]);
    assert_eq!(programmatic_result.as_slice::<f64>()?, &[3.0; 8]);
    // end-snippet
    Ok(())
}

#[test]
fn einsum_13() -> Result<(), Box<dyn std::error::Error>> {
    // snippet: einsum_13
    use tenferro_cpu::CpuEngine;
    use tenferro_einsum::{ConcreteEinsumPlan, EinsumOps};
    use tenferro_tensor::{Tensor, TensorRead, TensorView, TensorWrite, TypedTensorView};

    let matrix_data = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let matrix = TypedTensorView::from_slice([2, 3], [3, 1], 0, &matrix_data)?;
    let vector = Tensor::from_vec_col_major(vec![3], vec![10.0_f64, 20.0, 30.0])?;
    let inputs = [
        TensorRead::from_view(TensorView::F64(matrix)),
        TensorRead::from_tensor(&vector),
    ];

    let mut engine = CpuEngine::serial();
    let result = inputs.einsum("ij,j->i", &mut engine)?;
    assert_eq!(result.as_slice::<f64>()?, &[140.0, 320.0]);

    let plan = ConcreteEinsumPlan::prepare(
        &inputs.clone(),
        "ij,j->i",
        &tenferro_einsum::EinsumOptions::default(),
    )?;
    let planned = plan.execute(&inputs, &mut engine)?;
    assert_eq!(planned.as_slice::<f64>()?, &[140.0, 320.0]);

    let mut planned_out = Tensor::from_vec_col_major(vec![2], vec![0.0_f64; 2])?;
    let matrix = TypedTensorView::from_slice([2, 3], [3, 1], 0, &matrix_data)?;
    let inputs = [
        TensorRead::from_view(TensorView::F64(matrix)),
        TensorRead::from_tensor(&vector),
    ];
    plan.execute_into(
        &inputs,
        &mut engine,
        tenferro_tensor::Dest::overwrite(TensorWrite::from_tensor(&mut planned_out)),
    )?;
    assert_eq!(planned_out.as_slice::<f64>()?, &[140.0, 320.0]);
    // end-snippet
    Ok(())
}

#[test]
fn einsum_conjugated() -> Result<(), Box<dyn std::error::Error>> {
    // snippet: einsum_conjugated
    use num_complex::Complex64 as C;
    use tenferro_cpu::{CpuEngine, Pool};
    use tenferro_einsum::{ConcreteEinsumPlan, ConjMask, EinsumOps, EinsumOptions};
    use tenferro_runtime::{CoreOps, TypedTensor};
    use tenferro_tensor::Conj;

    let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
    let d = TypedTensor::<C>::from_vec_col_major(
        vec![2, 2],
        vec![
            C::new(1.0, 1.0),
            C::new(0.0, 2.0),
            C::new(3.0, 0.0),
            C::new(1.0, -1.0),
        ],
    )?;
    let weights = |scale: f64| {
        TypedTensor::<C>::from_vec_col_major(
            vec![2],
            vec![C::new(scale, 0.0), C::new(0.5 * scale, 0.0)],
        )
    };

    // Unprepared: D diag(c) D^H in one call. The labels `jk` carry the transpose
    // of the third operand and the mask its conjugation.
    let conj_last = EinsumOptions::default().conj(ConjMask::new([Conj::No, Conj::No, Conj::Yes]));
    let c = weights(1.0)?;
    let chi = [&d, &c, &d].einsum_with("ik,k,jk->ij", &conj_last, &mut engine)?;

    // Prepared, for a loop in which only c changes: conjugate D and prepare the
    // plan once, outside the loop. Each iteration then runs the stored plan on
    // the new weights.
    let d_conj = d.conj(&mut engine)?;
    let plan =
        ConcreteEinsumPlan::prepare(&[&d, &c, &d_conj], "ik,k,jk->ij", &EinsumOptions::default())?;
    for scale in [1.0, 2.0] {
        let c = weights(scale)?;
        let chi_at = plan.execute(&[&d, &c, &d_conj], &mut engine)?;
        assert_eq!(chi_at.shape(), &[2, 2]);
        if scale == 1.0 {
            assert_eq!(chi_at.host_data()?, chi.host_data()?);
        }
    }
    // end-snippet
    Ok(())
}

#[test]
fn einsum_14() -> Result<(), Box<dyn std::error::Error>> {
    // snippet: einsum_14
    use tenferro_cpu::{runtime_engine_id, runtime_engine_registration, CpuEngine};
    use tenferro_einsum::TracedEinsumOps;
    use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, Tensor, TraceContext};
    let trace = TraceContext::new();

    let a = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let b = Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;

    let a_in = trace.input_concrete_shape(a.dtype(), &[2, 3])?;
    let b_in = trace.input_concrete_shape(b.dtype(), &[3, 2])?;
    let c = trace.einsum(&[&a_in, &b_in], "ij,jk->ik")?;
    let program = GraphCompiler::new().compile(&[&c], &[])?;

    let mut engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder.register_engine(runtime_engine_registration(&engine)?)?;
    builder.install_extension_module(tenferro_einsum::extension_module::<CpuEngine>(
        runtime_engine_id()?,
    )?)?;
    let runtime = builder.build()?;
    let reads = [
        tenferro_runtime::TensorRead::from_tensor(&a),
        tenferro_runtime::TensorRead::from_tensor(&b),
    ];
    let prepared = runtime.prepare(&program, &reads, &[engine.target()])?;
    let mut outputs = runtime.run(&mut [&mut engine], &prepared, &reads)?;
    let result = outputs.remove(0).into_tensor(&mut engine)?;

    assert_eq!(result.shape(), &[2, 2]);
    assert_eq!(result.as_slice::<f64>()?, &[22.0, 28.0, 49.0, 64.0]);
    // end-snippet
    Ok(())
}

#[cfg(feature = "autodiff")]
#[test]
fn einsum_15() -> Result<(), Box<dyn std::error::Error>> {
    // snippet: einsum_15
    use tenferro_ad::{EagerRuntime, Tensor};
    use tenferro_cpu::CpuEngine;
    use tenferro_einsum::EagerEinsumOps;

    let ctx = EagerRuntime::new()?;
    let mut engine = CpuEngine::serial();
    let u = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    let v = ctx.variable_from(Tensor::from_vec_col_major(
        vec![3],
        vec![3.0_f64, 4.0, 5.0],
    )?)?;

    let (outer, diag) = ctx.with_eager_session(&mut engine, |s| {
        let outer = s.einsum(&[&u, &v], "i,j->ij")?;
        let diag = s.einsum(&[&v], "i->ii")?;
        Ok::<_, tenferro_einsum::Error>((outer, diag))
    })?;

    assert_eq!(outer.shape(), &[2, 3]);
    let outer_tensor = ctx.with_eager_session(&mut engine, |s| s.duplicate_value(&outer))?;
    assert_eq!(
        outer_tensor.as_slice::<f64>()?,
        &[3.0, 6.0, 4.0, 8.0, 5.0, 10.0],
    );
    assert_eq!(diag.shape(), &[3, 3]);
    let diag_tensor = ctx.with_eager_session(&mut engine, |s| s.duplicate_value(&diag))?;
    assert_eq!(
        diag_tensor.as_slice::<f64>()?,
        &[3.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 5.0],
    );
    // end-snippet
    Ok(())
}

#[test]
fn einsum_16() -> Result<(), Box<dyn std::error::Error>> {
    // snippet: einsum_16
    use tenferro_cpu::{runtime_engine_id, runtime_engine_registration, CpuEngine};
    use tenferro_einsum::{TensorDotAxes, TracedTensordotOps};
    use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};
    let trace = TraceContext::new();

    let lhs = trace.from_vec_col_major(vec![2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let rhs = trace.from_vec_col_major(
        vec![3, 4],
        vec![
            1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    )?;
    let out = lhs.tensordot(&rhs, TensorDotAxes::Count(1))?;

    assert_eq!(out.concrete_shape()?, vec![2, 4]);
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&out], &[])?;
    let mut engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder.register_engine(runtime_engine_registration(&engine)?)?;
    builder.install_extension_module(tenferro_einsum::extension_module::<CpuEngine>(
        runtime_engine_id()?,
    )?)?;
    let runtime = builder.build()?;
    let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
    let mut outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
    let result = outputs.remove(0).into_tensor(&mut engine)?;

    assert_eq!(result.shape(), &[2, 4]);
    assert_eq!(
        result.as_slice::<f64>()?,
        &[22.0, 28.0, 49.0, 64.0, 76.0, 100.0, 103.0, 136.0],
    );
    // end-snippet
    Ok(())
}

#[test]
fn einsum_17() -> Result<(), Box<dyn std::error::Error>> {
    // snippet: einsum_17
    use tenferro_einsum::{EinsumOptimize, EinsumOptions, TracedEinsumOps};
    use tenferro_runtime::{DType, TraceContext};
    let trace = TraceContext::new();

    let a = trace.input_concrete_shape(DType::F64, &[2, 3])?;
    let b = trace.input_concrete_shape(DType::F64, &[3, 2])?;
    let c = trace.einsum_with(
        &[&a, &b],
        "ij,jk->ik",
        &EinsumOptions::default().optimize(EinsumOptimize::False),
    )?;

    assert_eq!(c.rank(), 2);
    assert_eq!(c.try_concrete_shape(), Some(vec![2, 2]));
    // end-snippet
    Ok(())
}
