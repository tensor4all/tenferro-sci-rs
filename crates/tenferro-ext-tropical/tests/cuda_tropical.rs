//! CUDA execution tests for `tenferro-ext-tropical` compositional traced paths.
//!
//! `tropical_dot_general` and `tropical_reduce_sum` compose core tenferro graph
//! operations (`BroadcastInDim`, `Add`, `ReduceMax`) so they execute natively on
//! `CudaEngine` with explicit upload/download boundaries.
//!
//! Ignored by default because it needs an NVIDIA CUDA device; GPU lanes run it
//! with `--ignored` / `--include-ignored`, and a missing device fails rather
//! than silently passing.
#![cfg(feature = "cuda")]

use tenferro_cpu::CpuEngine;
use tenferro_ext_tropical::traced::{
    min_plus_dot_general, tropical_dot_general, tropical_reduce_sum,
};
use tenferro_gpu::cuda::{
    cuda_runtime_engine_registration, download_tensor, gpu_available, upload_tensor, CudaDeviceId,
    CudaEngine,
};
use tenferro_runtime::{
    ExecutionEngine, GraphCompiler, Runtime, Tensor, TensorRead, TraceContext, TracedTensor,
};

fn run_cpu(program: &tenferro_runtime::CompiledGraph, inputs: &[&Tensor]) -> Tensor {
    let mut engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
        .unwrap();
    let runtime = builder.build().unwrap();
    let reads: Vec<TensorRead<'_>> = inputs.iter().map(|t| TensorRead::from_tensor(t)).collect();
    let target = engine.target();
    let prepared = runtime
        .prepare(program, &reads, std::slice::from_ref(&target))
        .unwrap();
    runtime
        .run(&mut [&mut engine], &prepared, &reads)
        .unwrap()
        .pop()
        .unwrap()
        .into_tensor(&mut engine)
        .unwrap()
}

fn run_cuda(
    cuda: &mut CudaEngine,
    program: &tenferro_runtime::CompiledGraph,
    device_inputs: &[&Tensor],
) -> Tensor {
    let mut builder = Runtime::builder();
    builder
        .register_engine(cuda_runtime_engine_registration(cuda).unwrap())
        .unwrap();
    let runtime = builder.build().unwrap();
    let reads: Vec<TensorRead<'_>> = device_inputs
        .iter()
        .map(|t| TensorRead::from_tensor(t))
        .collect();
    let target = cuda.target();
    let prepared = runtime
        .prepare(program, &reads, std::slice::from_ref(&target))
        .unwrap();
    let out = runtime
        .run(&mut [cuda], &prepared, &reads)
        .unwrap()
        .pop()
        .unwrap()
        .into_tensor(cuda)
        .unwrap();
    assert_eq!(
        TensorRead::from_tensor(&out).backend_family(),
        Some("cuda"),
        "tropical compositional output must remain CUDA-resident"
    );
    out
}

fn compile_binary(
    a_shape: &[usize],
    b_shape: &[usize],
    op: impl FnOnce(&TracedTensor, &TracedTensor) -> tenferro_runtime::Result<TracedTensor>,
) -> tenferro_runtime::CompiledGraph {
    let trace = TraceContext::new();
    let a = trace
        .input_concrete_shape(tenferro_runtime::DType::F64, a_shape)
        .unwrap();
    let b = trace
        .input_concrete_shape(tenferro_runtime::DType::F64, b_shape)
        .unwrap();
    let out = op(&a, &b).unwrap();
    GraphCompiler::new().compile(&[&out], &[&a, &b]).unwrap()
}

#[test]
#[ignore = "requires a CUDA device"]
fn cuda_tropical_dot_general_max_plus_and_min_plus_match_cpu() {
    assert!(
        gpu_available(),
        "no CUDA device: this test requires a CUDA device"
    );
    let mut cuda = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();

    let a_host =
        Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64, 4.0, -2.0, 3.0, 5.0, 0.5]).unwrap();
    let b_host =
        Tensor::from_vec_col_major(vec![3, 2], vec![2.0_f64, -1.0, 0.5, -3.0, 4.0, 1.5]).unwrap();
    let a_dev = upload_tensor(cuda.runtime(), &a_host).unwrap();
    let b_dev = upload_tensor(cuda.runtime(), &b_host).unwrap();

    let max_program = compile_binary(&[2, 3], &[3, 2], tropical_dot_general);
    let max_cpu = run_cpu(&max_program, &[&a_host, &b_host]);
    let max_dev = run_cuda(&mut cuda, &max_program, &[&a_dev, &b_dev]);
    let max_actual = download_tensor(cuda.runtime(), &max_dev).unwrap();
    assert_eq!(
        max_actual.as_slice::<f64>().unwrap(),
        max_cpu.as_slice::<f64>().unwrap()
    );

    let min_program = compile_binary(&[2, 3], &[3, 2], min_plus_dot_general);
    let min_cpu = run_cpu(&min_program, &[&a_host, &b_host]);
    let min_dev = run_cuda(&mut cuda, &min_program, &[&a_dev, &b_dev]);
    let min_actual = download_tensor(cuda.runtime(), &min_dev).unwrap();
    assert_eq!(
        min_actual.as_slice::<f64>().unwrap(),
        min_cpu.as_slice::<f64>().unwrap()
    );

    // Also verify tropical_reduce_sum on CUDA.
    let trace = TraceContext::new();
    let x = trace
        .input_concrete_shape(tenferro_runtime::DType::F64, &[2, 3])
        .unwrap();
    let red = tropical_reduce_sum(&x, &[1]).unwrap();
    let red_program = GraphCompiler::new().compile(&[&red], &[&x]).unwrap();
    let red_cpu = run_cpu(&red_program, &[&a_host]);
    let red_dev = run_cuda(&mut cuda, &red_program, &[&a_dev]);
    let red_actual = download_tensor(cuda.runtime(), &red_dev).unwrap();
    assert_eq!(
        red_actual.as_slice::<f64>().unwrap(),
        red_cpu.as_slice::<f64>().unwrap()
    );
}
