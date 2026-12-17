//! cuFFT smoke test: a 2-D complex FFT on CUDA device 0 must match the CPU result.
//!
//! Ignored by default because it needs an NVIDIA GPU and the cuFFT library; the RunPod GPU
//! workflow runs it with `--run-ignored only`. Unlike the tenferro-rs CUDA tests it does not
//! return early without a device: on the pod a missing device is a failure, not a pass.
#![cfg(feature = "cuda")]

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftNorm, FftOps, FftOptions};
use tenferro_gpu::cuda::{download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine};
use tenferro_tensor::{Tensor, TensorRead};

/// A fixed 3 x 4 column-major complex input; no randomness.
fn input() -> Tensor {
    let data: Vec<Complex64> = (0..12)
        .map(|index| {
            let value = 0.5 + f64::from(index) * 0.375;
            Complex64::new(value, 0.25 - value * 0.5)
        })
        .collect();
    Tensor::from_vec_col_major(vec![3, 4], data).expect("3 x 4 complex input")
}

#[test]
#[ignore = "requires an NVIDIA GPU and the cuFFT library"]
fn cufft_c2c_matches_cpu() {
    assert!(
        gpu_available(),
        "no CUDA device: this test must run on a GPU host"
    );
    let input = input();
    let options = FftOptions::default().axis(-1).norm(FftNorm::Backward);

    let mut cpu = CpuEngine::serial();
    let expected = input.fft_with(&options, &mut cpu).expect("CPU FFT");

    let mut cuda = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("CUDA device 0");
    let device_input = upload_tensor(cuda.runtime(), &input).expect("upload to CUDA");
    let device_output = device_input
        .fft_with(&options, &mut cuda)
        .expect("cuFFT FFT");
    assert_eq!(
        TensorRead::from_tensor(&device_output).backend_family(),
        Some("cuda"),
        "the FFT result must stay on the CUDA device"
    );
    let actual = download_tensor(cuda.runtime(), &device_output).expect("download from CUDA");

    assert_eq!(actual.shape(), expected.shape());
    let actual = actual.as_slice::<Complex64>().expect("complex f64 result");
    let expected = expected
        .as_slice::<Complex64>()
        .expect("complex f64 reference");
    // Both sides compute the same length-4 DFTs in f64; the tolerance bounds the difference
    // between two correctly rounded FFT algorithms on inputs of magnitude <= 5.
    let tolerance = 1.0e-11;
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let error = (a - e).norm();
        assert!(
            error <= tolerance * e.norm().max(1.0),
            "element {index}: cuFFT {a} vs CPU {e}, |difference| {error:e}"
        );
    }
}
