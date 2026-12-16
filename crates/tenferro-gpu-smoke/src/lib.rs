//! Test-only crate for the RunPod GPU workflow (`.github/workflows/runpod-gpu-test.yml`).
//!
//! It has no API. `tests/cufft_smoke.rs`, built with the `cuda` feature, runs one small
//! complex FFT through `tenferro-fft`'s CUDA (cuFFT) path and compares it with the CPU path.
//! It is the GPU check of this workspace until `tenferro-fft` moves here
//! (tensor4all/tenferro-rs#3107 steps 5 and 6).

// The dependencies exist for the integration test; name them so the library's own build does
// not report them as unused.
#[cfg(feature = "cuda")]
use {
    num_complex as _, tenferro_cpu as _, tenferro_fft as _, tenferro_gpu as _, tenferro_tensor as _,
};
