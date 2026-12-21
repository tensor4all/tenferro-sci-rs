# Public operation registry (generated)

This page is generated from the operation registries (`api_ops!` in
`crates/<family>/src/api/registry.rs`). Do not edit it by hand: each family's
section is rewritten by
`UPDATE_API_DOCS=1 cargo test -p <family> --features autodiff api_docs_are_current`,
and the same test fails when the committed section differs from the registry.

## Call grammar

```text
recv.op(operands…, exec)
recv.op_with(operands…, &opts, exec)
recv.op_into(operands…, &opts, exec, dest)

session.op(&x, operands…)          // eager: the session is the receiver
traced.op_with(operands…, &opts)   // traced: no exec, run through prepare → run
```

## Suffixes

| Suffix | Meaning |
|---|---|
| (none) | Default options; returns a new result. |
| `_with` | Explicit `XxxOptions`. |
| `_into` | Writes into a caller-provided `Dest` (`Overwrite`, `Accumulate` or `Scaled`), only where the registry declares it. |
| `_in_place` | Destructive update in place: consuming eager FFT (exception E01) or a borrowed CPU or CUDA buffer through `FftExecutor` (exception E23, in-place C2C FFT). |

<!-- api-ops:einsum:begin -->
## einsum

| Op | concrete | concrete_tensordot | traced | traced_tensordot | eager | Suffixes |
|---|---|---|---|---|---|---|
| `einsum` | EinsumOps | — | TracedEinsumOps | — | EagerEinsumOps | `einsum`, `einsum_with`, `einsum_into` (overwrite, accumulate, scaled) |
| `einsum_at` | EinsumOps | — | — | — | EagerEinsumOps | `einsum_at`, `einsum_at_with` |
| `tensordot` | — | TensordotOps | — | TracedTensordotOps | EagerEinsumOps | `tensordot` |

### einsum

Einstein summation over N inputs: contract, trace, transpose, reduce and broadcast as the spec says.

- Options: `EinsumOptions`
- Output: `V`
- Dtypes: Every input has the same dtype (any numeric dtype the backend supports); the result has it too.
- Layout: Strided inputs are read in place by the contraction kernels (any strides, including transposed and negative-stride views); an operand that a kernel cannot read is packed once into a compact buffer of the same placement and dtype. A two-input contraction that maps to one dot_general writes straight into the destination. Inputs stay on their device. `_into` checks the destination's dtype and shape before any write; `Accumulate` and `Scaled` read the destination, `Overwrite` and `Scaled` with `beta = 0` never read it.
- Errors: `Validation`, `Unsupported`, `RuntimeState`
- Omissions:
  - `_into` is concrete only: traced and eager results are new values
  - lanes (`CpuEngine::with_lanes`): einsum is unsupported in a lane
  - `Scaled` needs `alpha` and `beta` of the input dtype

### einsum_at

Sampled einsum (#2675): the contraction evaluated only at the given output configurations, `Y[rest..., s] = T[rest..., c_s]`, without forming `T`; one-shot prepare-and-execute of `SampledEinsumPlan`.

- Options: `crate::SampleOptions`
- Output: `V`
- Dtypes: Every input has the same dtype (any numeric dtype the backend supports); the result has it too.
- Layout: The result is `[rest..., n]`: the non-sampled output labels in output order, then one axis over the samples in the given order (duplicates allowed). Each tree node keeps one row per distinct partial configuration; row pairs are gathered with `index_select` and contracted in chunks of at most `max_chunk_elements`, each chunk written into a window of the step result on the concrete layer. Inputs stay on their device. Eager gradients are those of a function of the sampled outputs only, not of the full contraction.
- Errors: `Validation`, `Unsupported`, `RuntimeState`
- Omissions:
  - traced: the plan depends on the sample values; deferred to execution-time planning (#2552 grammar, #2707 sub-programs)
  - `_into`: the result is a new value
  - repeated labels within one operand and broadcast labels are rejected in v0
  - the gather-free v1 of #2675

### tensordot

Contract `a` with `b` over the given axis pairs (or the last/first `n` axes); free axes of `a` come first.

- Options: none
- Output: `V`
- Dtypes: `a` and `b` have the same dtype; the result has it too.
- Layout: Lowered to one dot_general, which reads strided operands in place; an operand that the provider cannot read is packed once into a compact buffer of the same placement and dtype.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): tensordot is unsupported in a lane

### Exceptions

| ID | Status | Symbols | Scope | Category | Owner | Reason | Verification | Exit condition |
|---|---|---|---|---|---|---|---|---|
| E15 | retained | `tenferro_einsum::SampledEinsumPlan::report`<br>`tenferro_einsum::SampledEinsumPlan::output_shape`<br>`tenferro_einsum::SampledEinsumPlan::execute_with_stats`<br>`tenferro_einsum::SampledEinsumPlan::execute_eager`<br>`tenferro_einsum::SampledEinsumPlan::execute_eager_with_stats`<br>`tenferro_einsum::SampledEinsumPlan::cpu_cache_stats` | the sampled einsum plan (#2675): its pre-execution report (per-node \|P_v\|, flops, peaks), measured execution, eager execution on a session and cache inspection | plan owner \| inherent method | `tenferro_einsum::sampled` | the primary sampled-einsum entry plans along an explicit or resolved contraction path, and its report is only meaningful for that plan; the plan depends on sample values, so it is held by the caller to rerun the same samples on new operand values (each optimisation step) on the concrete layer or on an eager session; `einsum_at` is the one-shot derived spelling | the doctests of every method, `tests/integration/sampled_einsum.rs` (random networks against dense, measured peak equals planned peak, warm rerun prepares no plans) and `tests/integration/sampled_einsum_ad.rs` (gradients against the dense route on the same eager tape) | kept while sampling is a separate plan; revisit when the traced spelling lands |
| E14 | retained | `tenferro_einsum::SlicedEinsumPlan::report`<br>`tenferro_einsum::SlicedEinsumPlan::slice_count`<br>`tenferro_einsum::SlicedEinsumPlan::execute_range_into`<br>`tenferro_einsum::SlicedEinsumPlan::cpu_cache_stats`<br>`tenferro_einsum::SlicedEinsumPlan::cpu_arena_elements` | the sliced einsum plan (#2676): its pre-execution report, the slice-range partitioning hook and its cache and arena inspection | plan owner \| inherent method | `tenferro_einsum::sliced` | a sliced plan is a planning artifact whose slice count and per-slice cost must be readable before execution, and whose slices a caller partitions by id; `prepare`, `execute` and `execute_into` follow the concrete plan grammar (inputs, exec, dest), and `execute_range_into` adds only the slice range before `exec` | the doctests of every method, `tests/integration/sliced_einsum.rs` (ranges, Dest modes, cache reuse) and `tests/sliced_memory.rs` (arena and heap high-water against the plan) | kept while slicing is a separate opt-in plan; revisit if traced or eager slicing lands |
| E07 | retired | `tenferro_einsum::TraceContextEinsumExt::einsum`<br>`tenferro_einsum::TraceContextEinsumExt::einsum_notation`<br>`tenferro_einsum::TraceContextEinsumExt::einsum_subscripts`<br>`tenferro_einsum::TraceContextEinsumExt::einsum_with`<br>`tenferro_einsum::TraceContextEinsumExt::einsum_notation_with`<br>`tenferro_einsum::TraceContextEinsumExt::einsum_subscripts_with` | einsum entries that took and returned TraceValue on a `&mut TraceContext` | legacy \| trait | `tenferro_einsum::traced` | retired: replaced by TracedEinsumOps for TraceContext (`trace.einsum(&[&t1, &t2], spec)`), which takes and returns TracedTensor (#2552 decision 4) | retired: a temporary old-vs-new test recorded the same values before removal (#2552 S4) | met: the trait was removed in #2552 S4 |

<!-- api-ops:einsum:end -->

<!-- api-ops:fft:begin -->
## fft

| Op | concrete | traced | eager | Suffixes |
|---|---|---|---|---|
| `fft` | FftOps | TracedFftOps | EagerFftOps | `fft`, `fft_with`, `fft_into` (overwrite) |
| `ifft` | FftOps | TracedFftOps | EagerFftOps | `ifft`, `ifft_with`, `ifft_into` (overwrite) |
| `rfft` | FftOps | TracedFftOps | EagerFftOps | `rfft`, `rfft_with`, `rfft_into` (overwrite) |
| `irfft` | FftOps | TracedFftOps | EagerFftOps | `irfft`, `irfft_with`, `irfft_into` (overwrite) |
| `fftn` | FftOps | TracedFftOps | EagerFftOps | `fftn`, `fftn_with`, `fftn_into` (overwrite) |
| `ifftn` | FftOps | TracedFftOps | EagerFftOps | `ifftn`, `ifftn_with`, `ifftn_into` (overwrite) |
| `rfftn` | FftOps | TracedFftOps | EagerFftOps | `rfftn`, `rfftn_with`, `rfftn_into` (overwrite) |
| `irfftn` | FftOps | TracedFftOps | EagerFftOps | `irfftn`, `irfftn_with`, `irfftn_into` (overwrite) |
| `r2r` | FftOps | TracedFftOps | EagerFftOps | `r2r`, `r2r_with`, `r2r_into` (overwrite) |
| `r2rn` | FftOps | TracedFftOps | EagerFftOps | `r2rn`, `r2rn_with`, `r2rn_into` (overwrite) |
| `dht` | FftOps | TracedFftOps | EagerFftOps | `dht`, `dht_with`, `dht_into` (overwrite) |
| `dhtn` | FftOps | TracedFftOps | EagerFftOps | `dhtn`, `dhtn_with`, `dhtn_into` (overwrite) |
| `hfft` | FftOps | TracedFftOps | EagerFftOps | `hfft`, `hfft_with` |
| `ihfft` | FftOps | TracedFftOps | EagerFftOps | `ihfft`, `ihfft_with` |
| `fftshift` | FftOps | TracedFftOps | EagerFftOps | `fftshift`, `fftshift_with` |
| `ifftshift` | FftOps | TracedFftOps | EagerFftOps | `ifftshift`, `ifftshift_with` |

### fft

One-axis discrete Fourier transform along `axis` (default the last axis).

- Options: `FftOptions`
- Output: `C`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result is complex (Complex32 for f32/Complex32 inputs, Complex64 otherwise); a real input is transformed as a complex one with zero imaginary part.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### ifft

One-axis inverse discrete Fourier transform along `axis`.

- Options: `FftOptions`
- Output: `C`
- Dtypes: `a`: Complex32 or Complex64. The result has the dtype of `a`.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### rfft

One-axis transform of a real signal, returning the one-sided spectrum.

- Options: `FftOptions`
- Output: `C`
- Dtypes: `a`: f32 or f64. The result is the one-sided complex spectrum (Complex32 or Complex64) of length `n / 2 + 1` along `axis`.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### irfft

Inverse of `rfft`: a one-sided spectrum back to a real signal.

- Options: `FftOptions`
- Output: `R`
- Dtypes: `a`: Complex32 or Complex64 (a one-sided spectrum). The result is real (f32 or f64); its length along `axis` is `n`, by default `2 * (m - 1)`.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### fftn

N-dimensional discrete Fourier transform over `axes` (default every axis).

- Options: `FftnOptions`
- Output: `C`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. The result is complex, as for `fft`.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred. The transform runs one one-axis transform per axis; the intermediate spectra stay on the device and the normalization is applied once to the whole transform.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### ifftn

N-dimensional inverse discrete Fourier transform over `axes`.

- Options: `FftnOptions`
- Output: `C`
- Dtypes: `a`: Complex32 or Complex64. The result has the dtype of `a`.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred. The transform runs one one-axis transform per axis; the intermediate spectra stay on the device and the normalization is applied once to the whole transform.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### rfftn

N-dimensional transform of a real signal; the last transformed axis is one-sided.

- Options: `FftnOptions`
- Output: `C`
- Dtypes: `a`: f32 or f64. The result is complex; the last transformed axis is one-sided (`n / 2 + 1`).
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred. The transform runs one one-axis transform per axis; the intermediate spectra stay on the device and the normalization is applied once to the whole transform.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### irfftn

Inverse of `rfftn`.

- Options: `FftnOptions`
- Output: `R`
- Dtypes: `a`: Complex32 or Complex64. The result is real (f32 or f64); the last transformed axis has length `2 * (m - 1)` unless `shape` says otherwise.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. For owned compact tensors in plain host storage and compact borrowed host views through inline metadata rank 8, warmed executor calls avoid Rust heap allocation while plans, scratch and multi-axis intermediates fit their configured cache/pool limits. Higher-rank view adapters may allocate metadata. Cache stats report owned logical bytes. The CUDA provider canonicalizes on the device; `_into` computes a temporary result and copies it into the destination on the same device, with no allocation guarantee. Operands stay on their device; nothing is transferred. The transform runs one one-axis transform per axis; the intermediate spectra stay on the device and the normalization is applied once to the whole transform.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an FFT on a lane engine returns `Unsupported`

### r2r

One-axis real-to-real discrete cosine or sine transform (DCT/DST I-IV) along `axis`.

- Options: `R2rOptions`
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. Complex inputs are transformed componentwise; the output dtype equals the input dtype.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. Warmed executor calls avoid Rust heap allocation for plain host storage through inline metadata rank 8 while plans and scratch fit cache/pool limits. An installed FFTW provider runs each lane through its own `fftw_plan_r2r_1d` plan, with no RustFFT fallback; CUDA currently returns Unsupported. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an R2R transform on a lane engine returns `Unsupported`
  - CUDA: returns `Unsupported` until a native provider is added (cuFFT has no DCT/DST)

### r2rn

N-dimensional separable real-to-real transform (DCT/DST I-IV) over `axes`.

- Options: `R2rnOptions`
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. Complex inputs are transformed componentwise; the output dtype equals the input dtype.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. Warmed executor calls avoid Rust heap allocation for plain host storage through inline metadata rank 8 while plans, scratch and multi-axis intermediates fit cache/pool limits. An installed FFTW provider runs each lane through its own `fftw_plan_r2r_1d` plan, with no RustFFT fallback; CUDA currently returns Unsupported. The transform runs one one-axis R2R transform per axis with per-axis scaling.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): an R2R transform on a lane engine returns `Unsupported`
  - CUDA: returns `Unsupported` until a native provider is added (cuFFT has no DCT/DST)

### dht

One-axis discrete Hartley transform (FFTW `DHT`) along `axis`.

- Options: `DhtOptions`
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. Complex inputs are transformed componentwise; the output dtype equals the input dtype.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. Warmed executor calls avoid Rust heap allocation for plain host storage through inline metadata rank 8 while plans and scratch fit cache/pool limits. An installed FFTW provider runs each lane through its own `fftw_plan_r2r_1d` plan, with no RustFFT fallback; CUDA currently returns Unsupported. Operands stay on their device; nothing is transferred.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): a DHT on a lane engine returns `Unsupported`
  - CUDA: returns `Unsupported` until a native provider is added (cuFFT has no DCT/DST)

### dhtn

N-dimensional separable discrete Hartley transform (product of 1D DHTs) over `axes`.

- Options: `DhtnOptions`
- Output: `V`
- Dtypes: `a`: f32, f64, Complex32 or Complex64. Complex inputs are transformed componentwise; the output dtype equals the input dtype.
- Layout: On CPU compact column-major inputs are read directly; non-leading axes use reusable per-lane gathers, while noncompact views use one full same-placement gather. CPU destinations must be compact column-major plain host storage; managed/backend destinations return Unsupported. Warmed executor calls avoid Rust heap allocation for plain host storage through inline metadata rank 8 while plans, scratch and multi-axis intermediates fit cache/pool limits. An installed FFTW provider runs each lane through its own `fftw_plan_r2r_1d` plan, with no RustFFT fallback; CUDA currently returns Unsupported. The transform is the separable product of 1D DHTs along each resolved axis.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - lanes (`CpuEngine::with_lanes`): a DHT on a lane engine returns `Unsupported`
  - CUDA: returns `Unsupported` until a native provider is added (cuFFT has no DCT/DST)

### hfft

Hermitian forward transform; defaults to twice the half-signal length minus two. Explicit n crops or pads the half-signal and requires a concrete traced shape.

- Options: `FftOptions`
- Output: `R`
- Dtypes: Complex32 or Complex64 to matching real precision.
- Layout: Composed from same-placement tensor primitives; validated on CPU only.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - No destination-writing variant

### ihfft

Hermitian inverse transform; returns the nonnegative half of the signal.

- Options: `FftOptions`
- Output: `C`
- Dtypes: f32 or f64 to matching complex precision.
- Layout: Composed from same-placement tensor primitives; validated on CPU only.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - No destination-writing variant

### fftshift

Shift selected axes by half their length, rounded down; defaults to all axes and requires a concrete traced shape.

- Options: `ShiftOptions`
- Output: `V`
- Dtypes: Preserves input dtype.
- Layout: Composed from same-placement tensor primitives; validated on CPU only.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - No destination-writing variant

### ifftshift

Undo the shift of selected axes; defaults to all axes and requires a concrete traced shape.

- Options: `ShiftOptions`
- Output: `V`
- Dtypes: Preserves input dtype.
- Layout: Composed from same-placement tensor primitives; validated on CPU only.
- Errors: `Validation`, `Unsupported`
- Omissions:
  - No destination-writing variant

### Exceptions

| ID | Status | Symbols | Scope | Category | Owner | Reason | Verification | Exit condition |
|---|---|---|---|---|---|---|---|---|
| E01 | retained | `tenferro_fft::EagerFftOps::fft_in_place`<br>`tenferro_fft::EagerFftOps::ifft_in_place`<br>`tenferro_fft::EagerFftInPlaceError` | consuming eager FFTs that reuse the input storage | in-place \| consuming | `tenferro_fft::eager_in_place` | an FFT of a large compact complex tensor can reuse its storage; the grammar's `_into` writes to a separate destination and cannot express a consumed input | src/api/tests/registry.rs: a length change and a real input are Rejected with the input returned unchanged; an accepted call equals the out-of-place fft bit for bit | a consuming `Dest` form in the grammar |
| E02 | retained | `tenferro_fft::FftExecutor::fft_with`<br>`tenferro_fft::FftExecutor::fft_into`<br>`tenferro_fft::FftExecutor::ifft_with`<br>`tenferro_fft::FftExecutor::ifft_into`<br>`tenferro_fft::FftExecutor::rfft_with`<br>`tenferro_fft::FftExecutor::rfft_into`<br>`tenferro_fft::FftExecutor::irfft_with`<br>`tenferro_fft::FftExecutor::irfft_into`<br>`tenferro_fft::FftExecutor::fftn_with`<br>`tenferro_fft::FftExecutor::fftn_into`<br>`tenferro_fft::FftExecutor::ifftn_with`<br>`tenferro_fft::FftExecutor::ifftn_into`<br>`tenferro_fft::FftExecutor::rfftn_with`<br>`tenferro_fft::FftExecutor::rfftn_into`<br>`tenferro_fft::FftExecutor::irfftn_with`<br>`tenferro_fft::FftExecutor::irfftn_into`<br>`tenferro_fft::FftExecutor::r2r_with`<br>`tenferro_fft::FftExecutor::r2r_into`<br>`tenferro_fft::FftExecutor::r2rn_with`<br>`tenferro_fft::FftExecutor::r2rn_into`<br>`tenferro_fft::FftExecutor::dht_with`<br>`tenferro_fft::FftExecutor::dht_into`<br>`tenferro_fft::FftExecutor::dhtn_with`<br>`tenferro_fft::FftExecutor::dhtn_into`<br>`tenferro_fft::FftExecutor::new`<br>`tenferro_fft::FftExecutor::plan_cache`<br>`tenferro_fft::FftExecutor::plan_cache_mut`<br>`tenferro_fft::FftExecutor::cache_stats`<br>`tenferro_fft::FftExecutor::clear_cache` | the caller-owned FFT plan cache and its transforms | cache owner | `tenferro_fft` | the receiver is the plan cache, not the input; the transforms take the input, the options and the engine in grammar order | src/api/tests/registry.rs: every `_with` equals the `FftOps` result bit for bit and fills the caller's plan cache, and every `AsView` input form gives the owned input's shape, dtype and bits while reusing its warmed plans | plan caches owned by the engine for every caller |
| E20 | retained | `tenferro_fft::R2rKind::inverse_kind`<br>`tenferro_fft::R2rKind::checked_logical_dft_len`<br>`tenferro_fft::R2rOptions::kind`<br>`tenferro_fft::R2rOptions::n`<br>`tenferro_fft::R2rOptions::axis`<br>`tenferro_fft::R2rOptions::norm`<br>`tenferro_fft::R2rnOptions::shape`<br>`tenferro_fft::R2rnOptions::axes`<br>`tenferro_fft::R2rnOptions::norm`<br>`tenferro_fft::DhtOptions::n`<br>`tenferro_fft::DhtOptions::axis`<br>`tenferro_fft::DhtOptions::norm`<br>`tenferro_fft::DhtnOptions::shape`<br>`tenferro_fft::DhtnOptions::axes`<br>`tenferro_fft::DhtnOptions::norm` | R2R/DHT options builders and R2rKind helpers | options and spec helpers | `tenferro_fft::options, tenferro_fft::spec` | inherent builder setters on #[non_exhaustive] R2R/DHT options structs and R2rKind mathematical helpers (#2651, #3017) | doctests on R2rKind, R2rOptions, R2rnOptions, DhtOptions, DhtnOptions and tests/r2r_dht.rs | none; permanent options and spec surface |
| E21 | retained | `tenferro_fft::R2rnOptions::kinds` | per-axis R2rKind list setter on R2rnOptions | options builder | `tenferro_fft::options` | Distinct from `kind`: sets the per-axis Vec<R2rKind> on N-dimensional R2rnOptions, distinct from single-axis R2rOptions::kind (#2651, #3017) | doctest on R2rnOptions::kinds and tests/r2r_dht.rs | none; permanent options surface |
| E22 | retained | `tenferro_fft::FftPlanSpec::r2r_norm` | R2R/DHT normalization accessor on FftPlanSpec | spec accessor | `tenferro_fft::spec` | Distinct from `rms_norm`: returns the Option<R2rNorm> normalization convention on FftPlanSpec for R2R/DHT plans, unrelated to neural-network rms_norm (#2651, #3017) | doctest on FftPlanSpec::r2r_norm and tests/r2r_dht.rs | none; permanent spec surface |
| E23 | retained | `tenferro_fft::FftExecutor::fftn_in_place`<br>`tenferro_fft::FftExecutor::ifftn_in_place`<br>`tenferro_fft::FftExecutor::fft_in_place`<br>`tenferro_fft::FftExecutor::ifft_in_place`<br>`tenferro_fft::FftExecutor::r2r_in_place`<br>`tenferro_fft::FftExecutor::dht_in_place` | C2C FFTs, R2R (DCT/DST I-IV) and DHT transforms that overwrite a caller's borrowed CPU buffer, axis by axis (#2985, #3100); the C2C ones also overwrite a borrowed CUDA buffer (#3025) | in-place \| cache owner | `tenferro_fft::executor_in_place` | Distinct from `fft_in_place`: not the consuming eager E01 `fft_in_place`: these borrow a `TensorWrite` (owned tensor or a compact view at an offset), need no autodiff, accept `n`/`shape` equal to the extents, and transform in place without caller-side staging or `_into` intermediates | tests/fft_in_place.rs: pinned numpy.fft values and direct R2R/DHT formulas, parity with `_into` on serial and parallel grids (leading and strided axes, real and complex, length-1 and empty batches), view offset spans, validation before any write; tests/in_place_allocations.rs: no whole-batch staging cold, zero allocations warmed (including length-1 FFTW DCT-II); tests/fftw.rs: native FFTW execution and parity; tests/cuda_fft/in_place.rs: CUDA parity with the CPU result and `_into`, view spans, refusals, plan separation, no grid-sized reservation | a borrowed in-place `Dest` form in the grammar |
| E24 | retained | `tenferro_fft::Fftw::installed`<br>`tenferro_fft::Fftw::planning`<br>`tenferro_fft::Fftw::threads` | FFTW provider and its configured settings (#3043) | provider metadata | `tenferro_fft::fftw` | Distinct from `install`: `installed` reads the current provider without installing one; its getters return configuration, not tensor operations | tests/fftw.rs: installed_reports_the_current_provider_settings | none; provider metadata is outside the operation grammar |

<!-- api-ops:fft:end -->
