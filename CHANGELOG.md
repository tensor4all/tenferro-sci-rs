# Changelog

User-visible changes per release. Per-change notes, including those of earlier releases, are in [`changelog.d/`](changelog.d/).

## 0.18.0

All library crates of this workspace are released at 0.18.0 (`tenferro-gpu-smoke` is test-only and not published). Changes since 0.17.0:

### tenferro 0.17

- The `tenferro-*` crates of this workspace now depend on the tenferro 0.17 crates instead of 0.16 (#256).
- `tenferro-ext-tropical`: adapted to tenferro 0.17's extension interface; its prepared operations no longer store or return a `SpecializationProjection` (#256).
- `tenferro-special`: the reverse rules declare the saved primal output as a residual only for `I0e` and `I1e`, using tenferro 0.17's per-op `residual_mask_for_op`. `Lgamma`, `Digamma` and `Polygamma` no longer keep their output alive until backward (#256).
- `tenferro-special`: the `I0e`/`I1e` VJPs read the saved output instead of emitting the same op again (#236).

### Breaking changes

- `tsci-optimize`: the `Vector` trait has two new required methods, `norm_l1` and `dim`. Implementations outside the crate have to add them (#226).
- `tsci-optimize`: `least_squares::Options` has new fields `method`, `bounds`, `loss` and `f_scale`, and `x_scale` changes from `Option<Vec<f64>>` to `XScale` (write `XScale::Fixed(v)` for `Some(v)`) (#240).
- `tsci-optimize`: `curve_fit::Options::method` is now `solver.method`, and `curve_fit::Method` is the `least_squares::Method` enum with the new `TrustRegionReflective` and `Dogbox` variants (#240).
- `tsci-optimize`: `least_squares::Error` has six new variants, `BoundsDimension`, `BoundsNotStrict`, `InitialOutOfBounds`, `FiniteDifference`, `SvdDidNotConverge` and `NumericalFailure`, which breaks exhaustive matches on it. `curve_fit` returns them wrapped in `curve_fit::Error::Solver` (#240).
- `tsci-interpolate`: `GridInterpolationMethod` and `GridInterpolationError` have new variants, which breaks exhaustive matches on them (#267).

### Added

- `tsci-optimize`: Newton-CG (`newton_cg`, SciPy's `minimize(method="Newton-CG")` and `fmin_ncg`) (#226).
- `tsci-optimize`: `least_squares` methods `trf` and `dogbox` with bounds, robust losses and `x_scale`, and bounded `curve_fit` (#240). Bounds and the method are set on `curve_fit::Options::solver`; with no explicit method, `curve_fit` uses `lm` without finite bounds and `trf` with them. Unlike `lm`, `trf` and `dogbox` accept fewer observations than parameters and estimate `pcov` with a pseudoinverse, so a rank-deficient Jacobian does not by itself make `pcov` infinite.
- `tsci-optimize`: Powell (`powell`, `fmin_powell`) and truncated Newton (`tnc`, `fmin_tnc`). The crate's license expression now includes `MIT` for the ported TNC code (#241).
- `tsci-integrate`: `quad_vec` adaptive quadrature for vector-valued integrands, as the ask/tell state `QuadVecState` (#243).
- `tsci-interpolate`: the `cubic`, `quintic`, `pchip`, `cubic_legacy` and `quintic_legacy` methods of `RegularGridInterpolator` and `interpn`, and `RegularGridInterpolator::evaluate_derivative` (#267).
- `tsci-interpolate`: `make_lsq_spline` accepts `LsqMethod::Qr`. It allows repeated abscissae and reports a rank-deficient fit as an error. Requires colmat 0.37 (#266).
- `tsci-specials`: Bessel derivatives `jvp` for real arguments and `complex::{jvp, yvp, ivp, kvp, h1vp, h2vp}` (#270).
- `tsci-specials`: `lmbda`, the Jahnke-Emden Lambda functions and their derivatives, in `f64` and `Df64` (#272).
- `tsci-specials`: Box-Cox transforms `boxcox` and `boxcox1p` and their inverses `inv_boxcox` and `inv_boxcox1p`, in `f64` and `Df64`. Where xsf loses accuracy, the `f64` versions deviate from SciPy 1.16.3 (#271).
- `tenferro-fft`: Hermitian transforms `hfft` and `ihfft`, `fftshift` and `ifftshift`, and the frequency grids `fftfreq` and `rfftfreq` (#245).
- `tenferro-nn`: `GeluTanh` lowers to standard ops, so `tenferro-xla` can lower a traced `gelu_tanh` (#246).

### Changed

- `tenferro-einsum` and `tenferro-fft` moved from `tensor4all/tenferro-rs` into this repository in 0.18.0.
- `tenferro-einsum`: requires omeco 0.2.7 and forbids slicing output labels in the slicer itself. Sliced plans may slice different labels than before (#247).
- `tenferro-fft`: the CPU FFTW provider plans for both FFTW alignment classes when it first caches a contiguous complex-to-complex transform, so that first use takes about twice the planning time it did (#274).

### Fixed

- `tsci-specials`: the complex error-function family at inputs with an infinite or NaN component returns SciPy 1.16.3's values for `f64` and `Df64`. Some `f64` inputs with a component near `f64::MAX` return a value instead of `(NaN, NaN)` (#269).
- `tsci-specials`: `Df64` complex `expm1` no longer returns an infinite component for `800 < Re(z) <= 1500` where the true component is finite (#269).

### Performance

- `tenferro-fft`: contiguous CPU complex FFTs run directly on the destination buffer (#248).
- `tenferro-fft`: CPU in-place complex FFTs can process two adjacent strided lines in one RustFFT call (#250).
- `tenferro-fft`: with the FFTW provider, contiguous CPU complex-to-complex transforms are batched with `fftw_plan_many_dft` (#251).
- `tenferro-fft`: with a multi-threaded FFTW provider, scaled contiguous transforms that run threaded plans batch lanes in the same chunk size as unscaled ones (#274).
- `tsci-optimize`: the MINPACK hybrid solver (`fsolve`, `root` with `hybr`) reuses its step and rank-one update buffers instead of allocating them in every iteration (#275).

### Documentation

- The README states which `tenferro` minor version each `tenferro-sci-rs` minor version works with, and the repository rules record how the two are versioned from 0.19 on (#276).
- `tsci-optimize`: the `root` module documents how the MINPACK hybrid method behaves when the Jacobian at `x0` is singular: the path, the root reached and `nfev` can differ from SciPy's, and it can report `Status::SlowIterationProgress` at a root, so check `fun` as well as `success`. The solver is unchanged (#273).
