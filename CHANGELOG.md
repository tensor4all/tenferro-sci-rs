# Changelog

User-visible changes per release. Per-change notes, including those of earlier releases, are in [`changelog.d/`](changelog.d/).

## 0.19.1 (2027-01-02)

All ten library crates of this workspace are released at 0.19.1 (`tenferro-gpu-smoke` is test-only and not published). Changes since 0.19.0:

### Added

- `tenferro-fft`: `FftnOptions::lines` and `FftLines` add line-selective in-place batched C2C transforms on CPU (`FftLines::nonzero_input` along the first executed axis or `FftLines::needed_output` along the last executed axis, with the kernel deriving the remaining axes); `lines: None` leaves full-box transforms unchanged. Small boxes can be slower than the full transform (16³ with 8 bands at 8 threads: 1.21–1.41× the full transform, about 10 µs). Existing full-box transforms are unchanged within noise: in the evo2 before/after sweep for #403, 2 of 240 rows were more than 3 % slower (at most 3.6 %) (#402, #403).
- `tsci-specials`: real parabolic cylinder functions `pbdv`, `pbvv` and `pbwa` (values and derivatives), ported from SciPy's `xsf` `cpu/par_cyl.h` with `Df64` `f64`-fallback support and a parity-reflection fix for `pbvv` at non-negative integer `v` with `x < -7.5` (#181, #416).
- `tenferro-krylov`: `autodiff` feature with `semantic_ad_rules` differentiating traced linear solves (`linsolve`, `shifted_linsolve`) by implicit differentiation in forward and reverse mode and to higher order (in the right-hand side, parameters and shift; unconverged solves fail with `Error::NotConverged`) (#3, #375), and differentiating the traced Hermitian `eigsolve` in the parameters in forward and reverse mode and to higher order (a loss depending on the phase of a complex eigenvector fails with `Error::PhaseDependentCotangent`) (#3, #398).
- `tenferro-nn`: `silu` out-of-tree activation op for concrete, eager and traced `f32` and `f64` tensors, with reverse-mode autodiff saving only the input and static-shape StableHLO lowering through `tenferro-xla` (#265).
- `tsci-optimize`: Hager–Zhang `CG_DESCENT` optimizer (`cg_descent`) and scalar line search (`linesearch::HagerZhang` and `linesearch::scalar_search_hager_zhang`) on a caller-owned vector context (#395).
- `tsci-interpolate`: `ChebyshevSeriesNd` for multi-dimensional fixed-degree tensor-product Chebyshev interpolation on a box with combined value and gradient evaluation (ported from `FastChebInterp.jl`'s `Jevaluate`), plus an intermediate overflow fix in `ChebyshevSeries::derivative` and `isize::MAX` byte-size guards on Chebyshev buffers (#309, #371).

### Changed

- Workspace `tenferro-*` dependencies now require `0.19.1`, which adds derivatives through sub-programs for `tenferro-krylov` autodiff (#375).
- `tsci-specials`: updated pinned `few_special_functions` to `0.2.4` with mpmath regressions for the upstream numerical fixes (#388, #393).

### Fixed

- `tenferro-nn`, `tenferro-special`: restore the 0.19.0 behavior of `default-features = false` (the #342/#347 forward-only gating returns in 0.20.0, #421), and give the new `silu` methods on `NnOps`, `TracedNnOps` and `EagerNnOps` default implementations so 0.19.1 adds no required trait method.
- `tenferro-einsum`: two-operand contractions that lower to one `dot_general` pass `ConjMask` conjugation flags directly to `dot_general` instead of conjugating operands into materialized copies (#411).
- `tenferro-krylov`: implicit linear-solve derivatives now use a scale-relative convergence bound so small tangent and cotangent seeds no longer silently produce zero derivatives; the primal traced `linsolve` keeps its absolute residual tolerance (#400).
- `tsci-optimize`: `tnc::minimize_numerical` and `tnc::fmin_tnc` without a gradient now hold coordinates with equal lower and upper bounds fixed (reporting gradient 0) instead of failing with `StartError::Evaluation` (#356, #357).
- `tsci-specials`: real `hyp2f1` in `f64` and `Df64` where every series, recurrence and transformation cancels, near non-positive integer `c` with tiny `a`/`b`, and at extreme or subnormal parameters (#137, #365, #367, #383).
- `tsci-specials`: `complex::hyp2f1` extended-precision path continuation where every transformation cancels (`|z|` near 1, parameters above ~5) and underflow/early-stop fixes for large negative parameters (#353, #378).
- `tsci-specials`: `hyperu` and `hyp1f1` in `f64` and `Df64` for `b` close to an integer (#352, #361), and for negative integer `a` with negative `b` or extreme parameters (#362, #377, #370, #382).
- `tsci-specials`: `lqn` for `|x| > 1` and large `|x|` (#351, #358), `lqmn` in `f64` near `|x| = 1` (#372, #374) and overflow handling for `|x| < 0.5` (#379, #381), and `pmv` at negative orders and near-integer degrees in `f64` and `Df64` (#351, #363).
- `tsci-specials`: real-degree orthogonal polynomials without series cancellation and with `Df64` accuracy (#349, #359), and integer-degree Jacobi, shifted Jacobi, Gegenbauer and Laguerre polynomials at large, tiny and negative parameters (#350, #366).
- `tsci-specials`: `complex::lambertw` near the branch point `-1/e` and `complex::riemann_zeta` for `34 < |Im z| <= 50`, near poles/zeros and infinite imaginary parts (#354, #360).
- `tsci-specials`: complex `erf`, `erfc`, `erfi`, `erfcx`, `wofz` and `dawsn` at overflow boundaries, large `2 x y` phases and near the axes (#355, #368), `complex::dawsn` imaginary accuracy near the real axis (#380, #397), and subnormal `f64` results for `kolmogorov`, `kolmogc`, `kolmogp` and `smirnovp` (#355, #368).
- `tsci-specials`: `cotdg` near 0 and multiples of 180° and `tandg` near odd multiples of 90° in `f64` (#28, #364).

### Performance

- `tenferro-fft`: cache line-selection plans and make line validation allocation-free (#413).
- `tenferro-fft`: gather blocks of up to 16 neighbouring lines for strided CPU axes (in-place, out-of-place, scaled, real and FFTW provider; bitwise unchanged). Accepted regression: `strided_width 36864:192:1` `c32` on 1 thread is a median 2.5 % slower, with 6 of 16 widths more than 3 % slower (at most 6.5 %) (#394, #396).
- `tenferro-einsum`: use the fast ASCII binary-dot path for conjugated `einsum_into` (#410, #412).
- `tsci-specials`: fast `f64` path for `betainc`, `betaincc`, `betaincinv` and `betainccinv` (#384, #390), and faster `f64` `lgam1p`, `erfinv`, `digamma` near negative roots, and `gammasgn` (#385, #389).
- `tsci-integrate`: cache Gauss–Legendre rules in `fixed_quad` (#386, #391).
- `tsci-interpolate`: speed up `RegularGridInterpolator` cubic evaluation (`rgi_cubic`) and `PPoly::eval` (#387, #392).

### Documentation

- `tsci-specials`: clarify `hyp2f1` precision-loss documentation and record audited upstream issues (#399).

## 0.19.0

All library crates of this workspace are released at 0.19.0 (`tenferro-gpu-smoke` is test-only and not published). Changes since 0.18.0:

### tenferro 0.19

- The `tenferro-*` crates of this workspace now depend on the tenferro 0.19 crates instead of 0.17 (#343).
- `tenferro-nn`: `gelu_tanh_body` now returns `Option<tenferro_tensor::fusible::FusibleBody>` built with the public `FusibleBody::builder`, following tenferro 0.19's `ExtensionOp::fusible_elementwise_body` signature (#343).

### Breaking changes

- `tsci-specials`: the Kolmogorov/Smirnov functions (`kolmogorov`, `kolmogc`, `kolmogp`, `kolmogi`, `kolmogci`, `smirnov`, `smirnovc`, `smirnovp`, `smirnovi`, `smirnovci`) are now generic over `Real` instead of taking `f64`; `f64` results are unchanged (#14).
- `tenferro-nn`: `gelu_tanh_body` now returns `Option<tenferro_tensor::fusible::FusibleBody>` built with the public `FusibleBody::builder`, following tenferro 0.19's `ExtensionOp::fusible_elementwise_body` signature (#343).
- `tenferro-krylov`: krylov 0.5.0 instead of 0.4.0. The execution context is now the last argument of every re-exported solver, of `Workspace::new` and `Workspace::with_capacity`, of `VecBasis::with_capacity`, and of this crate's `TensorBasis::with_capacity`. Migration: `eigsolve(cx, &mut op, ...)` becomes `eigsolve(&mut op, ..., cx)`; a concrete engine can be passed directly (`&mut engine`). The methods of `Vector`, `Basis` and `LinearMap` keep the context right after the receiver (#338).

### Added

- `tsci-specials`: real-order, real-argument modified Bessel functions `iv`, `ive`, `kv` and `kve` in `f64` and `Df64`; where Cephes `iv` or AMOS declare overflow, underflow or a loss of precision although the result is a good `f64`, `f64` evaluates the `Df64` algorithm instead and so differs from SciPy (#13).
- `tsci-specials`: real-order, real-argument `yv` and `yve` in `f64` and `Df64`. `f64` follows AMOS inside its range and the crate's own algorithm outside it (#13).
- `tsci-specials`: the real-argument Airy functions `airy` and `airye` in `f64` and `Df64`, returning `(Ai, Ai', Bi, Bi')` (#13).
- `tsci-specials`: spherical Bessel functions `spherical_jn`, `spherical_yn`, `spherical_in`, `spherical_kn` and their derivatives for real arguments of either sign, in `f64` and `Df64` (#13).
- `tsci-specials`: the Bessel integrals `itj0y0`, `it2j0y0`, `iti0k0` and `it2i0k0`, and the Airy integral `itairy`, in `f64` and `Df64` (#13).
- `tsci-specials`: the Struve integrals `itstruve0`, `it2struve0` and `itmodstruve0` in `f64` and `Df64` (#13).
- `tsci-specials`: `modstruve(v, x)`, SciPy's name for `struve::struve_l`, in `f64` (#102).
- `tsci-specials`: the Riccati–Bessel functions `riccati_jn` and `riccati_yn` with their derivatives, in `f64` and `Df64` (#102).
- `tsci-specials`: `gdtrib(a, p, x)` in `f64` and `Df64` (#14).
- `tsci-specials`: `Df64` versions of Kolmogorov's limiting distribution `kolmogorov`, its complement `kolmogc`, derivative `kolmogp` and inverses `kolmogi` and `kolmogci`, and the one-sided Smirnov distribution `smirnov(n, d)` with `smirnovc`, `smirnovp`, `smirnovi` and `smirnovci`, written from the mathematics in double-double arithmetic (#14).
- `tsci-specials`: `wright_bessel` and `log_wright_bessel` in `f64` and `Df64` (#20).
- `tsci-specials`: the parameter inverses `pdtrik`, `bdtrik`, `nbdtrik`, `btdtria`, `btdtrib`, `gdtria`, `gdtrix` and `chdtriv`, in `f64` only (#98).
- `tsci-specials`: the non-central distribution functions `chndtr`, `ncfdtr` and `nctdtr`, and their inverses `chndtrix`, `chndtridf`, `chndtrinc`, `nctdtrit`, `nctdtridf`, `nctdtrinc`, `ncfdtri`, `ncfdtridfd`, `ncfdtridfn` and `ncfdtrinc`, in `f64` only (#98).
- `tsci-specials`: `bdtrin`, `nbdtrin` and `fdtridfd`, in `f64` only (#98).
- `tsci-specials`: `tklmbda`, `nrdtrimn` and `nrdtrisd`, in `f64` only (#98).
- `tsci-specials`: real-argument Bessel derivatives `yvp`, `ivp` and `kvp` in `f64` and `Df64` (#99).
- `tsci-specials`: the complex zeros of `Y_0`, `Y_1` and `Y_1'` (`y0_complex_zeros`, `y1_complex_zeros`, `y1p_complex_zeros`), in `f64` (#99).
- `tsci-specials`: the complex zeros `erf_zeros`, `fresnel_zeros`, `fresnelc_zeros` and `fresnels_zeros`, in `f64` (#99).
- `tsci-specials`: zeros of the integer-order Bessel functions and their derivatives, `jn_zeros`, `jnp_zeros`, `yn_zeros`, `ynp_zeros`, `jnyn_zeros`, `y0_zeros`, `y1_zeros`, `y1p_zeros` and `jnjnp_zeros`, in `f64` (#99).
- `tsci-specials`: zeros of the Airy functions (`ai_zeros`, `bi_zeros`) and of the Kelvin functions (`ber_zeros`, `bei_zeros`, `ker_zeros`, `kei_zeros`, `berp_zeros`, `beip_zeros`, `kerp_zeros`, `keip_zeros`, `kelvin_zeros`), in `f64` (#99).
- `tsci-optimize`: trust-region minimization methods `trust-ncg`, `dogleg` and `trust-exact` (#197).
- `tsci-interpolate`: `ChebyshevSeries`, a Chebyshev approximation with an adaptive degree after chebfun or a fixed degree, with evaluation, derivative, antiderivative, definite integral, real and complex roots, plus `chebyshev_lobatto_points` and `chebyshev_lobatto_weights` (#309).
- `tenferro-krylov`: `KrylovOperator::record`, which records a linear operator `A(θ)·x` written with tenferro traced operations once, with symbolic shapes, and `KrylovOperator::check_inputs` (#3).
- `tenferro-krylov`: `TracedKrylovOps` with `eigsolve` (Hermitian Lanczos), `linsolve` and `shifted_linsolve` (CG, GMRES), which record a solve of a `KrylovOperator` as one operation of a traced program, for `F64` and `C64` on CPU engines. A solve that does not converge fails with `Error::NotConverged`, or returns the last iterate with `Unconverged::Return`. The runtime needs `tenferro_krylov::extension_module`. There are no derivatives and no eager entry yet (#3).

### Changed

- `tsci-specials`: `ellipkinc(phi, 1)` is odd in `phi`: `-inf` for `phi <= -pi/2`, where xsf and SciPy give `+inf`. `digammainv(y)` below about `-1.34e154` returns the value, about `-1/y`, instead of NaN (#28).
- `tsci-optimize`: the MINPACK hybrid solver (`fsolve`, `root` with `hybr`) now follows MINPACK in variable scaling after a zero Jacobian column and in stop-code priority; runs can take a different path and end with a different `x`, call count, status and `success` (#279).
- `tsci-optimize`: the MINPACK Levenberg–Marquardt solver (`least_squares` with `lm`, `leastsq`, `root` with `lm`, `curve_fit` with `lm`) now follows MINPACK in variable scaling, trust-radius shrinking after a rejected first step and stop-code priority; runs can take a different path and end with a different `x`, call count and status (#289).
- `tsci-optimize`: the damped solve of the Levenberg–Marquardt solver no longer loses accuracy when the damping is much larger than `R`; steps of other runs change in their last bits (#307).
- `tsci-optimize`: `trust-exact` now scales a Hessian with `‖H‖∞` above `2^960` and the gradient by `2^128`; results can change above `2^960` and are bit-identical at or below it (#296).

### Fixed

- `tsci-specials`: `struve::struve_h` and `struve::struve_l` no longer return NaN or a wrong infinity at large orders and at `x = 0` for orders below -1; `struve_l` keeps its accuracy at large negative orders (`few_special_functions` 0.2.3) (#102, #13).
- `tsci-specials`: `chdtr` for `f64` keeps full accuracy where `x` is below `2^-1021`; xsf's hand-written regression cases of the distribution functions are now tests (#14).
- `tsci-specials`: the audit rows of #28. `ellipj` with a phase from `2^30` on, `gamma`/`digamma` of tiny arguments, `digamma`/`lbeta`/`poch` near `f64::MAX`, `zeta` next to its zeros and at extreme arguments, `stirling2` and `gen_harmonic` next to overflow, `binom` next to negative integers, `ellipkinc` near an odd multiple of `pi/2`, Carlson forms with extreme arguments, and `Df64` `beta`/`lbeta`/`binom`/`poch`/`zeta`/`digamma` edge cases now meet their documented bounds or return the correct special value (#28).
- `tsci-specials`: `lbeta` and `beta` for `f64` with `a + b` beyond 171.62, `binom` where `beta` changes, `poch` where the recurrence product leaves the range, `elliprd`/`elliprg` with extreme arguments, and `Df64` subnormal `beta` (#318).
- `tsci-specials`: `zeta(s, q)` for odd `s` at or near a negative half-integer, for `q < 0` and a large integer `s`, and `zeta(inf, q)` for `q` below about `-2^31`, in `f64` and `Df64` (#318).
- `tsci-specials`: `betaincinv` and `betainccinv` no longer return NaN at a shape below `1e-35`, at ordinary shapes for small probabilities, or fail their documented bound with both shapes below 0.25; `fdtri` inherits the fixes (#319, #321, #322).
- `tsci-specials`: `betainc` and `betaincc`, and the functions built on them, keep their accuracy where one shape is huge (at least `2^80`) and the other at most 4096; they were off by several times the documented bound from shapes near `1e100` up. Where `a + b` overflows and `x` is next to an end, they return 0 or 1 instead of NaN (#98).
- `tsci-specials`: `jvp` edge cases for `f64` and `Df64`, including infinite derivative terms, infinite order for `Df64`, and `fdtr`/`fdtrc`/`fdtri` at tiny or subnormal degrees of freedom; `Df64` `smirnovp` just above a jump `m/n` (#297, #99, #14).
- `tsci-optimize`: `trust-exact` no longer overflows in the Gershgorin bounds when a Hessian diagonal entry is larger in magnitude than `f64::MAX / 2` (#197).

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
