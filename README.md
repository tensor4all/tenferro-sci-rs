# tenferro-sci-rs

General numerical algorithms on top of [tenferro-rs](https://github.com/tensor4all/tenferro-rs),
in the role SciPy plays for NumPy: Krylov solvers, optimizers, special
functions, integrators and interpolation. CPU first, autodiff wherever
possible, GPU where it pays.

**Status:** Four independent core crates (`tsci-specials`, `tsci-optimize`,
`tsci-interpolate`, `tsci-integrate`) and six tensor-facing `tenferro-*`
extension crates (`tenferro-fft`, `tenferro-einsum`, `tenferro-ext-tropical`,
`tenferro-special`, `tenferro-krylov`, `tenferro-nn`) live in this workspace
(plus the unpublished test-only `tenferro-gpu-smoke` crate). All ten library
crates are published on crates.io at `0.18.0`. Features that exist only on
`main` are not part of `0.18.0`. The design is in
[tensor4all-meta · docs/design/tenferro-sci.md](https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/tenferro-sci.md).

Coding agents choosing or calling a core should load the bundled
[downstream-usage skill](.agents/skills/tenferro-sci-rs-usage/SKILL.md).

![tenferro-sci-rs crates sit on tenferro and on pure Rust algorithm cores that any Rust code can use](https://raw.githubusercontent.com/tensor4all/tensor4all-meta/main/docs/design/figures/sci_layers.svg)

The figure is maintained with the design document in tensor4all-meta
(`docs/design/figures/make_sci_figures.py`).

## Version compatibility

| `tenferro-sci-rs` | Compatible `tenferro` |
| --- | --- |
| 0.17 | 0.16 |
| 0.18 | 0.17 |
| 0.19 | 0.19 |

0.18.0 is published on crates.io (compatible with `tenferro` 0.17).

## Planned crates

| Crate | SciPy counterpart | Contents | Core |
| --- | --- | --- | --- |
| `tenferro-optimize` | `optimize` | L-BFGS, Levenberg–Marquardt, trust region, root finding | [`tsci-optimize`](crates/tsci-optimize) |
| `tenferro-integrate` | `integrate` | adaptive quadrature, multiple integrals, tanh-sinh quadrature, series summation | [`tsci-integrate`](crates/tsci-integrate) |
| `tenferro-interpolate` | `interpolate` | splines, grid interpolation, Chebyshev | [`tsci-interpolate`](crates/tsci-interpolate) |

All crates live in this one workspace and are released together at one
version. Algorithms that need only vector operations sit in independent,
pure Rust cores that do not depend on tenferro, so any Rust code can use them;
the `tenferro-*` crates add tenferro tensors (CPU and GPU), autodiff rules,
batching and traced use on top.

## Independent cores in this workspace

| Crate | Contents | Status |
| --- | --- | --- |
| [`tsci-specials`](crates/tsci-specials) | Special functions, a port of SciPy's [xsf](https://github.com/scipy/xsf): `f64` today; `Df64` (xprec) behind the `xprec` feature, added on request. Gamma family (gamma, beta, polygamma, zeta, Stirling numbers, ...), incomplete gamma and beta ratios/inverses and chi-square probabilities/inverse, real-order modified Bessel functions (`iv`, `ive`, `kv`, `kve`; on `main`, unreleased) and ratios (`iv_ratio`, `iv_ratio_c`), real-order Bessel functions of the second kind (`yv`, `yve`) and the real Airy functions (`airy`, `airye`) (both on `main`, unreleased), complete and incomplete elliptic integrals, Jacobi elliptic functions and Carlson forms, elementary helpers (`cosm1`, `xlogy`, `sinpi`, `exp10`, ...), Box-Cox transforms and inverses (`boxcox`, `boxcox1p`, `inv_boxcox`, `inv_boxcox1p`), Wright's generalized Bessel function (`wright_bessel`, `log_wright_bessel`; on `main`, unreleased), classical orthogonal polynomials of integer and real degree, Legendre functions (`pmv`, associated, spherical, second kind), and the error-function family (`erf`, `erfcx`, `erfi`, `dawsn`, `ndtr`, `ndtri`, inverses, `fresnel`, `owens_t`, `voigt_profile`; the last two have no `Df64` version), Poisson probabilities (`pdtr`, `pdtrc`, `pdtri`), binomial, negative-binomial, F and gamma distribution functions (`bdtr`, `nbdtr`, `fdtr`, `gdtr`, complements and inverses; `gdtrib` is on `main`, unreleased), the real Kelvin functions (`ber`, `bei`, `ker`, `kei` and their derivatives), and the integrals of the Bessel functions of order 0 and of the Airy functions (`itj0y0`, `it2j0y0`, `iti0k0`, `it2i0k0`, `itairy`; on `main`, unreleased) so far. The crate also re-exports `few_special_functions` 0.2.4; its compatibility and regression checks are documented in [`tsci-specials`](crates/tsci-specials). | published on crates.io (0.18.0) |
| [`tsci-optimize`](crates/tsci-optimize) | Unconstrained L-BFGS (the `bounds=None` path of SciPy's `L-BFGS-B`) as an ask/tell state machine on a caller-defined `Vector` (`f64`, with a closure driver `minimize`), built on a port of SciPy's Moré–Thuente strong-Wolfe search (MINPACK-2 `dcsrch`/`dcstep`, `scipy.optimize._dcsrch`) with the semantics of `scalar_search_wolfe1`. Unconstrained BFGS (SciPy's `minimize(method="BFGS")`, with `wolfe2` fallback) with a dense inverse Hessian (host memory) as an ask/tell state machine on the same search. Checked against recorded SciPy 1.16.3 runs (requested points, evaluation counts and terminations; BFGS also step by step against exact mpmath results, and as a trajectory only where SciPy's `wolfe2` fallback never fires) and the paper's Tables I–VI; bounded L-BFGS-B (`lbfgsb`) and the Wolfe-2 zoom search (`scalar_search_wolfe2` / `linesearch::zoom`) are also included, checked against the recorded runs listed in the crate's doc and `tests/data/` READMEs. The crate also provides `least_squares` (Levenberg–Marquardt, `trf`, `dogbox`), `curve_fit`, `root`/`root_scalar`, `minimize_scalar`, CG and Newton-CG, Nelder–Mead, Powell, TNC, finite-difference derivatives and `linear_sum_assignment`; trust-region minimization (`trust-ncg`, `dogleg`, `trust-exact`) is on `main`, unreleased. | published on crates.io (0.18.0) |
| [`tsci-interpolate`](crates/tsci-interpolate) | AAA rational approximation (a port of SciPy's `scipy.interpolate.AAA`, SciPy 1.16.3 `_bary_rational.py`) for `f64` and `Complex<f64>` on plain slices, with the barycentric evaluation (also for a batch shape), `support_points`, `support_values`, `poles()`, `residues()`, `roots()` and `clean_up()`. A fit that does not converge is an error (`Aaa::fit`) or a report field (`Aaa::fit_best_effort`), not a warning. The SVD, the generalized eigenvalue problem and the products are colmat's. Checked against recorded SciPy runs (selection exactly, the function, poles, residues and roots with a stated tolerance each) and against closed-form poles and residues. It also provides Floater–Hormann and polynomial barycentric interpolation, `PPoly` with cubic Hermite, PCHIP, Akima and Makima splines, and `RegularGridInterpolator` and `interpn` with linear, nearest, slinear, cubic, quintic, PCHIP and legacy spline methods on f64 axes, and `ChebyshevSeries` / `ChebyshevSeriesNd` (on `main`, unreleased), a Chebyshev approximation with an adaptive degree after chebfun and fixed-degree multi-dimensional interpolation with gradients after FastChebInterp.jl (no SciPy counterpart; checked against mpmath and NumPy). | published on crates.io (0.18.0) |
| [`tsci-integrate`](crates/tsci-integrate) | Sample-based numerical integration on 1-D `f64` slices (ported from SciPy 1.16.3 `scipy/integrate/_quadrature.py`): `trapezoid`, `cumulative_trapezoid`, `simpson` (with Cartwright's even-`N` correction), `cumulative_simpson`, and `romb`, checked against 78 recorded SciPy 1.16.3 cases (`1e-14` abs + `1e-13` rel) and two-precision `mpmath` integrals. Adaptive quadrature (`quad`, a port of QUADPACK `dqagse`/`dqagie`/`dqagpe`, with break points), vector quadrature (`quad_vec`), multiple integrals (`nquad`, `dblquad`, `tplquad`), fixed Gauss–Legendre quadrature (`fixed_quad`), Newton–Cotes rules (`newton_cotes`), tanh-sinh quadrature (`tanhsinh`, `tanhsinh_batch`) and series summation (`nsum`, `nsum_batch`) are checked against recorded SciPy 1.16.3 runs (see the crate's SciPy mapping table); Gauss–Kronrod rules (`kronrod`) are checked against mpmath and static QUADPACK rules. | published on crates.io (0.18.0) |

## tenferro crates in this workspace

| Crate | Contents | Status |
| --- | --- | --- |
| [`tenferro-special`](crates/tenferro-special) | Elementwise `lgamma`, `digamma`, `polygamma(n, x)` (with `trigamma` at `n = 1`), `i0e` and `i1e` as tenferro extension ops on concrete, eager and traced tensors, for `F32` and `F64`; semantic AD rules (`lgamma → digamma`, `polygamma(n) → polygamma(n + 1)`, `i0e`/`i1e` as the scaled-Bessel derivative chain, with the removable `i1e'(0) = 1/2`), CPU only. Checked against mpmath reference tables, special values, concrete/eager/traced agreement and AD checks. | published on crates.io (0.18.0) |
| [`tenferro-krylov`](crates/tenferro-krylov) | The forward path of [`krylov`](https://github.com/Ryo-wtnb11/krylov-rs) 0.5.0 (re-exported; the released 0.18.0 has krylov 0.4.0) on tenferro tensors: `TensorVec` (a tensor of any shape as a `krylov::Vector`, through tenferro's session BLAS-1) and `TensorBasis` (the basis as one tensor, block operations as single contractions); a closure over tensors is the linear map. `eigsolve` (Lanczos; SciPy `eigsh` with `LM`/`LA`/`SA`), `linsolve` with `Cg` and `Gmres` (SciPy `cg`, `gmres`), for `f64` and `Complex64` on the CPU engine, checked against dense ground truth and SciPy 1.16.3. On `main`, unreleased: `KrylovOperator::record` records an operator `A(θ)·x` once with symbolic shapes, and `TracedKrylovOps` solves with it (`eigsolve`, `linsolve`, `shifted_linsolve`) as one operation of a traced program; `semantic_ad_rules` (feature `autodiff`) differentiates the traced linear solves by implicit differentiation, checked against finite differences. No autodiff rule for `eigsolve` and no eager solve of a recorded operator yet (#3). | published on crates.io (0.18.0) |
| [`tenferro-nn`](crates/tenferro-nn) | Neural-network activations for `f32` and `f64`. Use `gelu_tanh` (tanh approximation of GELU) or `silu` (`x * sigmoid(x)`, unreleased) on concrete tensors (`NnOps`), in eager sessions (`EagerNnOps`) or in traced graphs (`TracedNnOps`). Tracing records one extension node per activation. Both rules in `semantic_ad_rules` save only the input for reverse mode. | published on crates.io (0.18.0) |
| [`tenferro-fft`](crates/tenferro-fft) | Complex (`fft`/`ifft`/`fftn`/`ifftn`), real (`rfft`/`irfft`/`rfftn`/`irfftn`), R2R (DCT/DST I–IV), and DHT transforms on concrete, eager, and traced tensors, with `FftExecutor` plan caching, in-place and `_into` execution, optional autodiff (`autodiff`), optional cuFFT (`cuda`), and optional runtime-loaded FFTW (`fftw`; see `crates/tenferro-fft/NOTICE`). Guide: [`docs/guides/tenferro-fft.md`](docs/guides/tenferro-fft.md). Migrated from `tensor4all/tenferro-rs` (`01ed8d9f`). | published on crates.io (0.18.0) |
| [`tenferro-einsum`](crates/tenferro-einsum) | Einstein summation (`Subscripts`, contraction-order planning via `omeco`, concrete/eager/traced APIs, `EinsumPlan`, slicing, sampled einsum, extension runtime, semantic AD rules behind `autodiff`, CUDA execution behind `cuda`, and StableHLO/PJRT XLA lowering tests against `tenferro-xla`). Guide and tutorials: [`docs/guides/einsum.md`](docs/guides/einsum.md), [`docs/tutorials/einsum-subscripts-to-gradients.md`](docs/tutorials/einsum-subscripts-to-gradients.md), [`docs/tutorials/xla-einsum-backend.md`](docs/tutorials/xla-einsum-backend.md). Migrated from `tensor4all/tenferro-rs` (`01ed8d9f`). | published on crates.io (0.18.0) |
| [`tenferro-ext-tropical`](crates/tenferro-ext-tropical) | Tropical semiring extension (`MaxPlus`, `MinPlus`, `MaxMul`), eager tropical einsum with argmax, compositional and fused traced tropical matmul/einsum extension ops, optional `tropical-gemm` acceleration, optional semantic AD rules (`autodiff`), and CUDA compositional coverage (`cuda`). Tutorial: [`docs/tutorials/tropical-extension.md`](docs/tutorials/tropical-extension.md). Migrated from `tensor4all/tenferro-rs` (`01ed8d9f`). | published on crates.io (0.18.0) |

On `main`, [forward-only CPU builds](docs/guides/forward-only-cpu.md) of `tenferro-nn` and
`tenferro-special` can omit the autodiff dependency.

## Using `tsci-specials`: `f64` by default, double-double opt-in

```toml
tsci-specials = { git = "https://github.com/tensor4all/tenferro-sci-rs" }                        # f64 only
tsci-specials = { git = "https://github.com/tensor4all/tenferro-sci-rs", features = ["xprec"] }  # f64 and Df64
```

The port is scoped to `f64` for now; `Df64` versions are added when someone asks for them. The `Df64` code that exists is kept as it is behind the feature, not extended, and may be incomplete. The default build is `f64` only and does not depend on `xprec`. The `xprec` feature adds a
`Real` implementation for `xprec::Df64` (double-double, about 32 significant digits), so every
function also accepts `Df64`, computed with the precision-adaptive algorithms, and pulls in the
`xprec` dependency. Without the feature `Df64` is not a `Real`: code that passes one does not
compile, and nothing falls back to `f64`.

## Validation

Results are compared numerically against SciPy (for parity) and mpmath (for
ground truth), with derivatives checked against reference data or finite
differences. See [REPOSITORY_RULES.md](REPOSITORY_RULES.md).

## Contributing

Start with [CONTRIBUTING.md](CONTRIBUTING.md). Coding agents start from
[AGENTS.md](AGENTS.md).

### Contributions we are looking for

- **Special functions in [`tsci-specials`](crates/tsci-specials).** More families ported
  from SciPy's xsf, tests and reference values first; physics functions beyond
  SciPy (Fermi–Dirac and Bose–Einstein integrals, Debye, Coulomb wave and
  others, see [#2](https://github.com/tensor4all/tenferro-sci-rs/issues/2));
  more double-double (`xprec` feature) variants.
- **`tenferro-krylov`** following its design in
  [#3](https://github.com/tensor4all/tenferro-sci-rs/issues/3); the path
  without autodiff, traced solves on a recorded operator and the autodiff rules of
  the linear solves are done; the autodiff rule of `eigsolve` comes next.
- **`tenferro-optimize`**, starting from the Adam, L-BFGS and
  Levenberg–Marquardt code in
  [tenferro-examples](https://github.com/tensor4all/tenferro-examples).
- **Reference data**: scripts that generate SciPy and mpmath values and
  derivatives for the tests.

The order of work and what each crate waits for are in the
[design](https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/tenferro-sci.md#order-of-work).

### Software paper: join as a co-author

We plan to submit a software paper on tenferro at the end of January 2027 (the
journal is not fixed and acceptance is not guaranteed). People who make a
substantial contribution to tenferro-sci-rs, tenferro-rs and its upstream
crates, or tenferro-examples can join the author list. The criteria and how to
apply are in [tensor4all/tenferro-paper](https://github.com/tensor4all/tenferro-paper)
([AUTHORS-NOTES.md](https://github.com/tensor4all/tenferro-paper/blob/main/AUTHORS-NOTES.md));
contributors coordinate in the tenferro Matrix room
[#tenferro-tensor4all:matrix.org](https://matrix.to/#/#tenferro-tensor4all:matrix.org).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. Code ported from other projects
keeps its upstream license as well; each such crate declares it.

Which external projects each crate builds on, the algorithm-origin references
and how to cite them are in the
[Provenance and Citation Policy](docs/PROVENANCE_AND_CITATION_POLICY.md).

The `tsci-specials` real-order Bessel `jv(v, x)`, `jve(v, x)`, `yv(v, x)` and `yve(v, x)`
(`yv` and `yve` are on `main`, unreleased) support `f64` and optional `xprec::Df64`; see its API documentation for domains and accuracy. The
[implementation and validation record](docs/worklogs/2026-12-04-real-bessel-j.md)
tracks this slice of #13.
