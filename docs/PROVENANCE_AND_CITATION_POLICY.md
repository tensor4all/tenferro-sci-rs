# Provenance and Citation Policy

This document records which tenferro-sci-rs components build on which external
projects, which implemented algorithms originate in which publications, and
how we ask research users to cite them. We maintain it because modern
development, human or AI-assisted, makes it easy to write one codebase while
referencing another, and the scientific contribution of the referenced
projects deserves visible credit beyond what licenses require. When a new
component references external code, designs, or published algorithms, add it
here in the same PR.

The format follows that of
[tenferro-rs](https://github.com/tensor4all/tenferro-rs/blob/main/docs/PROVENANCE_AND_CITATION_POLICY.md).
As agreed with the maintainer in
[#50](https://github.com/tensor4all/tenferro-sci-rs/issues/50), the file and
the license notices must agree: a row that says **Port** or **Derived
(license)** names a license or notice file that is present in that crate, and
every license or notice file in a crate is named by at least one row.

**Status of this file.** The `tsci-optimize` and `tsci-interpolate` rows were checked
against the module headers and the license files of the crates. The `tsci-specials`
lineage is taken from its license files and the module headers of `src/xsf/`.
The per-function algorithm origins are partly mapped: the Gauss quadrature
rules have a separate row below, and the preexisting special-function families
whose origins remain unchecked are marked **not yet mapped** below. The table
claims no more than was verified.

## Citation policy

Citations should reflect the full lineage of the methods you use, not only
the topmost software layer. This is a permanent style, not a stopgap: when a
tenferro software paper appears, it will be added to the list below in
addition to, not in place of, the upstream citations.

- Cite the original papers of the algorithms your work relies on (see
  "Algorithm origins" below).
- Check the citation policies of the upstream projects listed in the
  component table and apply them recursively. Those we found:
  - **SciPy** (the source of every port here) asks to be cited through
    P. Virtanen et al., “SciPy 1.0: fundamental algorithms for scientific
    computing in Python,” *Nature Methods* 17, 261–272 (2020),
    [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2)
    ([scipy.org/citing-scipy](https://scipy.org/citing-scipy/)). Cite it
    when you use `tsci-optimize`, `tsci-interpolate` or `tsci-specials`.
  - **mpmath** (used to generate reference data) ships a `CITATION.bib`
    (“mpmath: a Python library for arbitrary-precision floating-point
    arithmetic”, The mpmath development team, <https://mpmath.org/>): cite it
    with the version you used (1.3.0 for the reference data here).
  - **Checked, no citation policy found** (on 2026-11-29): the READMEs of
    xsf, xsref, SpecialFunctions.jl, Chebfun and xprec-rs; the README of
    `few_special_functions` (it states its own lineage instead: ported from
    FewSpecialFunctions.jl and adapted from M. R. Zaghloul's implementations
    for `dawson` and `fresnel`; its notices are in its `LICENSES/`); the
    mpmath documentation page; Nocedal's L-BFGS-B page. For these, cite the
    papers and books listed under "Algorithm origins".
  - **Not checked:** MINPACK-2, Cephes, Boost, the Faddeeva package, Zhang
    and Jin's specfun. If one of these projects publishes a policy, add it
    here.
- tenferro-sci-rs itself does not yet have a software paper; if you need to
  reference it directly, cite the repository URL and the version or commit
  you used.

## Component provenance

This table records intellectual provenance (designs, algorithms, and code
lineage), not the Cargo dependency graph; see each crate's `Cargo.toml` for
actual dependencies. The relationship vocabulary is that of tenferro-rs:

- **Port**: reimplementation of a specific upstream library, following its
  public API and algorithms.
- **Derived (license)**: contains code following the upstream implementation
  closely enough to carry its license terms. In this repository the term
  **also** covers behaviour *derived by reading* the upstream source without
  copying it, where the notice is kept for that reason (a departure from
  tenferro-rs, accepted in #50); such rows say so.
- **Original**: (an addition to the tenferro-rs vocabulary, accepted in #50)
  written independently from a published algorithm or formula; no source code
  was translated.
- **Inspired**: architecture, data structures, or API design modeled on the
  upstream; implementation independent.
- **Compatible**: interoperates with the upstream's conventions; validated
  against it.
- **Backend**: delegates execution to the upstream (also an actual
  dependency).
- **Generated (runtime)**: reference data produced by running the upstream
  as a program; contains no upstream source text.

Components with more than one provenance relationship get one row per
relationship; the role is stated only on the first row. A **Port** row is
also a derived work and names its license files; **Derived (license)** rows
are used for the further lineage a port carries (for example Cephes through
xsf) and for behaviour derived by reading. The last column (**License
file**, an addition to the tenferro-rs table, accepted in #50) names
the license or notice file in the crate directory that backs the row (all
paths are relative to the crate); the crate's own `LICENSE-MIT` and
`LICENSE-APACHE` are not listed.

SciPy references are to v1.16.3, commit
`b9105ccc2237f57acb1060202cd77f6dd264fb34`, unless stated otherwise.

### `tsci-optimize` (`crates/tsci-optimize`)

| Component | Role | Design/code provenance | Relationship | License file |
| --- | --- | --- | --- | --- |
| `tsci_optimize::linesearch` | Moré–Thuente strong-Wolfe line search | [SciPy](https://github.com/scipy/scipy) `scipy/optimize/_dcsrch.py` (`DCSRCH`, `dcstep`), itself SciPy's Python translation (scipy/scipy#19060) of MINPACK-2 `dcsrch.f` / `dcstep.f` (Argonne National Laboratory and University of Minnesota; algorithm of MINPACK-1, Moré and Thuente) | Port: `src/linesearch/dcstep.rs` and `more_thuente.rs` name SciPy's file and commit | `LICENSE-BSD-3-Clause-scipy` (SciPy's translation), `LICENSE-NOTICE-minpack2` (the chain, and the attribution blocks kept verbatim from the Fortran files, which carry no license text) |
| `tsci_optimize::linesearch::zoom`, `tsci_optimize::linesearch::scalar_search_wolfe2` | Zoom strong-Wolfe line search (SciPy's `wolfe2`), as an ask/tell state machine and a closure driver | [SciPy](https://github.com/scipy/scipy) `scipy/optimize/_linesearch.py` (`scalar_search_wolfe2`, `_zoom`, `_cubicmin`, `_quadmin`) at `b9105ccc2237f57acb1060202cd77f6dd264fb34`; the algorithm is the one SciPy's docstrings cite (see "Algorithm origins") | Port: `src/linesearch/zoom/{config,state,interp}.rs` and `src/linesearch/wolfe2.rs` name SciPy's file, commit and functions; the departures are listed in their headers and in `docs/upstream-issues.md` | `LICENSE-BSD-3-Clause-scipy` |
| `tsci_optimize::lbfgs` | Unconstrained L-BFGS (ask/tell) | Two-loop recursion and ring buffer of the stored pairs, from the papers (see "Algorithm origins") | Original (`src/lbfgs/twoloop.rs`, `memory.rs`; no source translated) | — |
| `tsci_optimize::lbfgs` | | SciPy `scipy/optimize/__lbfgsb.c` (`mainlb`, `lnsrlb`) and `_lbfgsb_py.py` (`_minimize_lbfgsb`), SciPy's C translation (scipy/scipy#21314) of L-BFGS-B 3.0 (Zhu, Byrd, Lu, Nocedal, Morales) | Derived (license): the driver semantics (order of the stopping tests, counting of line-search trials, reset after a failed search, first trial step, scaling of the initial matrix) were derived by reading; no source copied, the control flow is not a line-by-line translation | `LICENSE-NOTICE-lbfgsb` (chain and the L-BFGS-B 3.0 license text), `LICENSE-BSD-3-Clause-scipy` |
| `tsci_optimize::lbfgsb` | Bounded L-BFGS-B (ask/tell and closure driver) | SciPy `scipy/optimize/__lbfgsb.c` (`mainlb`, `cauchy`, `freev`, `subsm`, `lnsrlb`) and `_lbfgsb_py.py` (`_minimize_lbfgsb`), following Byrd et al. (1995), Zhu et al. (1997), and Morales and Nocedal (2011) | Derived (license): compact Hessian, generalized Cauchy point, free-subspace minimization, feasible line search and driver semantics are implemented from the formulas and source behavior; no source copied, not a line-by-line translation | `LICENSE-NOTICE-lbfgsb`, `LICENSE-BSD-3-Clause-scipy` |
| `tsci_optimize::bfgs` | Unconstrained BFGS (ask/tell), dense inverse Hessian | SciPy `scipy/optimize/_optimize.py` (`_minimize_bfgs`, `_line_search_wolfe12`, `wolfe1` branch) | Derived (license): the semantics were derived by reading. `bfgs` runs the Moré–Thuente search only; SciPy's `wolfe2` fallback is ported as `tsci_optimize::linesearch::zoom` (row above) but `bfgs` does not call it yet (the wiring is the next PR of #49) | `LICENSE-BSD-3-Clause-scipy` |
| `tsci_optimize::bfgs` | | Inverse-Hessian update `H' = (I − ρ s yᵀ) H (I − ρ y sᵀ) + ρ s sᵀ` (`src/bfgs/update.rs`) | Original: written from the formula | — |
| `tsci_optimize::least_squares` | Levenberg–Marquardt least squares (`leastsq`, `least_squares(method="lm")`) | [SciPy](https://github.com/scipy/scipy) `scipy/optimize/__minpack.c` (`lmdif`, `lmder`, `lmpar`) and Python wrappers `scipy/optimize/_minpack_py.py`, `_lsq/least_squares.py`, v1.16.3 at `b9105ccc2237f57acb1060202cd77f6dd264fb34` | Port: Rust driver follows MINPACK's scaled LM and `lmpar` bracket/Newton control; dense factorizations/solves use colmat QR instead of packed `qrfac`/`qrsolv`, with measured noisy-fit status deviations in `tests/data/minpack/README.md` | `LICENSE-NOTICE-minpack` (MINPACK-1 notice), `LICENSE-BSD-3-Clause-scipy` (SciPy's C translation and wrappers) |
| `tsci_optimize::root` | Powell hybrid nonlinear root solver (`fsolve`, `root(method="hybr")`) and root wrapper (`root(method="lm")`) | [SciPy](https://github.com/scipy/scipy) `scipy/optimize/__minpack.c` (`hybrd`, `hybrj`, `dogleg`) and Python wrappers `scipy/optimize/_minpack_py.py`, `_root.py`, v1.16.3 at `b9105ccc2237f57acb1060202cd77f6dd264fb34` | Port: MINPACK dogleg, trust-region and Broyden update control; colmat handles QR refreshes and solves, with O(n²) Givens updates between full refreshes. Wrapper count and rank-deficient pressure-network deviations are measured in `tests/data/minpack/README.md`; `root(method="lm")` reuses `tsci_optimize::least_squares` | `LICENSE-NOTICE-minpack` (MINPACK-1 notice), `LICENSE-BSD-3-Clause-scipy` (SciPy's C translation and wrappers) |
| `tsci-optimize` | Reference data (`tests/data/minpack`) | SciPy 1.16.3 and NumPy 2.3.5, run by `scripts/gen_minpack_least_squares_reference.py` | Generated (runtime): recorded `least_squares(method="lm")` and legacy `leastsq` fits, including SciPy's noisy quadratic regression inputs | — |
| `tsci-optimize` | Reference data (`tests/data/*`) | SciPy 1.16.3 (numpy 2.3.5, mpmath 1.3.0 for BFGS and unbounded L-BFGS), run by `scripts/gen_minimize_{linesearch,lbfgs,lbfgsb,bfgs}_reference.py` | Generated (runtime): recorded runs of SciPy, and exact mpmath values for the BFGS step checks | — |
| `tsci_optimize::root_scalar` | Bracketed scalar roots (`bisect`, `brentq`, `brenth`, `ridder`, `toms748`) and open scalar roots (Newton, secant, Halley), as ask/tell states and closure drivers | SciPy v1.16.3 `scipy/optimize/Zeros/{bisect,brentq,brenth,ridder}.c`, `_zeros_py.py` (`newton`, `TOMS748Solver`) and `_root_scalar.py` at `b9105ccc2237f57acb1060202cd77f6dd264fb34` | Port: Rust implementations follow SciPy's method transitions and scalar callback semantics; no upstream source is copied. The source files name the upstream files, commit and replayed deviations | `LICENSE-BSD-3-Clause-scipy` (`src/root_scalar/`) |
| `tsci_optimize::root_scalar::{fixed_point,FixedPointState}` | Scalar fixed-point iteration and Steffensen `del2` acceleration | SciPy v1.16.3 `scipy/optimize/_minpack_py.py` (`fixed_point`, `_fixed_point_helper`, `_del2`) at `b9105ccc2237f57acb1060202cd77f6dd264fb34` | Port: the recurrence and convergence test follow SciPy; the code is a Rust reimplementation with ask/tell reporting | `LICENSE-BSD-3-Clause-scipy` (`src/root_scalar/fixed_point.rs`) |
| `tsci_optimize::minimize_scalar::{bracket,brent,golden,bounded,fminbound}` | Downhill bracket discovery and scalar minimizers, as ask/tell states and closure drivers | SciPy v1.16.3 `scipy/optimize/_optimize.py` (`bracket`, `Brent`, `_minimize_scalar_golden`, `_minimize_scalar_bounded`) at `b9105ccc2237f57acb1060202cd77f6dd264fb34` | Port: Rust reimplementations follow the request order and transition formulas; no upstream source is copied. The module header lists explicit dispatch and invalid/non-finite behavior differences | `LICENSE-BSD-3-Clause-scipy` (scoped to `src/minimize_scalar/` in `src/minimize_scalar/mod.rs`) |
| `tsci_optimize::minimize_scalar` | SciPy scalar-minimization and bracket reference data (`tests/data/minimize_scalar/*`) | SciPy 1.16.3 and NumPy 2.3.5, run by `scripts/gen_minimize_scalar_reference.py` | Generated (runtime): recorded SciPy requests and outcomes, generated from SciPy's scalar optimization and bracket tests | — |
| `tsci-optimize` | Scalar root reference data (`tests/data/root_scalar/*`) | SciPy 1.16.3 and NumPy 2.3.5, run by `scripts/gen_root_scalar_reference.py` over SciPy's APS root collection and scalar root/fixed-point tests; mpmath 1.3.0 supplies the independent `sin(x) - x/2` root | Generated (runtime): SciPy callback streams and outcomes plus a two-precision mpmath mathematical root; the test inputs and expected values are generated by running the pinned sources, not copied from SciPy tables | — |
| `tsci_optimize::finite_diff` | `approx_fprime`, `approx_derivative` (two-point, three-point, complex-step and bounds), and `check_grad` | SciPy v1.16.3 `scipy/optimize/_optimize.py` (`approx_fprime`, `check_grad`) and `scipy/optimize/_numdiff.py` (`approx_derivative`, `_compute_absolute_step`, `_adjust_scheme_to_bounds`) at `b9105ccc2237f57acb1060202cd77f6dd264fb34` | Port: independent Rust implementation following SciPy's step, bounds and call-order semantics; `src/finite_diff/derivative.rs` names the source and commit | `LICENSE-BSD-3-Clause-scipy` |
| `tsci-optimize` | Finite-difference reference data (`tests/data/finite_diff/*`) | SciPy v1.16.3 `scipy/optimize/_optimize.py` and `_numdiff.py` at `b9105ccc2237f57acb1060202cd77f6dd264fb34` | Generated (runtime) by `scripts/gen_approx_derivative_reference.py` with NumPy 2.3.5; values, options, evaluation order and evaluation counts are recorded | — |

Optim.jl and LineSearches.jl were read as references only; nothing is
ported from them (header of `src/lbfgs/mod.rs`), so they have no row.

### `tsci-interpolate` (`crates/tsci-interpolate`)

| Component | Role | Design/code provenance | Relationship | License file |
| --- | --- | --- | --- | --- |
| `tsci_interpolate::aaa` | AAA rational approximation (`Aaa`) | SciPy `scipy/interpolate/_bary_rational.py`, class `AAA` (`__init__`, `_input_validation`, `_compute_weights`, `clean_up`); SciPy's version follows the [Chebfun](https://www.chebfun.org/) implementation | Port: every step in `src/aaa/mod.rs` carries the line of `_compute_weights` it translates | `LICENSE-BSD-3-Clause-scipy`, `LICENSE-BSD-3-Clause-chebfun` (the license header of SciPy's `_bary_rational.py`, verbatim, as the file states) |
| `tsci_interpolate::barycentric` | Barycentric evaluation, `poles`, `residues`, `roots` | SciPy `scipy/interpolate/_bary_rational.py`, class `_BarycentricRational` | Port (`src/barycentric.rs`); same license files as above | `LICENSE-BSD-3-Clause-scipy`, `LICENSE-BSD-3-Clause-chebfun` |
| `tsci_interpolate::floater_hormann`, `src/interpolation.rs` | Floater–Hormann interpolation and input filtering | SciPy `scipy/interpolate/_bary_rational.py`, class `FloaterHormannInterpolator`; the weights use the Floater–Hormann blending identity | Derived (license): SciPy API and sample conventions. The log-scale and complex products are implemented from the formula | `LICENSE-BSD-3-Clause-scipy` |
| `tsci_interpolate::polynomial` | Barycentric polynomial interpolation and derivatives | SciPy `scipy/interpolate/_polyint.py`, class `BarycentricInterpolator` and `barycentric_interpolate`; Berrut and Trefethen | Derived (license): SciPy conventions with independently implemented weights and differentiation | `LICENSE-BSD-3-Clause-scipy` |
| `src/extrapolation.rs`, `src/polynomial/precision.rs` | Exterior evaluation and compensated Newton interpolation | Newton divided differences, Floater–Hormann's blending identity, and Higham's barycentric stability analysis | Original: implementations from the formulas | — |
| `src/polynomial/precision.rs` | Double-double arithmetic | [xprec](https://github.com/tuwien-cms/xprec-rs), `Df64` | Backend: compensated arithmetic via the workspace dependency | — |
| `tsci_interpolate::piecewise` | `PPoly`, cubic Hermite, PCHIP, Akima and modified Akima | SciPy `scipy/interpolate/_interpolate.py`, `_ppoly.pyx`, and `_cubic.py`; Fritsch–Butland and Akima | Compatible: follows the SciPy shape and interval conventions. Coefficients and evaluation are implemented from their mathematical formulas | — |
| `tsci_interpolate::regular_grid` | Rectilinear-grid nearest, linear and degree-one spline interpolation | SciPy `scipy/interpolate/_rgi.py` and `_rgi_cython.pyx` | Compatible: implemented from the tensor-product interpolation formula | — |
| `tsci_interpolate::linalg` | Dense linear algebra (GEMM, SVD, QZ-based generalized eigenvalue solver) | colmat | Backend: nothing is hand-written in this crate | — |
| `tsci-interpolate` | Reference data (`tests/data/aaa`) | SciPy 1.16.3 (numpy 2.3.5), run by `scripts/gen_interpolate_aaa_reference.py` | Generated (runtime): recorded `scipy.interpolate.AAA` runs | — |
| `tsci-interpolate` | Reference data (`tests/data/barycentric` and `tests/data/regular_grid`) | SciPy 1.16.3 and mpmath 1.3.0, run by `scripts/gen_interpolate_barycentric_reference.py` and `scripts/gen_interpolate_regular_grid_reference.py` | Generated (runtime): SciPy values and independent high-precision references | — |
| `tsci-interpolate` | Reference data (`tests/data/piecewise`) | SciPy 1.16.3, run by `scripts/gen_interpolate_piecewise_reference.py` | Generated (runtime): SciPy coefficients, values, derivatives, integrals, and roots. Tests separately check analytic roots | — |

### `tsci-specials` (`crates/tsci-specials`)

The `f64` kernels in `src/xsf/` are ported from SciPy's
[xsf](https://github.com/scipy/xsf) at commit
`31177fd9a458539cf05c04d215341245d0245e53` (so stated in `src/xsf/mod.rs`);
each file names the xsf header it is ported from. The lineage below is
what the license files in the crate state about themselves and what the
module headers say. Algorithm origins verified for these families are listed
below; remaining routine-level origins are not yet mapped (see below the table).

Each license file lists the source files it applies to, as the file itself says.

| Component | Role | Design/code provenance | Relationship | License file and the files it applies to |
| --- | --- | --- | --- | --- |
| `tsci-specials` `f64` kernels (`src/xsf/*.rs`) | Special functions, ported from SciPy's xsf | [xsf](https://github.com/scipy/xsf) (SciPy developers) | Port: close translations (`src/xsf/mod.rs`). The Carlson code (`include/xsf/ellint_carlson/`) has no license header of its own in xsf and is covered by xsf's license | `LICENSE-BSD-3-Clause-xsf` (copyright SciPy 2024). The file states no scope; the scope is that of `src/xsf/mod.rs` (all of `src/xsf/`), which `carlson.rs` and `faddeeva.rs` also cite |
| `tsci-specials` Legendre and spherical APIs | `legendre_p_all`, `assoc_legendre_p_all`, `sph_legendre_p_all`, `sph_harm_y`, `sph_harm_y_all`, `assoc_laguerre` | SciPy v1.16.3 `scipy/special/_multiufuncs.py` and `_gufuncs.cpp` at `b9105ccc2237f57acb1060202cd77f6dd264fb34`; xsf `legendre.h` and `sph_harm.h` at `scipy/xsf@33768a09` | Port: recurrence and derivative conventions in `src/legendre_derivatives.rs`; the pre-existing scalar value entrypoints remain in `src/xsf/legendre.rs` | `LICENSE-BSD-3-Clause-scipy` and `LICENSE-BSD-3-Clause-xsf`, scoped to `src/legendre_derivatives.rs` |
| `tsci-specials` `f64` kernels | | Cephes Math Library (S. L. Moshier) as carried in xsf `include/xsf/cephes/*` | Derived (license), via xsf | `LICENSE-BSD-3-Clause-cephes`: states `Files: include/xsf/cephes/*` (xsf's directory, not only Moshier's code). Rust files whose headers name a `cephes/` header: `beta.rs`, `ellip.rs` (`ellpk.h`), `erfinv.rs`, `expn.rs`, `fresnl.rs`, `gamma.rs`, `hyp2f1.rs`, `i0.rs`, `i1.rs`, `incomplete_gamma.rs`, `incomplete_gamma_coefficients.rs`, `j0.rs`, `j1.rs`, `k0.rs`, `k1.rs`, `kn.rs`, `lanczos.rs`, `ndtr.rs`, `ndtri.rs`, `owens_t.rs`, `poch.rs`, `polevl.rs`, `psi.rs`, `shichi.rs`, `sici.rs`, `sindg.rs`, `spence.rs`, `tandg.rs`, `unity.rs`, `yn.rs`, `zeta.rs`, `zetac.rs`. `lanczos.rs` (Maddock, from Boost) and `owens_t.rs` (Sobotta) are not Moshier's code; their own headers say so. `i0.rs`, `i1.rs`, `k0.rs`, `k1.rs` and `spence.rs` name the replaced Cephes kernels but implement independent DLMF-derived approximations; `j0.rs` and `j1.rs` retain selected Cephes code while replacing kernels on stated intervals |
| `tsci-specials` `f64` kernels | | Zhang and Jin, *Computation of Special Functions* (Wiley, 1996), Fortran code, through xsf's `specfun.h` and `legendre.h` | Derived (license), via xsf (C++ translation by SciPy) | `LICENSE-NOTICE-zhang-jin-specfun`: `src/xsf/specfun.rs` (`chgm`, `cgama`, `gamma2`, `psi_spec`, `lpmv`, `lpmv0`) and the routines `lqn`, `lqmn` of `src/xsf/legendre.rs` (after LQNA, LQMNA) |
| `tsci-specials` `f64` kernels | | Steven G. Johnson's [Faddeeva package](http://ab-initio.mit.edu/Faddeeva) (MIT) as adapted in xsf `include/xsf/faddeeva.h` | Derived (license), via xsf | `LICENSE-MIT-faddeeva`: `src/xsf/faddeeva.rs` (as the file states) |
| `tsci-specials` `f64` kernels | | Boost (John Maddock): `lanczos.hpp` through xsf `include/xsf/cephes/lanczos.h`, and the rational approximation on [1, 2] of Boost's digamma through xsf `include/xsf/cephes/psi.h`; plus Benjamin Sobotta's Owen's T code through xsf `include/xsf/cephes/owens_t.h` | Derived (license), via xsf | `LICENSE-BSL-1.0-boost`, which names three scopes: `src/xsf/lanczos.rs`, `src/xsf/owens_t.rs`, and the rational approximation on [1, 2] in `src/xsf/psi.rs` (not the rest of that file). The headers of `lanczos.rs`, `owens_t.rs` and `psi.rs` cite it |
| `tsci-specials` `f64` kernels | | [JuliaMath/SpecialFunctions.jl](https://github.com/JuliaMath/SpecialFunctions.jl) (MIT), `trigamma`, as reproduced in xsf `include/xsf/trigamma.h` | Derived (license), via xsf | `LICENSE-MIT-julia-specialfunctions`: states no scope; the headers of `src/xsf/trigamma.rs` and `src/xsf/mod.rs` apply it to `trigamma.rs`, and `tests/xsf_regressions.rs` cites it for the trigamma reference values taken from SpecialFunctions.jl `test/gamma.jl` (at the commit named there) |
| `tsci-specials` integer-order Bessel functions (`src/xsf/{j0,j1,i0,i1,k0,k1,kn,yn}.rs`, `src/xsf/j0/kernels.rs`, `src/generic/bessel.rs`) | `J`, `Y`, `I`, and `K` functions and scaled forms | NIST DLMF, chapter 10; double-double constants from mpmath-generated tables | Original: replacement `f64` kernels, the DLMF-based large-order and zero refinements, and `Df64` algorithms are written independently from the stated formulas; the `xsf` entry points retain their interface and special-value conventions. The remaining Cephes-derived parts are listed in the Cephes row above | — |
| `tsci-specials` `Df64` phase reduction (`src/generic/reduce.rs`) | Large-argument trigonometric reduction modulo `2π`, shared by Bessel functions and `sici` | Payne and Hanek, “Radian reduction for trigonometric functions,” *SIGNUM Newsletter* 18(1), 19–24 (1983) | Original: independent implementation from the published algorithm; no code translated | — |
| `tsci-specials` `Df64` path (`src/generic/`) | Precision-adaptive algorithms, generic over `Real` | NIST DLMF formulas; constants from double-double tables generated with mpmath | Original: written independently from the formulas, no code translated (`src/generic/mod.rs`) | — |
| `tsci-specials` | Real-order modified Bessel ratios (`src/bessel_ratio.rs`) | Gautschi and Slavik (1978), *Math. Comp.* 32(143), 865–875; SciPy/xsf `iv_ratio.h` at `31177fd9a458539cf05c04d215341245d0245e53` | Original backward Perron evaluation and algebraic divided differences; domains checked against xsf | `LICENSE-BSD-3-Clause-xsf`; no Cephes/qd arithmetic is translated |
| `tsci-specials` | Bessel-ratio regression inputs | SciPy `special/tests/test_iv_ratio.py` at `b9105ccc2237f57acb1060202cd77f6dd264fb34`; scipy/xsref at `c5fde949accb98bcad515b19af1cd64bed8cb19d` | Port / Derived (license): canonical regression and xsref inputs, with independently generated mathematical references; SciPy parity is checked separately | `LICENSE-BSD-3-Clause-scipy`, `LICENSE-BSD-3-Clause-xsref` |
| `tsci-specials` | Bessel-ratio mathematical fixtures | mpmath 1.3.0 via `scripts/gen_bessel_ratio_reference.py` | Generated at runtime: Bessel definitions, positive Gauss fraction and Riccati asymptotics; two precisions ≥256/640 bits with guard bits for exact sparse inputs | — |
| `tsci-specials` exponential-integral kernels | `exp1`, `scaled_exp1`, `expi`, `expn`, `sici`, `shichi`, `exprel` | SciPy xsf at `31177fd9a458539cf05c04d215341245d0245e53`; Cephes `expn.h`, `sici.h`, `shichi.h`; Zhang and Jin for xsf's `expi` translation | Port with DLMF-derived polynomial replacements and refinements (`src/xsf/expint.rs`, `expn.rs`, `sici.rs`, `shichi.rs`, `log_exp.rs`); generated approximations are independently derived as described in their module headers | `LICENSE-BSD-3-Clause-xsf`, `LICENSE-BSD-3-Clause-cephes`, `LICENSE-NOTICE-zhang-jin-specfun` |
| `tsci-specials` hypergeometric kernels (`hyp2f1`, `hyp1f1`, `hyperu`) | Gauss `2F1`, Kummer `M`, Tricomi `U` | SciPy xsf at `31177fd9a458539cf05c04d215341245d0245e53`: `cephes/hyp2f1.h` (`src/xsf/hyp2f1.rs`), `cpu/hyperu.h` (`src/xsf/hyperu.rs`), and the `specfun.h` routines `chgm`, `chgu`, `chgubi`, `chguit`, `chgul`, `chgus`, `hypu`, `gamma2`, `psi_spec` (`src/xsf/specfun.rs`, Zhang and Jin through xsf); xsf's real-argument wrappers | Port (`f64`): close translations with provenance headers; xsf's `sf_error` calls become NaN and `±∞`, unbounded loops are capped (`docs/upstream-issues.md`). `src/xsf/hyp_f64.rs` is original: it routes the regions where xsf is wrong or non-finite to the independent algorithms. `Df64` and the routed `f64` regions: `src/generic/{hyp2f1,hyp1f1,hyperu}.rs` are written independently from DLMF chapters 13 and 15 (and 18.9.1 for the Laguerre recurrence), without translating xsf code or using its thresholds | `LICENSE-BSD-3-Clause-xsf`, `LICENSE-BSD-3-Clause-cephes`, `LICENSE-NOTICE-zhang-jin-specfun` (no new license text: every ported file is covered by these) |
| `tsci_specials::spence` | Real dilogarithm `Li₂(1 - x)` | NIST DLMF 25.12; xsf `include/xsf/cephes/spence.h` at `31177fd9a458539cf05c04d215341245d0245e53` for the replaced kernel and conventions | Original: `f64` and `Df64` implementations independently follow DLMF; no code translated from Cephes | `LICENSE-BSD-3-Clause-cephes` for the cited replacement lineage |
| `tsci_specials::lambertw` | Real branches `W₀` and `W₋₁` | SciPy xsf `lambertw.h` at `31177fd9a458539cf05c04d215341245d0245e53`; Fukushima (2020); Corless et al. (1996) | Port: `f64` real kernel starts from xsf/Fukushima and the real specialization of xsf's complex path; `Df64` is original and follows DLMF 4.13 and Corless et al. | `LICENSE-BSD-3-Clause-xsf` |
| `tsci-specials` two-word arithmetic (`src/xsf/two_word.rs`) | Error-free transforms used by binary64 kernels | D. E. Knuth, *The Art of Computer Programming*, Vol. 2 (TwoSum); T. J. Dekker, “A floating-point technique for extending the available precision,” *Numer. Math.* 18(3), 224–242 (1971), [doi:10.1007/BF01397083](https://doi.org/10.1007/BF01397083) | Original: direct implementations of the published transformations; no code translated | — |
| `tsci-specials` (re-exports) | `fermi_dirac`, `bose_einstein`, `clausen`, `debye`, `coulomb`, `whittaker`, `marcum_q`, `dawson`, `fresnel`, `voigt`, `parabolic_cylinder` | [`few_special_functions`](https://crates.io/crates/few_special_functions) 0.2.1 (MIT per crates.io; repository [MartinMikkelsen/few_special_functions](https://github.com/MartinMikkelsen/few_special_functions)) | Backend (re-exported, pinned exactly in the root `Cargo.toml`); its own provenance is not mapped here (its README states a lineage of FewSpecialFunctions.jl and M. R. Zaghloul's code, not verified here) | — |
| `tsci-specials` | Double-double scalar `Df64` (feature `xprec`) | [`xprec`](https://crates.io/crates/xprec) 0.2.3 (MIT per crates.io; repository [tuwien-cms/xprec-rs](https://github.com/tuwien-cms/xprec-rs)) | Backend (optional dependency) | — |
| `tsci-specials` | Reference data (`tests/data/xsref/*`) | [xsref](https://github.com/scipy/xsref) (SciPy), the reference tables of xsf's own test suite, imported by `scripts/import_xsref.py` | Derived (license): the tables are xsref's data, converted to CSV, with an mpmath double-double value added | `LICENSE-BSD-3-Clause-xsref` (copyright SciPy 2025): states no scope; `scripts/import_xsref.py` names xsref as BSD-3-Clause and writes `tests/data/xsref/*`. The additional incomplete-beta scope is listed below |
| `tsci-specials` incomplete beta | Boundary conventions and regression inputs | SciPy `scipy/special/boost_special_functions.h` (`ibeta`, `ibetac`, `ibeta_inv`, `ibetac_inv`) and `scipy/special/tests/test_basic.py` (`TestBetaInc`), at the pinned 1.16.3 revision | Derived (license): boundary conventions in `src/generic/incomplete_beta.rs` and regression cases in `tests/xsf_incomplete_beta.rs`; numerical algorithms independently implement DLMF 8.17.1, 8.17.7 and 8.17.22 in both scalar types | `LICENSE-BSD-3-Clause-scipy` |
| `tsci-specials` incomplete beta | Transformed reference inputs (`tests/data/incomplete_beta_xsref_inputs.csv`) | [xsref](https://github.com/scipy/xsref) at `c5fde949accb98bcad515b19af1cd64bed8cb19d`, `src/xsref/tables/scipy_special_tests/{bdtr,fdtr}/In_*.parquet` | Derived (license): `scripts/import_incomplete_beta_inputs.py` filters all applicable finite inputs, transforms them to beta arguments and rounds to binary64; the input CSV is independently evaluated by `scripts/gen_incomplete_beta_reference.py` | `LICENSE-BSD-3-Clause-xsref`, explicitly scoped to the CSV and importer |
| `tsci-specials` chi-square functions | Gamma reductions and boundary conventions | xsf `include/xsf/stats.h` and `include/xsf/cephes/chdtr.h` (`chdtr`, `chdtrc`, `chdtri`) at `31177fd9a458539cf05c04d215341245d0245e53` | Derived (license): public reductions/conventions in `src/chi_square.rs`; exceptional range formulas independently implement DLMF 8.7.3 and the small-shape E1 limit, using the existing scalar gamma kernels | `LICENSE-BSD-3-Clause-xsf`, `LICENSE-BSD-3-Clause-cephes` |
| `tsci-specials::roots_*` | Fifteen Gauss quadrature node and weight constructors, including `mu`; SciPy's 15 public `roots_*` functions and the shared `_gen_roots_and_weights` and `_roots_hermite_asy` helpers | SciPy v1.16.3 `scipy/special/_orthogonal.py` at `b9105ccc2237f57acb1060202cd77f6dd264fb34`; `colmat` supplies the symmetric tridiagonal EVD, and the Hermite large-order path follows SciPy's Tricomi/Gatteschi initial guesses and Townsend–Trogdon–Olver asymptotics | Port: `src/gauss_roots.rs` records the source revision for the recurrence, Newton polishing, derivative weights and Hermite asymptotics. The six Chebyshev constructors independently use [DLMF 3.5.23–24](https://dlmf.nist.gov/3.5#E23) and interval transformations. Implementation is `f64` only | `LICENSE-BSD-3-Clause-scipy` (`src/gauss_roots.rs`) |
| `tsci-specials` chi-square tests | Regression cases and imported inputs | SciPy `scipy/special/tests/test_basic.py` at `b9105ccc2237f57acb1060202cd77f6dd264fb34`; xsref chi-square binary64 tables at `c5fde949accb98bcad515b19af1cd64bed8cb19d` | Derived (license): `tests/chi_square.rs`; `tests/data/chi_square_xsref_inputs.csv` via `scripts/import_chi_square_inputs.py`. Mathematical references are independently computed by `scripts/gen_chi_square_reference.py` | `LICENSE-BSD-3-Clause-scipy`, `LICENSE-BSD-3-Clause-xsref`, explicitly scoped to the covered files |
| `tsci-specials` | Poisson wrappers (`src/poisson.rs`) | scipy/xsf `include/xsf/cephes/pdtr.h` at `31177fd9a458539cf05c04d215341245d0245e53` | Derived (license): domains and reductions, with an independent large-count recurrence (DLMF 8.8.6) | `LICENSE-BSD-3-Clause-xsf`, `LICENSE-BSD-3-Clause-cephes`; Moshier 1984, 1987, 1995 and SciPy developers 2024 |
| `tsci-specials` | Poisson regression tests | SciPy `special/tests/test_basic.py` at `b9105ccc2237f57acb1060202cd77f6dd264fb34` | Port: zero-mean, complement and canonical integer inverse regressions; Rust requires an explicit integer count | `LICENSE-BSD-3-Clause-scipy` |
| `tsci-specials` | Poisson upstream fixtures | scipy/xsref `tables/scipy_special_tests/{pdtr,pdtrc,pdtri}` at `c5fde949accb98bcad515b19af1cd64bed8cb19d` | Derived (license): all 69 inputs, values and GCC/Darwin bounds via `scripts/import_poisson_inputs.py` | `LICENSE-BSD-3-Clause-xsref` |
| `tsci-specials` | Poisson mathematical fixtures | mpmath 1.3.0 via `scripts/gen_poisson_reference.py` | Generated (runtime): independent defining integrals/saddle-density expansion, inverse refinement and positive-sum self-checks; no runtime SciPy dependency | Two precisions at least 256/640 bits; extra bits reconstruct sparse inputs before inverse evaluation; SciPy 1.16.3 parity stored separately |
| `tsci-specials` f64 convenience functions (`src/convenience.rs`) | `logsumexp`, `softmax`, `log_softmax`, `softplus`, `comb`, `perm`, factorial family, convex-analysis scalar functions, and `diric` | SciPy v1.16.3 at `b9105ccc2237f57acb1060202cd77f6dd264fb34`, `special/_logsumexp.py`, `special/_basic.py`, `special/_comb.pyx`, and `special/_convex_analysis.pxd` | Port of the scalar and slice semantics; reference-tested against SciPy parity and two-precision mpmath values | `LICENSE-BSD-3-Clause-scipy` |
| `tsci-specials::powm1` (`src/powm1.rs`) | Real `powm1` and its domain conventions | Boost.Math `boost/math/special_functions/powm1.hpp`, through SciPy v1.16.3 `special/boost_special_functions.h` at `b9105ccc2237f57acb1060202cd77f6dd264fb34` | Derived (license): stable real `powm1` and wrapper special cases | `LICENSE-BSL-1.0-boost` |
| `tsci-specials` convenience reference tests and data | SciPy `special/_logsumexp.py`, `special/_basic.py`, `special/_comb.pyx`, `special/_convex_analysis.pxd`, and `special/boost_special_functions.h` at `b9105ccc2237f57acb1060202cd77f6dd264fb34` | Derived (license): `tests/convenience.rs` and SciPy parity values in `tests/data/convenience.csv`; mathematical values are independently generated with two-precision mpmath 1.3.0 by `scripts/gen_specials_convenience_reference.py` | `LICENSE-BSD-3-Clause-scipy`; Boost-derived `powm1` uses `LICENSE-BSL-1.0-boost` |

| `tsci_specials::polygamma` (`n >= 2`) | Higher derivatives of the digamma function | NIST DLMF §§5.15.1, 5.15.6 and 25.11; SciPy `scipy/special/_basic.py` at `b9105ccc2237f57acb1060202cd77f6dd264fb34` for API/order conventions | Original: log-domain Hurwitz-zeta evaluation and shifted negative-argument identity are independently implemented; SciPy source is not translated | `LICENSE-BSD-3-Clause-scipy` for the derived API conventions |
| `tsci_specials::multigammaln` | Logarithm of the multivariate gamma function | SciPy `scipy/special/_spfun_stats.py` at `b9105ccc2237f57acb1060202cd77f6dd264fb34`; R. J. Muirhead, *Aspects of Multivariate Statistical Theory* | Derived (license): domain and API behavior follow the source; implementation independently evaluates the product formula | `LICENSE-NOTICE-enthought-multigammaln` |
| `tsci_specials::{bernoulli, euler}` | Bernoulli and Euler number sequences | NIST DLMF §24.2; SciPy `scipy/special/_basic.py` at `b9105ccc2237f57acb1060202cd77f6dd264fb34` for sequence length and `B₁ = -1/2` convention | Original: Bernoulli zeta formula and Euler Dirichlet-beta formula; no Zhang and Jin `specfun` code is used | `LICENSE-BSD-3-Clause-scipy` for derived API conventions |
| `tsci_specials::wrightomega` (real argument) | Real Wright omega function | SciPy `scipy/special/wright.cc`, `wrightomega_real`, at `b9105ccc2237f57acb1060202cd77f6dd264fb34`; P. Lawrence, R. M. Corless and D. J. Jeffrey, Algorithm 917 | Port: real Fritsch–Shafer–Crowley iteration; complex path is not included | `LICENSE-NOTICE-lawrence-wrightomega` |
| `tsci-specials` | Reference data (`tests/data/*.csv`) | SciPy 1.16.3 and mpmath 1.3.0 (numpy 2.3.5), run by `scripts/gen_specials_reference.py` and the other `scripts/gen_*` | Generated (runtime) | — |
| `tsci-specials` Legendre and spherical reference data (`tests/data/legendre_spherical.csv`) | Values and derivatives through second order; SciPy all/single outputs stored separately | `scripts/gen_legendre_spherical_reference.py`, SciPy 1.16.3 and mpmath 1.3.0 (numpy 2.3.5) | Generated (runtime); mpmath computations must agree at 128 and 256 bits; the script checks SciPy `_all` against each single-index result | — |
| `tsci-specials` Gauss quadrature references (`tests/data/gauss_roots.csv`) | Nodes, weights, moments and `mu` for all 15 public root families | `scripts/gen_gauss_roots_reference.py`: mpmath 1.3.0 at 256 and 640 bits, checked to `2^-150`, and SciPy 1.16.3 parity stored separately | Generated (runtime); includes orders 1–10 for each family, alternate valid parameters, and Hermite orders 150, 151 and 257 | — |

**Not yet mapped (`tsci-specials`).** The per-function algorithm origins (which
paper or book each Cephes, specfun, xsf or `few_special_functions` routine
implements) are not listed: they need a pass over the ported sources, and a
guess would be a claim we did not verify. Until a family is mapped, treat
its row in "Algorithm origins" as **not yet mapped**. Families to be mapped, as
`src/xsf/` and `src/generic/` have them: gamma family (`gamma`, `beta`, `poch`,
`lgam1p`, `psi`, `trigamma`, `digammainv`, `zeta`, `zetac`, `gen_harmonic`,
`stirling2`, `binom`), elliptic integrals and Carlson forms, error-function
family and the Faddeeva-based functions, `owens_t`, orthogonal-polynomial
evaluation functions and `hyp2f1`, Legendre functions and `specfun`, elementary helpers (`log`,
`log_exp`, `sindg`, `tandg`), and the families re-exported from
`few_special_functions`.

## Algorithm origins

Library provenance above is distinct from the scientific origin of the
algorithms themselves. This list is best-effort; corrections and additions
are welcome. The original DOIs were checked against Crossref on 2026-11-29.

| Algorithm | Component(s) | Original references |
| --- | --- | --- |
| Moré–Thuente strong-Wolfe line search | `tsci_optimize::linesearch` | J. J. Moré, D. J. Thuente, “Line search algorithms with guaranteed sufficient decrease,” *ACM Trans. Math. Softw.* 20(3), 286–307 (1994), [doi:10.1145/192115.192132](https://doi.org/10.1145/192115.192132) |
| Levenberg–Marquardt least squares | `tsci_optimize::least_squares` | J. J. Moré, “The Levenberg–Marquardt algorithm: implementation and theory,” in *Numerical Analysis*, Lecture Notes in Mathematics 630, 105–116 (1978), [doi:10.1007/BFb0067700](https://doi.org/10.1007/BFb0067700); MINPACK-1 and SciPy v1.16.3 implementation lineage is recorded in the component table above |
| Powell hybrid dogleg method for nonlinear equations | `tsci_optimize::root` (`fsolve`, `root(method="hybr")`) | M. J. D. Powell, “A hybrid method for nonlinear equations,” in *Numerical Methods for Nonlinear Algebraic Equations*, P. Rabinowitz (ed.), Gordon and Breach, 87–114 (1970); MINPACK-1 and SciPy v1.16.3 implementation lineage is recorded in the component table above |
| Zoom strong-Wolfe line search (bracketing, then `_zoom` with cubic and quadratic interpolation and bisection) | `tsci_optimize::linesearch::zoom`, `tsci_optimize::linesearch::scalar_search_wolfe2` | As cited by SciPy's docstrings (SciPy's citation, not checked by us against the book): Wright and Nocedal, *Numerical Optimization*, 1999, pp. 59–61 (`scalar_search_wolfe2`); `_zoom`: Algorithm 3.6, p. 61. The numbers are not translated to another edition |
| L-BFGS two-loop recursion | `tsci_optimize::lbfgs` | J. Nocedal, “Updating quasi-Newton matrices with limited storage,” *Math. Comp.* 35(151), 773–782 (1980), [doi:10.1090/S0025-5718-1980-0572855-7](https://doi.org/10.1090/S0025-5718-1980-0572855-7); D. C. Liu, J. Nocedal, “On the limited memory BFGS method for large scale optimization,” *Math. Programming* 45, 503–528 (1989), [doi:10.1007/BF01589116](https://doi.org/10.1007/BF01589116); J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., Springer (2006), ch. 7, [doi:10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5) |
| L-BFGS-B (the code whose driver semantics are followed) | `tsci_optimize::{lbfgs,lbfgsb}` | R. H. Byrd, P. Lu, J. Nocedal, C. Zhu, “A limited memory algorithm for bound constrained optimization,” *SIAM J. Sci. Comput.* 16(5), 1190–1208 (1995), [doi:10.1137/0916069](https://doi.org/10.1137/0916069); C. Zhu, R. H. Byrd, P. Lu, J. Nocedal, “Algorithm 778: L-BFGS-B,” *ACM Trans. Math. Softw.* 23(4), 550–560 (1997), [doi:10.1145/279232.279236](https://doi.org/10.1145/279232.279236); J. L. Morales, J. Nocedal, “Remark on Algorithm 778: L-BFGS-B,” *ACM Trans. Math. Softw.* 38(1), 1–4 (2011), [doi:10.1145/2049662.2049669](https://doi.org/10.1145/2049662.2049669) |
| BFGS inverse-Hessian update | `tsci_optimize::bfgs` | Textbook formula (the crate cites no single paper for it); see Nocedal and Wright above |
| AAA rational approximation | `tsci_interpolate::aaa` | Y. Nakatsukasa, O. Sète, L. N. Trefethen, “The AAA algorithm for rational approximation,” *SIAM J. Sci. Comput.* 40(3), A1494–A1522 (2018), [doi:10.1137/16M1106122](https://doi.org/10.1137/16M1106122) |
| Floater–Hormann rational interpolation | `tsci_interpolate::floater_hormann`, `src/extrapolation.rs` | M. S. Floater and K. Hormann, “Barycentric rational interpolation with no poles and high rates of approximation,” *Numer. Math.* 107, 315–331 (2007), [doi:10.1007/s00211-007-0093-y](https://doi.org/10.1007/s00211-007-0093-y) |
| Barycentric Lagrange interpolation | `tsci_interpolate::polynomial` | J.-P. Berrut and L. N. Trefethen, “Barycentric Lagrange Interpolation,” *SIAM Rev.* 46(3), 501–517 (2004), [doi:10.1137/S0036144502417715](https://doi.org/10.1137/S0036144502417715). For numerical stability analysis, N. J. Higham, *IMA J. Numer. Anal.* 24(4), 547–556 (2004), [doi:10.1093/imanum/24.4.547](https://doi.org/10.1093/imanum/24.4.547) |
| Monotone cubic interpolation | `tsci_interpolate::piecewise::pchip` | F. N. Fritsch and J. Butland, “A Method for Constructing Local Monotone Piecewise Cubic Interpolants,” *SIAM J. Sci. Stat. Comput.* 5(2), 300–304 (1984), [doi:10.1137/0905021](https://doi.org/10.1137/0905021). For monotonicity conditions, F. N. Fritsch and R. E. Carlson, *SIAM J. Numer. Anal.* 17(2), 238–246 (1980), [doi:10.1137/0717021](https://doi.org/10.1137/0717021) |
| Akima local cubic interpolation | `tsci_interpolate::piecewise::akima` | H. Akima, “A New Method of Interpolation and Smooth Curve Fitting Based on Local Procedures,” *J. ACM* 17(4), 589–602 (1970), [doi:10.1145/321607.321609](https://doi.org/10.1145/321607.321609) |
| Lineage of the `specfun` routines and of `lqn`, `lqmn` (the Fortran code behind xsf's `specfun.h`; backed by `LICENSE-NOTICE-zhang-jin-specfun`) | `tsci-specials` | S. Zhang, J. Jin, *Computation of Special Functions*, Wiley (1996) (no DOI) |
| Real-order modified Bessel ratios (backward Perron fraction and divided differences) | `tsci_specials::iv_ratio`, `tsci_specials::iv_ratio_c` | W. Gautschi and A. Slavik, “On the computation of modified Bessel function ratios,” *Math. Comp.* 32(143), 865–875 (1978) |
| Integer-order Bessel functions | `tsci_specials::{j0, j1, y0, y1, i0, i0e, i1, i1e, k0, k0e, k1, k1e, kn, yn}` | NIST Digital Library of Mathematical Functions, Chapter 10, especially §§10.2, 10.5–10.6, 10.17–10.21, 10.32 and 10.41, [dlmf.nist.gov/10](https://dlmf.nist.gov/10) |
| Payne–Hanek argument reduction | `tsci_specials::generic::reduce` (shared by integer-order Bessel functions and `sici`) | Payne and Hanek, “Radian reduction for trigonometric functions,” *SIGNUM Newsletter* 18(1), 19–24 (1983) |
| Exponential and trigonometric integrals | `tsci_specials::{exp1, scaled_exp1, expi, expn, sici, shichi}` | NIST DLMF, Chapters 6 and 8, especially §§6.2, 6.6, 6.9, 6.12–6.13 and 8.19–8.20, [dlmf.nist.gov/6](https://dlmf.nist.gov/6), [dlmf.nist.gov/8](https://dlmf.nist.gov/8) |
| Spence's function | `tsci_specials::spence` | NIST Digital Library of Mathematical Functions, §25.12, [dlmf.nist.gov/25.12](https://dlmf.nist.gov/25.12) |
| Gauss, Kummer and Tricomi hypergeometric functions | `tsci_specials::{hyp2f1, hyp1f1, hyperu}` (`src/generic/{hyp2f1,hyp1f1,hyperu}.rs`) | NIST Digital Library of Mathematical Functions: Chapter 15 (§§15.2, 15.4, 15.5.11, 15.5.18, 15.8, 15.10 including the Wronskian 15.10.3), Chapter 13 (§§13.2 including the Wronskian 13.2.34, 13.3.1–13.3.7, 13.3.15, 13.7), §18.9.1, [dlmf.nist.gov/15](https://dlmf.nist.gov/15), [dlmf.nist.gov/13](https://dlmf.nist.gov/13); Miller's backward recurrence and the minimal solutions of three-term recurrences: W. Gautschi, “Computational aspects of three-term recurrence relations,” *SIAM Review* 9(1), 24–82 (1967), [doi:10.1137/1009002](https://doi.org/10.1137/1009002); design reference only (no code taken): the phase order of `hyp1f1`'s recurrence for a negative `a` follows J. Maddock's Boost.Math 1.92 `hypergeometric_1F1_backwards_recursion_on_b_for_negative_a` (`detail/hypergeometric_1F1_recurrence.hpp`); the reference values are mpmath's |
| Real Lambert W branches | `tsci_specials::lambertw` | R. M. Corless, G. H. Gonnet, D. E. G. Hare, D. J. Jeffrey, and D. E. Knuth, “On the Lambert W function,” *Adv. Comput. Math.* 5, 329–359 (1996), [doi:10.1007/BF02124750](https://doi.org/10.1007/BF02124750); T. Fukushima, “Precise and fast computation of Lambert W function by piecewise minimax rational function approximation with variable transformation” (2020) |
| Polygamma and Hurwitz zeta identities | `tsci_specials::polygamma` | NIST Digital Library of Mathematical Functions, §§5.15 and 25.11, [dlmf.nist.gov/5.15](https://dlmf.nist.gov/5.15), [dlmf.nist.gov/25.11](https://dlmf.nist.gov/25.11) |
| Bernoulli and Euler numbers | `tsci_specials::{bernoulli, euler}` | NIST Digital Library of Mathematical Functions, §24.2, [dlmf.nist.gov/24.2](https://dlmf.nist.gov/24.2) |
| Multivariate gamma | `tsci_specials::multigammaln` | R. J. Muirhead, *Aspects of Multivariate Statistical Theory*, Wiley Series in Probability and Mathematical Statistics (1982) |
| Wright omega / Fritsch–Shafer–Crowley iteration | `tsci_specials::wrightomega` | P. Lawrence, R. M. Corless, D. J. Jeffrey, “Algorithm 917: Complex double-precision evaluation of the Wright ω function,” *ACM Trans. Math. Softw.* 38(3), Article 20 (2012), [doi:10.1145/2168773.2168779](https://doi.org/10.1145/2168773.2168779) |
| Error-free two-word transformations | `tsci-specials` binary64 kernels | D. E. Knuth, *The Art of Computer Programming*, Vol. 2 (TwoSum); T. J. Dekker, “A floating-point technique for extending the available precision,” *Numer. Math.* 18(3), 224–242 (1971), [doi:10.1007/BF01397083](https://doi.org/10.1007/BF01397083) |
| Gauss quadrature from orthogonal-polynomial recurrences; large-order Hermite asymptotics | `tsci_specials::roots_*` | G. H. Golub and J. H. Welsch, “Calculation of Gauss Quadrature Rules,” *Math. Comp.* 23(106), 221–230 (1969), [doi:10.1090/S0025-5718-69-99647-1](https://doi.org/10.1090/S0025-5718-69-99647-1); A. Townsend, T. Trogdon, and S. Olver, “Fast computation of Gauss quadrature nodes and weights on the whole real line,” *IMA J. Numer. Anal.* 36(1), 337–358 (2016), [doi:10.1093/imanum/drv002](https://doi.org/10.1093/imanum/drv002) |
| Per-function algorithms of every other `tsci-specials` family (gamma family, elliptic integrals, Carlson forms, error functions, `owens_t`, `stirling2`, `trigamma`, orthogonal-polynomial evaluation functions, `hyp2f1`, Legendre, elementary helpers, `few_special_functions` families) | `tsci-specials` | **Not yet mapped** |
