# Accuracy and convergence

Use each crate's rustdoc SciPy mapping table as the index to the tested
contract. The tables and the referenced test-data notes distinguish mathematical
accuracy from parity with SciPy 1.16.3; passing one does not imply the other.

- **`tsci-specials`:** per-function tolerances are stated in rustdoc. `f64`
  kernels are checked against xsf/xsref references and regressions. The
  `xprec`-gated `Df64` implementations are checked against mpmath values at
  double-double precision. Function-specific limitations, including cases
  where `f64` accuracy applies, are listed beside the mapping rows.
- **`tsci-optimize`:** recorded SciPy runs compare requested points within
  case-specific tolerances and check counts and termination exactly where
  documented. BFGS updates are also checked against mpmath results. The
  tolerance and parity classification for each recorded set are in the test
  data README files.
- **`tsci-interpolate`:** recorded SciPy fits compare support points, values,
  outcomes and evaluation results. Poles, residues and roots use their own
  tolerances; barycentric weights are defined only up to a scalar factor.
  The polynomial and Floater–Hormann fixtures also check values against
  independent references. Piecewise fixtures cover coefficients, evaluation,
  derivatives, integrals, and roots, with analytic checks for simple roots.
  Rectilinear-grid fixtures cover 1-D through 4-D, compare linear and slinear
  against SciPy and two-precision mpmath references, and check nearest midpoint
  behavior and boundary cases. `cubic` and `quintic` are solved exactly, one
  axis at a time, so they differ from SciPy's default by the error of its
  iterative solver. They are checked against mpmath within a componentwise
  backward-error bound `B` and against SciPy with `solver=spsolve` within
  `2 B`; `cubic_legacy` and `quintic_legacy` are within `B` of mpmath and
  `2 B` of SciPy. `pchip` takes real values only and is within
  `16 eps G max|y|` of mpmath, `G` being the growth of the Hermite pieces at
  the query, and within twice that of SciPy. `B` is defined in the mapping
  table (`crates/tsci-interpolate/src/lib.rs`); the cases are in
  `tests/regular_grid_spline.rs`. The mapping table and the README state the
  tolerance and flat row-major output contract.
  `ChebyshevSeries` and `ChebyshevSeriesNd` have no SciPy counterpart; they
  are checked against mpmath and NumPy within the bounds of
  `tests/data/chebyshev/README.md`.
- **`tsci-integrate`:** sample integration fixtures replay 78 SciPy 1.16.3
  cases (`1e-14` absolute + `1e-13` relative) and compare exact polynomial and
  smooth-function integrals against two-precision mpmath values within stated
  case bounds.

Do not infer a crate-wide error bound from a few examples. A non-converged fit
is not a successful fit; inspect the `AaaReport` when using the best-effort API.
