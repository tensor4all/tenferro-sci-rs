# Gauss-Kronrod reference data

`cases.csv` contains the non-positive half of the Legendre Kronrod rule and its
embedded Gauss rule for Gauss orders 1 through 20. Values were constructed with
Laurie's algorithm at 50 decimal digits using mpmath 1.3.0 and checked against
`scipy.special.roots_legendre` 1.16.3 for the embedded Gauss rules. The
generator is `scripts/gen_integrate_kronrod_reference.py`; run it with
`--check` to verify the committed data.

`high_order_cases.csv` contains the full non-positive Kronrod half at orders
31, 64, 128, 256, and 512. The 80-digit mpmath roots are refined from SciPy
1.16.3 tridiagonal eigenvalue seeds using the mpmath Laurie coefficients; the
weights are computed from the high-precision three-term eigenvector recurrence.
The test uses absolute node tolerance `5e-14` and relative weight tolerance
`max(2e-12, n^2 f64::EPSILON)`. Orders above 512 are currently rejected by the
public API until additional high-order reference coverage supports extending the limit.

The generator pins mpmath 1.3.0, SciPy 1.16.3 and NumPy 2.3.5 in its `uv`
metadata. `cases.csv` was generated on 2026-12-08 and the high-order fixture on
2026-12-11, both with Python 3.12.16.

`static_rules.csv` imports the half-rule nodes and weights from the static
QUADPACK tables in SciPy 1.16.3 (`scipy/integrate/__quadpack.c`, commit
`b9105ccc2237f57acb1060202cd77f6dd264fb34`) for point counts 15, 21, 31, 41,
51, and 61. It also imports tensor4all-rs' rules for 15, 31, 41, 51, and 61
points (`crates/tensor4all-tensorci/src/integration.rs`, commit
`71801837667463165ba2b75a11953414be0d9cd3`). Regenerate or check this fixture
with `python3 scripts/gen_integrate_kronrod_static_reference.py [--check]`;
that command fetches the pinned source files, while the tests use the committed
CSV and do not need network access.

The mathematical reference is Dirk P. Laurie, “Calculation of Gauss-Kronrod
quadrature rules,” *Mathematics of Computation* 66 (1997), 1133–1145.
