# Gauss-Kronrod reference data

Each table holds the non-positive half of the Legendre Kronrod rule (`rule =
kronrod`, `n + 1` rows from the most negative node through the center) and of
its embedded Gauss rule (`rule = gauss`, `ceil(n / 2)` rows).

- `cases.csv`: orders 1-20, 25 and 30 at 50 digits. Laurie's Jacobi-Kronrod
  matrix and the Legendre Jacobi matrix are diagonalized densely with mpmath.
- `high_order_cases.csv`: orders 31, 64, 128, 256 and 512 at 80 digits. SciPy
  1.16.3 tridiagonal eigenvalues and `roots_legendre` are only starting values;
  mpmath refines every node by Newton's method (on the characteristic
  polynomial for the Kronrod nodes, on `P_n` for the Gauss nodes).

Both are written by `scripts/gen_integrate_kronrod_reference.py` (mpmath 1.3.0,
SciPy 1.16.3 and NumPy 2.3.5 pinned in its `uv` metadata; Python 3.12.16;
generated 2026-12-13). Its `--check`, run in CI, regenerates the text and then
checks the committed values in ways that do not reuse the construction:

- the tables regenerated at 60 and 100 digits agree within `1e-40` and `1e-70`
  (measured: `2.6e-48`, `2.1e-76`);
- each Kronrod rule integrates `P_0 .. P_{3n+1}` and each Gauss rule
  `P_0 .. P_{2n-1}` within the same bounds (measured: `7.9e-50`, `6.7e-80`),
  with `P_k` from its three-term recurrence;
- the odd-indexed Kronrod nodes are the Gauss nodes, and these are zeros of
  `P_n`;
- the low-order Gauss rules agree with `scipy.special.roots_legendre`.

A rule of `2n + 1` nodes that contains the `n` Gauss nodes and is exact through
degree `3n + 1` is the Gauss-Kronrod rule, so the last three checks confirm the
tables independently of Laurie's recurrence.

`static_rules.csv` imports the half rules of the static QUADPACK tables in
SciPy 1.16.3 (`scipy/integrate/__quadpack.c`, commit
`b9105ccc2237f57acb1060202cd77f6dd264fb34`: `xgk`, `wgk` and the embedded Gauss
weights `wg` of `dqk15` .. `dqk61`) and the Kronrod rules of tensor4all-rs for
15, 31, 41, 51 and 61 points (`crates/tensor4all-tensorci/src/integration.rs`,
commit `71801837667463165ba2b75a11953414be0d9cd3`).
`scripts/gen_integrate_kronrod_static_reference.py` fetches the pinned files to
write it. Its `--check` runs offline in CI and compares every row with
`cases.csv`: nodes within `2e-16` absolute, weights within `3e-16` (QUADPACK)
and `2e-15` (tensor4all-rs) relative, the measured differences rounded up.
`--check --refetch` also compares the text with the pinned sources.

The Rust tests (`tests/kronrod_reference.rs`) state their own tolerances. The
mathematical reference is Dirk P. Laurie, "Calculation of Gauss-Kronrod
quadrature rules," *Mathematics of Computation* 66 (1997), 1133-1145.
