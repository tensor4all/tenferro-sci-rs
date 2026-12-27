### `tsci-optimize`: SciPy's own trust-region test cases (tests only)

- SciPy's Rosenbrock starts and `tol=1e-8` runs of `test_trustregion.py` for
  Newton-CG, trust-ncg, dogleg and trust-exact, replayed against SciPy 1.16.3.
- All tests of SciPy's `test_trustregion_exact.py`, with SciPy's tolerances, and
  its random subproblems compared with SciPy's steps. Solvers are unchanged.
