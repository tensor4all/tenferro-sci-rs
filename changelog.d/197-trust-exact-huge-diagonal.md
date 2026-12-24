`tsci-optimize`: `trust-exact` no longer overflows in the Gershgorin eigenvalue bounds when a Hessian diagonal
entry is larger in magnitude than `f64::MAX / 2` and its row sum is finite. With a negative entry of that size
the run could end with `LinalgError` although the subproblem has a solution. Other inputs give the same bits as
before. SciPy 1.16.3 overflows in the same expressions.
