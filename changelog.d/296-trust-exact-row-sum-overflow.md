`tsci-optimize`: `trust-exact` now takes a step when every Hessian entry is finite but an absolute row sum overflows.
Every gradient counted as negligible there, so a positive definite Hessian gave a zero step and the run ended with
`BadApproximation` at the start point, and an indefinite one could end with `LinalgError`. Inputs with finite row sums give
the same bits as before. A model value that overflows still ends the run with `NonFiniteValue`. SciPy 1.16.3 returns
the zero step too.
