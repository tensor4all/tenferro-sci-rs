`tsci-optimize`: `trust-exact` now solves subproblems with a huge Hessian. When every entry is finite but an absolute
row sum overflows, every gradient counted as negligible: a positive definite Hessian gave a zero step and the run ended
with `BadApproximation` at the start point. Somewhat smaller Hessians could end with `LinalgError`, or give a step that
did not decrease the model. A Hessian with `‖H‖∞` above `2^960` and the gradient are now divided by `2^128`, so
**results can change above `2^960`**. At or below it they are bit-identical. A model value that overflows still ends the
run with `NonFiniteValue`.
