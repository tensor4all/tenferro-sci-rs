# tsci-optimize

Pure Rust optimization algorithms on caller-defined vectors and scalar
functions. The crate provides bounded and unconstrained L-BFGS, BFGS,
Nelder–Mead, nonlinear conjugate gradient, strong-Wolfe line searches, MINPACK Levenberg–Marquardt least squares,
nonlinear curve fitting with SVD covariance estimation (`curve_fit`),
trust-region reflective and dogbox nonlinear least squares with bounds and
robust losses (`least_squares`),
nonlinear systems, scalar root finding, fixed-point iteration, scalar
minimization, finite-difference derivatives, and the rectangular linear sum
assignment problem.

`finite_diff::approx_fprime` and `finite_diff::approx_derivative` return a typed Jacobian with
column-major storage. They support scalar and vector objectives, two-point and three-point
differences, complex-step differences, coordinatewise bounds and configurable signed steps.
`finite_diff::check_grad` compares an analytic gradient with forward differences and supports a
caller-supplied direction for reproducible directional checks.

See the [SciPy mapping table](https://docs.rs/tsci-optimize/latest/tsci_optimize/#scipy-mapping)
for the function mapping and documented accuracy bounds.

## Accuracy

Recorded SciPy 1.16.3 comparisons check evaluation counts, iterations,
termination outcomes and requested points. The bounded L-BFGS-B trajectories
check every request and accepted iterate, and the compact subspace projection
has a dedicated matrix regression. BFGS updates are also checked against exact
mpmath results. The mapping table and fixture READMEs state the tolerances for
each comparison.

The `trf`/`dogbox` APIs, bounds, built-in losses, `x_scale`, and callback-count
conventions are documented in the same module and in
`tests/data/least_squares_trf/README.md`. The LM APIs, callback layout, SciPy
evaluation-count conventions, and measured status/rounding deviations are
documented in the
[`least_squares` module](https://docs.rs/tsci-optimize/latest/tsci_optimize/least_squares/)
and `tests/data/minpack/README.md`. `LICENSE-NOTICE-minpack` contains the
MINPACK-1 notice required by the solver source lineage.

Scalar minimizers expose resumable ask/tell states and closure drivers through
`tsci_optimize::minimize_scalar`. Method selection is explicit through
`MinimizeScalarConfig`; Brent and golden accept a two-point downhill search or
three bracket points, while bounded minimization accepts finite bounds. Their
reports include the result, status, iterations, and objective-call count.
SciPy's `fminbound` scalar-only return is represented by the same richer report.

Nelder–Mead tests replay objective requests, accepted best points, final simplex
values, counts, and statuses against SciPy.

Powell (`tsci_optimize::powell`) and TNC (`tsci_optimize::tnc`) are ask/tell
state machines with closure drivers. Powell reuses the scalar minimizers for
its bounded and unbounded line searches and supports `direc` and per-coordinate
bounds; TNC is a translation of SciPy's `optimize/tnc/tnc.c` with its MIT
notice (`LICENSE-MIT-tnc`) and a typed `ReturnCode`. Their reference runs and
tolerances are documented in `tests/data/powell/README.md` and
`tests/data/tnc/README.md`.

## Linear sum assignment

`tsci_optimize::linear_sum_assignment` is SciPy's `linear_sum_assignment`, ported
from `rectangular_lsap.cpp`: a column-major `f64` cost matrix of any shape,
minimization or maximization, `inf` entries as forbidden assignments, and typed
errors. It returns SciPy's assignment exactly on the recorded cases
(`tests/data/linear_sum_assignment/README.md`). `LICENSE-NOTICE-rectangular-lsap`
contains the notice of the ported file.

## Nonlinear conjugate gradient

The crate implements unconstrained Polak–Ribière+ nonlinear conjugate gradient,
following SciPy 1.16.3, under `tsci_optimize::cg`. Its resumable state and
analytic-gradient and numerical-gradient drivers dispatch from `CgConfig`.
The source mapping and parity checks are documented in the API and in
`tests/data/cg/README.md`.

The separate `tsci_optimize::cg_descent` module implements Hager–Zhang
CG_DESCENT with V2 approximate-Wolfe and V3 strong-Wolfe policies, plus the
Hager–Zhang scalar line search under `tsci_optimize::linesearch`. It has no
SciPy counterpart. Both optimizers can be selected through the top-level
`minimize` by their configuration type. Paper references and acceptance
criteria are documented in the module APIs.
