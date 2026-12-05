//! Unconstrained BFGS in ask/tell form: the port of SciPy's `minimize(method="BFGS")`.
//!
//! Semantics derived from reading SciPy `scipy/optimize/_optimize.py` (`_minimize_bfgs`, `_line_search_wolfe12`) and
//! `_linesearch.py` (`scalar_search_wolfe1`), v1.16.3 (commit b9105ccc2237f57acb1060202cd77f6dd264fb34); the Rust is not a
//! translation. The line search is [`crate::linesearch`]; the update is written independently from the textbook
//! formula, see [`inverse_update`]. SciPy is BSD-3-Clause (`LICENSE-BSD-3-Clause-scipy`). The dense inverse Hessian approximation is an [`InverseHessian`] (a `colmat` matrix behind a type owned by `tsci-optimize`).
//!
//! # SciPy mapping
//!
//! | `scipy.optimize` | `tsci_optimize::bfgs` | Agreement |
//! |---|---|---|
//! | `_minimize_bfgs` (options `gtol`, `xrtol`, `c1`, `c2`, `maxiter`; `norm = inf`, `hess_inv0 = None`) | [`BfgsState`], [`minimize`], [`BfgsConfig`] | Evaluation points within the stated tolerance, evaluation and iteration counts equal, termination equal, on the runs where `wolfe2` never fires; on the recorded fallback runs as the data README states per run |
//! | `_line_search_wolfe12` → `line_search_wolfe1` | [`crate::linesearch::MoreThuente`] | as the line search |
//! | `_line_search_wolfe12` → `line_search_wolfe2` (fallback) | [`crate::linesearch::zoom::Zoom`] | the requested points, the counts and the end of the run as `tests/data/bfgs/README.md` records per run |
//!
//! # The `wolfe2` fallback
//!
//! As in `_line_search_wolfe12`, a `wolfe1` search that ends without a step (a warning, its 100-trial limit, a refused
//! start) is followed by `wolfe2`, the zoom search of Nocedal & Wright (`scalar_search_wolfe2`, [`crate::linesearch::zoom`]), with
//! the same `φ(0)`, `φ'(0)` and first step, `c1`, `c2` of the configuration, `amax = 1e100` and `maxiter = 10`. Four decisions
//! go beyond SciPy's text and are the maintainer's to confirm (#49):
//!
//! - **When it fires.** On every end of `wolfe1` without a converged step, and also when `wolfe1` meets `φ = +inf`
//!   (SciPy's DCSRCH goes on and fails later). The `+inf` test comes before the test of `φ'`. NaN, `−inf` and a non-finite `φ'` in
//!   `wolfe1` still end the run with [`Termination::NonFiniteValue`].
//! - **A `+inf` value at the last trial of `wolfe2`.** SciPy takes that step and stops; here nothing is applied and the run ends
//!   with [`Termination::NonFiniteValue`] at the last finite iterate. A last trial with a finite value is taken, as in SciPy, though it
//!   is not a Wolfe step.
//! - **The counters.** `evaluations` is the number of [`BfgsState::tell`] calls (SciPy's `nfev`); `φ'` requests of `wolfe2` are
//!   answered from the gradient of the same call. [`BfgsState::gradient_requests`] is SciPy's `njev`.
//! - **The cache.** A trial point equal (`==` per component, as `numpy.array_equal`) to the last evaluated point is not asked
//!   again and counts no evaluation; a gradient SciPy has already computed at that point is not counted again. This follows
//!   SciPy's `ScalarFunction` and applies to both searches. The line searches themselves still see every trial.
//!
//! Parity of the requested points and counts with SciPy is stated per recorded run in `tests/data/bfgs/README.md` (`exact`,
//! `outcome` or `divergence`); the claim is not made for fallback runs in general. In the recorded cases `wolfe2` fails as well on
//! noisy, nonsmooth and inconsistent objectives (the run ends with [`Termination::LineSearchFailed`], SciPy's `warnflag = 2`).
//!
//! # Deliberate differences from SciPy, each with its test
//!
//! - `maxiter = 0` is refused ([`ConfigError::ZeroMaxIter`]); SciPy accepts it. Test:
//!   `bfgs_config_errors::departure_zero_maxiter_is_refused`.
//! - `BfgsConfig::scipy_default(0)` has `maxiter = 200`, where SciPy raises `ValueError` on an empty `x0`; an empty `x0` ends with
//!   `GradTol` after one evaluation, so the value is never used. Tests: `bfgs_config_errors::scipy_default_of_zero_is_the_one_coordinate_default`,
//!   `bfgs_config_errors::an_empty_x0_ends_with_grad_tol_after_one_evaluation`.
//! - A NaN or infinite `gtol`, `xrtol`, `c1` or `c2` is refused ([`ConfigError::NonFinite`]); SciPy compares them as "not
//!   negative". Test: `bfgs_config_errors::departure_non_finite_tolerances_are_refused`.
//! - A negative `gtol` or `xrtol` is refused; SciPy runs with it. Test:
//!   `bfgs_config_errors::departure_negative_tolerances_are_refused`.
//! - A non-finite `f` or gradient ends the run with [`Termination::NonFiniteValue`] at the last finite iterate (the #38
//!   rule); SciPy keeps iterating. Tests: `bfgs_termination::non_finite_*`.
//! - A `+inf` value at the last trial of `wolfe2` is not applied ([`Termination::NonFiniteValue`]); SciPy takes the step. A `+inf`
//!   value in `wolfe1` falls back instead of stopping. Tests: `bfgs_fallback::q2_*`, `bfgs_fallback::q1_*`.
//! - SciPy's `wolfe2` runs and the port replays it: `bfgs_termination::fallback_replays_scipy_through_wolfe2_on_the_unbounded_objective`.
//!
//! - `yᵀs == 0` is not turned into SciPy's `ρ = 1000`: [`inverse_update`] returns [`UpdateError::NonPositiveCurvature`] for
//!   `yᵀs <= 0` and leaves `H` unchanged (strong Wolfe steps have `yᵀs > 0`; a `wolfe2` last-trial step that is not a Wolfe step can reach it, and `H` is then
//!   left unchanged). Test: `bfgs_properties::non_positive_curvature_is_refused_not_turned_into_rho_1000`.
//!
//! # Order-sensitive decisions
//!
//! After an accepted step SciPy tests, in this order: `‖g‖∞ <= gtol` ([`Termination::GradTol`]), then
//! `α‖p‖₂ <= xrtol (xrtol + ‖x‖₂)` ([`Termination::StepTol`]), then a non-finite `f`; then it applies the update; and only after
//! the update does it test `k >= maxiter`. So **[`Termination::MaxIter`] wins over `GradTol` and `StepTol` on the last allowed
//! iteration** (a run that converges on iteration `maxiter` reports "maximum iterations"), and the update of the last allowed
//! iteration is applied unless a break came first. Pinned by `bfgs_termination::max_iter_wins_over_grad_tol_on_the_last_allowed_iteration`
//! and the recorded run `rosen2_maxiter_eq_nit`. The line search's own order (the 100-trial limit counts the start as an
//! iteration; the hundredth trial is evaluated but not told) is pinned by `w2_unbounded`.
//!
//! The algorithm is selected by the configuration type: `tsci_optimize::minimize(f, x0, &BfgsConfig, ctx)` runs this module's
//! [`minimize`] (see [`crate::Optimizer`]).

mod config;
mod driver;
mod inverse_hessian;
mod state;
mod update;

pub use config::{BfgsConfig, ConfigError};
pub use driver::{minimize, Report};
pub use inverse_hessian::InverseHessian;
pub use state::{BfgsState, Step, Termination};
pub use update::{inverse_update, search_direction, UpdateError};
