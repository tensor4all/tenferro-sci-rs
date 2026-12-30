//! Optimization, root finding, and numerical differentiation in pure Rust.
//!
//! [`lbfgs`] is the unconstrained path (`bounds=None`) of SciPy's `L-BFGS-B`, as an ask/tell state machine
//! ([`lbfgs::LbfgsState`]) and a closure driver ([`minimize`]), on any [`Vector`] type (`Vec<f64>` is implemented;
//! the scalar is `f64`, provisionally). [`linesearch`] is a port of SciPy's Moré–Thuente strong-Wolfe line search
//! (MINPACK-2 `dcsrch`/`dcstep`, as translated in `scipy.optimize._dcsrch`) and of the thin driver
//! `scipy.optimize.scalar_search_wolfe1` around it; it works on plain `f64` scalar functions φ(α) and φ'(α). The same
//! module also provides the independent Hager–Zhang approximate-Wolfe search, with no `scipy.optimize` counterpart. [`lbfgsb`]
//! adds coordinate bounds with SciPy's generalized Cauchy point and reduced free-subspace minimization; it uses host
//! `f64` slices and the compact Hessian solves through `colmat`. [`bfgs`] is SciPy's `minimize(method="BFGS")` with a dense
//! inverse Hessian ([`bfgs::InverseHessian`], host memory). [`newton_cg`] is SciPy's
//! `minimize(method="Newton-CG")` with an inner conjugate-gradient loop that asks for
//! Hessian-vector products through the ask/tell protocol; it has its own `minimize`
//! entry point because the Hessian-vector callback does not fit the [`Optimizer`]
//! closure signature. For the methods that do fit, [`minimize`] selects the algorithm
//! by the type of its configuration ([`Optimizer`]); there is no method enum.
//! [`cg_descent`] provides the independent Hager–Zhang CG_DESCENT method with V2 approximate-Wolfe and V3 strong-Wolfe
//! policies; it is separate from the SciPy-style [`cg`] Polak–Ribière+ method and has no SciPy counterpart.
//! [`powell`] adds Powell's derivative-free direction-set method (bounds, `direc`, and a nested scalar line
//! search); [`tnc`] translates SciPy's C TNC truncated-Newton solver with its MIT notice. The crate depends
//! on `thiserror`, `colmat`, and `num-complex` (pure Rust, `std` feature only).
//!
//! # SciPy mapping
//!
//! The goal is mathematical parity with SciPy 1.16.3, not bit-for-bit agreement: the tests replay SciPy's recorded
//! runs, compare requested points within a stated tolerance and compare evaluation counts exactly.
//!
//! | `scipy.optimize` | `tsci-optimize` | Agreement |
//! |---|---|---|
//! | `_dcsrch.DCSRCH` (`_iterate`) | [`linesearch::MoreThuente`] | Steps within 1e-12 relative, evaluation counts equal (dcstep Case 1 tie: see below) |
//! | `_linesearch.scalar_search_wolfe1` | [`linesearch::scalar_search_wolfe1`] | The same, plus `None` ↔ `alpha: None` |
//! | `_linesearch.scalar_search_wolfe2` (`_zoom`, `_cubicmin`, `_quadmin`) | [`linesearch::scalar_search_wolfe2`], [`linesearch::zoom::Zoom`] | Steps within 1e-12 relative, the kind and order of every φ/φ'/extra-condition request and the counts equal on the recorded runs; a NaN or −inf φ and a non-finite φ' stop the search ([`linesearch::zoom::Reason::NonFiniteValue`]) where SciPy goes on, a +inf φ is a failed trial as in SciPy (`tests/data/zoom/README.md`) |
//! | `optimize.line_search` (`_linesearch.line_search_wolfe2`) | the scalar driver and [`linesearch::zoom`]; the vector form comes with the `Vector` trait | The scalar part as above; the recorded line runs replay SciPy's own φ/φ' values |
//! | `leastsq`, `least_squares(method="lm")` (`_minpack_py`, `_lsq.least_squares`, MINPACK `lmdif`/`lmder`) | [`least_squares`] | Noisy quadratic and Rosenbrock solutions/costs agree within the fixture tolerances; evaluation counts and stable Rosenbrock status cases agree; the noisy quadratic, which ends on its stop thresholds, has no fixed status or call count and is checked against MINPACK's stop rules (`tests/data/minpack/README.md`). The damped step matches exact solutions within its row-wise error bound at any ratio of damping to `R` (`tests/data/minpack/lm_damped_solve.txt`), and first steps with a small `factor` match SciPy within `128 eps` of the largest component (`lm_small_radius.csv`) |
//! | `least_squares(method="trf")` (`_lsq/trf.py`, `_lsq/common.py`) | [`least_squares`], [`least_squares::least_squares_with_jacobian`], [`least_squares::Method::TrustRegionReflective`] | 106 recorded SciPy 1.16.3 `trf`/`dogbox` rows: `status`, `nfev`, `njev` exact; `x`, `fun`, `cost` within `1e-6` relative (`1e-9` absolute); `optimality` within `1e-6` relative and `1e-6` absolute (`tests/data/least_squares_trf/README.md`) |
//! | `least_squares(method="dogbox")` (`_lsq/dogbox.py`, `_lsq/common.py`) | [`least_squares`], [`least_squares::least_squares_with_jacobian`], [`least_squares::Method::Dogbox`] | Same recorded rows, including bounds, every built-in loss, `x_scale` array/`"jac"`, underdetermined problems, and the `rcond=-1` dense least-squares cut-off; `dogbox.rs` clips and snaps a bound hit to `lb`/`ub` before evaluating the trial residual (~1 ulp divergence from SciPy) |
//! | `curve_fit(method="lm")` (`_minpack_py.curve_fit`, unweighted, scalar/1-D/2-D `sigma`, `absolute_sigma`, `nan_policy`, `full_output`, unconstrained) | [`curve_fit::curve_fit`], [`curve_fit::curve_fit_with_jacobian`] | Built on [`least_squares`] with colmat SVD covariance (`V Σ⁻² Vᵀ`, SciPy cut-off) and colmat Cholesky whitening for 2-D `sigma`; 33 cases from SciPy `TestCurveFit` plus exponential-decay and Lorentzian physics fits agree within `1e-5` (`popt`) / `2e-4` (`pcov`) of SciPy `curve_fit(method="lm")` and within `1e-6` (`popt`, `pcov`) of `least_squares(method="lm")`+SVD; rank-deficient and zero-dof (`absolute_sigma=false`) cases return exact `+inf` `pcov` (`tests/data/curve_fit/README.md`) |
//! | `curve_fit(bounds=..., method="trf"\|"dogbox")` (`_minpack_py.curve_fit`, `_lsq`) | [`curve_fit::curve_fit`], [`curve_fit::curve_fit_with_jacobian`], [`least_squares::Options`] | Method/bounds are owned by `Options::solver`; default `None` resolves to `lm` without finite bounds and `trf` with them; `trf`/`dogbox` use the Moore–Penrose pseudoinverse covariance branch (`eps * max(m, n) * s[0]` cut-off), including underdetermined and rank-deficient fits (`tests/data/curve_fit/README.md`) |
//! | `fsolve`, `root(method="hybr"\|"lm")` (`_minpack_py`, MINPACK `hybrd`/`hybrj`/`dogleg`) | [`root`] | Rosenbrock solutions and status codes (through `root`; `fsolve` runs the same hybrid driver), and wrapper count conventions, are checked against SciPy; the pressure network's root, status and counts depend on rounding, so its runs are checked against MINPACK's stop rules and must end at one of the exact roots; `root(method="lm")` reuses [`least_squares`] |
//! | `minimize(method="L-BFGS-B", bounds=None)` (`_lbfgsb_py._minimize_lbfgsb`, `__lbfgsb.c`) | [`minimize`], [`lbfgs::LbfgsState`], [`lbfgs::LbfgsConfig::scipy_default`] | On every recorded run: counts of evaluations, iterations, stored pairs and restarts and the termination equal; every requested point within `32 ε` times the absolute-value scale of its computation plus the measured deviation of SciPy's own direction from the exact one (`C_X · ε · x_scale + x_slack`; `tests/data/lbfgs/README.md` derives both; five long small-memory runs are cut at a recorded `maxiter`, because last-digit differences are amplified past that point). Live runs on closed-form problems: the same counts as SciPy on the committed problems |
//! | `minimize(method="L-BFGS-B", bounds!=None)` (`_lbfgsb_py._minimize_lbfgsb`, `__lbfgsb.c`) | [`lbfgsb::minimize`], [`lbfgsb::LbfgsbState`], [`lbfgsb::LbfgsbConfig`] | The five recorded runs match SciPy's request and accepted-iterate counts exactly; points, objectives, and gradients compare within the per-component scaled `1e-8` bound in `tests/data/lbfgsb/README.md` |
//! | `minimize(method="BFGS")` (`_optimize._minimize_bfgs`, `_line_search_wolfe12`) | [`bfgs::BfgsState`], [`bfgs::minimize`], [`bfgs::BfgsConfig::scipy_default`] | Evaluation and iteration counts and termination equal and requested points within the tolerance of `tests/data/bfgs/README.md` on the runs where `wolfe2` never fires; on the recorded fallback runs per run, as `tests/data/bfgs/README.md` states (`exact`, `outcome` or `divergence`) |
//! | `optimize.bracket`, `minimize_scalar` (`brent`, `golden`, `bounded`) and `fminbound` | [`minimize_scalar`] | Recorded requests and results replay within the tolerances documented in `tests/data/minimize_scalar/README.md`; counts and statuses match on those runs. Explicit method selection is used, and `fminbound` returns a report rather than only `x`. |
//! | `minimize(method="CG")`, `fmin_cg` (`_optimize._minimize_cg, _line_search_wolfe12`) | [`cg::CgState`], [`cg::minimize`], [`cg::fmin_cg`], [`cg::CgConfig::scipy_default`] | Recorded analytic runs replay accepted points, nfev, njev, termination and PR+ Wolfe decisions; 71 numerical corner starts replay with default epsilon; see tests/data/cg/README.md |
//! | No `scipy.optimize` counterpart | [`linesearch::HagerZhang`], [`linesearch::HagerZhangConfig`], [`linesearch::scalar_search_hager_zhang`], [`cg_descent::CgDescentState`], [`cg_descent::minimize`], [`cg_descent::CgDescentConfig`] | Independent Hager–Zhang approximate-Wolfe line search and CG_DESCENT implementation; no SciPy parity claim |
//! | `minimize(method="trust-ncg")` (`_trustregion._minimize_trust_region`, `_trustregion_ncg.CGSteihaugSubproblem`) | [`trust_region::TrustRegionState`], [`trust_region::minimize`], [`trust_region::TrustRegionConfig::scipy_default`] | Final `x`, `fun`, `nit`, `nfev`, `njev` and termination match SciPy 1.16.3 within a few ulps on 5 problems; `nhev` = SciPy's − 1 (SciPy's `ScalarFunction` init adds one FD Hessian evaluation); `hessp` and `hess` variants give identical paths; SciPy's `test_trustregion.py` starts and `tol=1e-8` with the same tolerances (`tests/data/trust_region_ncg/README.md`) |
//! | `minimize(method="dogleg")` (`_trustregion._minimize_trust_region`, `_trustregion_dogleg.DoglegSubproblem`) | [`trust_region::DoglegState`], [`trust_region::minimize_dogleg`], [`trust_region::TrustRegionConfig::scipy_default`] | Final `x`, `fun`, `nit`, `nfev`, `njev`, `nhev` and termination match SciPy 1.16.3 within a few ulps on 6 runs (4 converging, 2 non-convex starts reporting `LinalgError`); dense Hessian via colmat Cholesky; SciPy's `test_trustregion.py` starts and `tol=1e-8` with the same tolerances, `nhev = 0` at a start at the optimum (SciPy 1) (`tests/data/dogleg/README.md`) |
//! | `minimize(method="trust-exact")` (`_trustregion._minimize_trust_region`, `_trustregion_exact.IterativeSubproblem`) | [`trust_region::TrustExactState`], [`trust_region::minimize_trust_exact`], [`trust_region::TrustRegionConfig::scipy_default`] | Final `x`, `fun`, `nit`, `nfev`, `njev`, `nhev` and termination match SciPy 1.16.3 within a few ulps on 5 runs including indefinite-Hessian start (himmelblau) and the hard case; dense Hessian via colmat; SciPy's `test_trustregion.py` cases and all of `test_trustregion_exact.py` at SciPy's tolerances, random steps within `1.5e-6` of SciPy's apart from the named rows (`tests/data/trust_exact/README.md`) |
//! | `minimize(method="Newton-CG")`, `fmin_ncg` (`_optimize._minimize_newtoncg`, `_line_search_wolfe12`) | [`newton_cg::NewtonCgState`], [`newton_cg::minimize`], [`newton_cg::fmin_ncg`], [`newton_cg::NewtonCgConfig::scipy_default`] | Final `x`, `fun` within `1e-8 * max(1, \|a\|, \|b\|)` per component; `nit`, `nfev`, `njev`, `nhev`, status equal on the recorded runs; `hessp` and `hess` variants give the same iterate sequence; SciPy's `test_trustregion.py` starts and `tol=1e-8` with the same tolerances; see `tests/data/newton_cg/README.md` |
//! | `scipy.optimize._numdiff.approx_derivative` (`_compute_absolute_step`, `_adjust_scheme_to_bounds`) | [`finite_diff::approx_derivative`] | 2-point, 3-point, and complex-step values and evaluation traces match recorded SciPy runs within `2e-8` scaled componentwise; bounds and actual rounded steps are covered |
//! | `scipy.optimize._optimize.approx_fprime` | [`finite_diff::approx_fprime`] | Scalar and vector outputs, signed absolute steps, rounded displacement, and objective call order match recorded SciPy runs within `2e-8` scaled componentwise |
//! | `scipy.optimize._optimize.check_grad` | [`finite_diff::check_grad`] | Full-gradient norm and caller-supplied direction match recorded SciPy runs within `2e-8` scaled componentwise; the explicit direction makes the random-direction case reproducible |
//! | `minimize(method="Nelder-Mead")`, `fmin` (`_optimize._minimize_neldermead`) | [`nelder_mead::NelderMeadState`], [`nelder_mead::minimize`], [`nelder_mead::fmin`] | Recorded requests, accepted best points, final simplex, status, iterations and evaluation counts match SciPy 1.16.3; values are within `2e-10 * max(1, abs(a), abs(b))` (`tests/data/nelder_mead/README.md`) |
//! | `minimize(method="Powell", bounds=...)`, `fmin_powell` (`_optimize._minimize_powell`, `_linesearch_powell`, `_line_for_search`) | [`powell::PowellState`], [`powell::minimize`], [`powell::fmin_powell`] | Status, iterations and evaluation counts match SciPy 1.16.3; `x`, `fun`, `direc` and `allvecs` within `1e-8 * max(1, abs(a), abs(b))` on every recorded run, with the flat-`x[0]` entropy cases compared as stated in `tests/data/powell/README.md` |
//! | `minimize(method="TNC", bounds=...)`, `fmin_tnc` (`_tnc._minimize_tnc`, `_tnc.fmin_tnc`, `optimize/tnc/tnc.c`) | [`tnc::TncState`], [`tnc::minimize`], [`tnc::minimize_numerical`], [`tnc::fmin_tnc`] | Status, `ReturnCode`, success and message match SciPy 1.16.3 exactly; final `x` within `2e-3`, `fun` within `1e-8` (`1e-6` numerical gradient), `grad` within `1e-2`, all scaled by `max(1, abs(a), abs(b))`; analytic counts exact and numerical-gradient counts within `25%` (`tests/data/tnc/README.md`) |
//! | `linear_sum_assignment(cost_matrix, maximize)` (`rectangular_lsap.cpp`, `_lsap.c`) | [`linear_sum_assignment::linear_sum_assignment`] | The assignment (ties included), the outcome and the row-order total equal SciPy's exactly on 104 recorded cases; the optimal total equals exhaustive search on every shape up to `6 x 6` (`tests/data/linear_sum_assignment/README.md`). The cost matrix is column-major |
//!
//! `maxcor`, `gtol`, `ftol`, `maxiter`, `maxfun` and `maxls` are the fields of [`lbfgs::LbfgsConfig`] of the same
//! meaning; `LbfgsConfig::scipy_default()` has SciPy's defaults. SciPy's `ftol` is the relative tolerance of the
//! function test (`factr = ftol / eps`), here too.
//!
//! Deliberate differences, each documented where it is implemented:
//!
//! - dcstep Case 1 compares with a strict `<` as the paper, the MINPACK Fortran and SciPy's C
//!   copy do; `_dcsrch.py` has `<=` (`docs/upstream-issues.md`). The two differ only on an exact
//!   tie, which no recorded run hits.
//! - NaN and infinite inputs are rejected up front ([`linesearch::ConfigError::NonFinite`],
//!   [`linesearch::StartError::NonFiniteStart`]) instead of being compared as "not negative".
//! - A non-finite φ or φ' at a trial ends the search with [`linesearch::Reason::NonFiniteValue`]
//!   (SciPy keeps iterating on NaN until `maxiter`), which changes the counts on those paths only.
//! - A non-finite next step ends the search with [`linesearch::Reason::NonFiniteStep`], and every
//!   termination reports a `best` point that satisfies the sufficient decrease condition.
//!
//! For L-BFGS:
//!
//! - `maxiter = 0` and `maxfun = 0` are refused ([`lbfgs::ConfigError::ZeroMaxiter`], [`lbfgs::ConfigError::ZeroMaxfun`]);
//!   SciPy accepts both and runs one iteration. A NaN or infinite `gtol` or `ftol`
//!   ([`lbfgs::ConfigError::NonFinite`]) and a negative `gtol` ([`lbfgs::ConfigError::NegativeGtol`]) are refused too;
//!   SciPy accepts them silently (a NaN tolerance never triggers its test). `maxcor = 0`, `maxls = 0` and a negative
//!   `ftol` are errors in SciPy as well.
//! - A NaN or infinite `f` or gradient entry, or a non-finite `g·d` (the dot product can overflow with finite `f` and
//!   gradient), ends the run with [`lbfgs::Termination::NonFiniteValue`] at the last
//!   finite iterate (the decision taken for the line search on #38). SciPy resets its memory and keeps trying (NaN at
//!   `x0` costs it 21 evaluations before `ABNORMAL`), so the counts differ on those paths only; they are tested with
//!   hand-fed values, not replayed.
//! - The trial point is always `x + α d`. SciPy copies a precomputed point when `α = 1`; the two differ in rounding only.
//! - The direction is the two-loop recursion, not SciPy's compact representation, so there is no restart when SciPy's
//!   Cholesky factorization of its middle matrix fails (`formt`). The two agree in exact arithmetic; SciPy's direction
//!   is up to 44 ε times the scale of the computation away from the exact one on the recorded runs (the two-loop
//!   recursion: 1.4 ε), which is why the replay tolerance is measured against SciPy's own error.
//! - After a failed line search `LbfgsState::f` is `f(x)` at the restored `x`; SciPy returns the `f` of the last
//!   rejected trial (`docs/upstream-issues.md`).
//! - [`lbfgs`] is the bounds-free path and still accepts any [`Vector`]; bounds are available through [`lbfgsb`]. Neither
//!   driver provides `callback`, `hess_inv`, or the SciPy options `eps`, `iprint`, `disp`. The scalar is `f64` for now:
//!   `LbfgsConfig` is not generic, and becomes so when the scalar
//!   trait of #38 is public and a second precision has parity data.
//!
//! For BFGS ([`bfgs`]), each with its test in `tests/bfgs_*.rs` and in the [`bfgs`] module docs:
//!
//! - A failed `wolfe1` falls back to the zoom search ([`linesearch::zoom`]) as in SciPy's `_line_search_wolfe12`; four decisions
//!   (when it fires, a `+inf` value at the last trial of `wolfe2`, the gradient counter, the evaluation cache) are listed in
//!   the [`bfgs`] module docs. The per-step update and direction are also checked against exact (mpmath) results, which does
//!   not depend on the fallback.
//! - No `ρ = 1000` at `yᵀs = 0`: [`bfgs::inverse_update`] refuses `yᵀs <= 0` ([`bfgs::UpdateError::NonPositiveCurvature`]).
//! - `maxiter = 0`, a negative tolerance and a NaN or infinite tolerance or Wolfe parameter are refused
//!   ([`bfgs::ConfigError`]); SciPy accepts them.
//! - A non-finite `f`, a non-finite gradient, or a non-finite `gᵀp` ends the run with [`bfgs::Termination::NonFiniteValue`]
//!   at the last finite iterate; SciPy keeps iterating.
//! - The dense state is host memory ([`bfgs::InverseHessian`], `V: AsRef<[f64]> + AsMut<[f64]>` on [`bfgs::BfgsState`] only).
//!
//! Bounds are handled by [`lbfgsb`]. An Armijo search is not included.
//!
//! # Example
//!
//! ```
//! use tsci_optimize::lbfgs::{LbfgsConfig, Termination};
//!
//! // Rosenbrock's function from the classical start, with SciPy's defaults.
//! let rosen = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
//!     let (a, b) = (x[0], x[1]);
//!     g[0] = -2.0 * (1.0 - a) - 400.0 * a * (b - a * a);
//!     g[1] = 200.0 * (b - a * a);
//!     (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2)
//! };
//! let rep = tsci_optimize::minimize(rosen, vec![-1.2, 1.0], &LbfgsConfig::scipy_default(), &mut ());
//! assert!(matches!(rep.termination, Termination::GradTol | Termination::FTol));
//! assert!((rep.x[0] - 1.0).abs() < 1e-3 && (rep.x[1] - 1.0).abs() < 1e-3);
//! ```
//!
//! BFGS with a dense inverse Hessian, the same Rosenbrock function:
//!
//! ```
//! use tsci_optimize::bfgs::{BfgsConfig, Termination};
//!
//! let rosen = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
//!     let (a, b) = (x[0], x[1]);
//!     g[0] = -2.0 * (1.0 - a) - 400.0 * a * (b - a * a);
//!     g[1] = 200.0 * (b - a * a);
//!     (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2)
//! };
//! let rep = tsci_optimize::minimize(rosen, vec![-1.2, 1.0], &BfgsConfig::scipy_default(2), &mut ());
//! assert_eq!(rep.termination, Termination::GradTol);
//! assert!((rep.x[0] - 1.0).abs() < 1e-3 && (rep.x[1] - 1.0).abs() < 1e-3);
//! ```
//!
//! and the scalar line search:
//!
//! ```
//! use tsci_optimize::linesearch::{scalar_search_wolfe1, Wolfe1Options};
//!
//! let phi = |a: f64| (a - 5.0) * (a - 5.0);
//! let dphi = |a: f64| 2.0 * (a - 5.0);
//! let rep = scalar_search_wolfe1(phi, dphi, None, None, None, &Wolfe1Options::default())?;
//! assert!(rep.alpha.is_some());
//! # Ok::<(), tsci_optimize::linesearch::Wolfe1Error>(())
//! ```

pub mod bfgs;
pub mod cg;
pub mod cg_descent;
pub mod curve_fit;
pub mod finite_diff;
pub mod lbfgs;
pub mod lbfgsb;
pub mod least_squares;
pub mod linear_sum_assignment;
pub mod linesearch;
pub mod minimize_scalar;
mod minpack;
pub mod nelder_mead;
pub mod newton_cg;
mod optimizer;
pub mod powell;
mod real;
pub mod root;
pub mod root_scalar;
pub mod tnc;
pub mod trust_region;
pub mod vector;

pub use optimizer::{minimize, Optimizer};
pub use vector::Vector;
