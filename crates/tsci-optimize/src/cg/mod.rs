//! Unconstrained nonlinear conjugate gradient with the Polak–Ribière+ update.
//!
//! The algorithm follows SciPy 1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34,
//! scipy/optimize/_optimize.py::_minimize_cg and _line_search_wolfe12. This is an independent
//! Rust implementation. SciPy is BSD-3-Clause; see LICENSE-BSD-3-Clause-scipy.
//!
//! | SciPy | This module | Agreement |
//! |---|---|---|
//! | minimize(method=CG) with analytic jac | CgState and minimize | Recorded accepted points, counts, status and Wolfe fallback replayed in tests/data/cg |
//! | minimize(method=CG) with jac=None | minimize_numerical | Uses finite_diff::approx_fprime and matches the 71 upstream exponential corner starts |
//! | fmin_cg with default epsilon | fmin_cg | Default numerical gradient and SciPy CG solver parameters |
//!
//! A strong-Wolfe point is accepted only when the candidate Polak–Ribière+ direction also
//! satisfies SciPy's descent check. Failed Wolfe1 candidates invoke Wolfe2; Wolfe2 applies the
//! same filter to every strong-Wolfe candidate.
//!
//! Differences are explicit: zero maxiter and negative/non-finite tolerances are rejected by
//! CgConfig; non-finite objectives, gradients and trial coordinates terminate early; the
//! last untested Wolfe2 bracket trial is accepted as SciPy does, then its gradient is requested.
//! The recorded SciPy parity and its tolerance are documented in tests/data/cg/README.md.
//!
//! # Example
//!
//! ~~~
//! use tsci_optimize::cg::{fmin_cg, Termination};
//! let report = fmin_cg(|x: &[f64]| (x[0] - 1.0).powi(2), vec![3.0]);
//! assert_eq!(report.termination, Termination::GradTol);
//! ~~~
//!
//! # References
//!
//! - E. Polak and G. Ribière, “Note sur la convergence de méthodes de directions conjuguées,”
//!   Revue française d’informatique et de recherche opérationnelle. Série rouge 3(R1), 35–43
//!   (1969), [Numdam record](https://www.numdam.org/item/?id=M2AN_1969__3_1_35_0).
//! - J.-C. Gilbert and J. Nocedal, “Global convergence properties of conjugate gradient methods
//!   for optimization,” SIAM Journal on Optimization 2(1), 21–42 (1992),
//!   [doi:10.1137/0802003](https://doi.org/10.1137/0802003).

mod config;
mod driver;
mod state;

pub use config::{CgConfig, ConfigError};
pub use driver::{fmin_cg, minimize, minimize_numerical, Report};
pub use state::{CgState, EvaluationNeeds, Step, Termination};
