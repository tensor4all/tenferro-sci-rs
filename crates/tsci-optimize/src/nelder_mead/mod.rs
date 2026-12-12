//! Derivative-free Nelder–Mead minimization in ask/tell form and with a closure driver.
//!
//! The implementation follows the semantics of SciPy v1.16.3,
//! `scipy/optimize/_optimize.py::_minimize_neldermead` and `fmin`, commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`. The Rust implementation is
//! written against the algorithm's documented operations. SciPy is BSD-3-Clause;
//! the crate ships its license text in `LICENSE-BSD-3-Clause-scipy`.
//!
//! # SciPy mapping
//!
//! | `scipy.optimize` | `tsci_optimize::nelder_mead` | Agreement |
//! |---|---|---|
//! | `minimize(method="Nelder-Mead")`, `fmin` (`_minimize_neldermead`) | [`NelderMeadState`], [`minimize`], [`fmin`] | Recorded requests, accepted best points, status, iterations and evaluation counts match SciPy 1.16.3. On a maxfev-interrupted shrink, unevaluated vertices stay at their last evaluated coordinates so the final simplex keeps each coordinate/value pair coherent; SciPy 1.16.3 can report a newly shrunk coordinate with its old value. See `tests/nelder_mead_replay.rs` and `tests/nelder_mead_maxfev_coherence.rs`. |
//!
//! Supports classical and adaptive coefficients, an explicit initial simplex,
//! and SciPy's coordinate clipping/reflection rules for bounds. Evaluation and
//! iteration limits retain SciPy's status priority. A partial shrink reports
//! each evaluated update and leaves later vertices at their last evaluated
//! coordinates.
//!
//! # Example
//!
//! ```
//! use tsci_optimize::nelder_mead::{minimize, NelderMeadConfig, NelderMeadOptions, Termination};
//!
//! let mut options = NelderMeadOptions::default();
//! options.return_all = true;
//! let config = NelderMeadConfig::new(options)?;
//! let result = minimize(|_, x: &Vec<f64>| x[0] * x[0] + x[1] * x[1], vec![1.0, -2.0], &config, &mut ())?;
//! assert_eq!(result.termination, Termination::Converged);
//! assert!(result.fun < 1e-8);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod config;
mod driver;
mod state;

pub use config::{ConfigError, NelderMeadConfig, NelderMeadOptions};
pub use driver::{fmin, minimize};
pub use state::{NelderMeadState, Report, StartError, Step, Termination};
