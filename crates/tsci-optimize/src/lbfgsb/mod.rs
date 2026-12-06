//! Bounded L-BFGS-B: SciPy's generalized Cauchy point, free-subspace minimization, and feasible
//! Moré–Thuente search.
//!
//! The compact Hessian representation and bounded control flow are derived from reading SciPy
//! v1.16.3, commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`,
//! `scipy/optimize/__lbfgsb.c` (`mainlb`, `cauchy`, `freev`, `subsm`, `lnsrlb`) and
//! `scipy/optimize/_lbfgsb_py.py` (`_minimize_lbfgsb`). The implementation follows those formulas
//! and driver decisions; it is not a line-by-line translation. The compact Hessian is
//! `B = θI − WQ⁻¹Wᵀ`, with `W = [Y, θS]`; the small dense systems are solved through `colmat`.
//! SciPy is BSD-3-Clause; see `LICENSE-NOTICE-lbfgsb` and `LICENSE-BSD-3-Clause-scipy` in the crate root.
//!
//! This bounded API requires a host `f64` slice through `AsRef<[f64]> + AsMut<[f64]>`. The generic
//! [`crate::lbfgs`] module remains the bounds-free API on any [`crate::Vector`].
//!
//! # Example
//!
//! ```
//! use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, Termination};
//!
//! let bounds = Bounds::new(vec![(Some(0.0), Some(2.0)), (Some(0.0), Some(3.0))])?;
//! let cfg = LbfgsbConfig::scipy_default(bounds);
//! let report = tsci_optimize::minimize(
//!     |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
//!         let (a, b) = (x[0], x[1]);
//!         let residual = b - a * a;
//!         g[0] = -2.0 * (1.0 - a) - 400.0 * a * residual;
//!         g[1] = 200.0 * residual;
//!         (1.0 - a).powi(2) + 100.0 * residual.powi(2)
//!     },
//!     vec![-1.2, 1.0],
//!     &cfg,
//!     &mut (),
//! )?;
//! assert!(matches!(report.termination, Termination::GradTol | Termination::FTol));
//! assert!(report.x.iter().all(|x| (0.0..=3.0).contains(x)));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod compact;
mod config;
mod driver;
mod state;

pub use config::{Bound, Bounds, BoundsError, LbfgsbConfig};
pub use driver::{minimize, Report};
pub use state::{LbfgsbState, Step, Termination};
