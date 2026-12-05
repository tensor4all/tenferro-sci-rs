//! The zoom line search: SciPy's `scalar_search_wolfe2`.
//!
//! Given a function φ(α) of the step α ≥ 0, the search looks for a step satisfying the strong
//! Wolfe conditions
//!
//! ```text
//! φ(α) ≤ φ(0) + c1 α φ'(0)        sufficient decrease        (c1)
//! |φ'(α)| ≤ -c2 φ'(0)             curvature                  (c2)
//! ```
//!
//! with `0 < c1 < c2 < 1`. It has two phases:
//!
//! 1. **Bracketing** ([`Phase::Bracketing`]): starting from a first trial, the step doubles
//!    (capped at `amax`) until the trial violates sufficient decrease, fails to decrease φ, or has
//!    φ' ≥ 0; the trial and its predecessor then bracket a step that satisfies the conditions.
//! 2. **Zoom** ([`Phase::Zoom`]): the bracket `[a_lo, a_hi]` is shrunk by cubic, then quadratic
//!    interpolation, then bisection, for at most 11 trials.
//!
//! φ' at a trial is evaluated only if φ there passed the sufficient-decrease test, so whether it
//! is needed is known only after φ arrives. This is why [`Step`] has separate [`Step::Phi`] and
//! [`Step::Dphi`] requests (and not one request that fixes both before φ is known), and why the
//! evaluation counts are comparable with SciPy's.
//!
//! # Use
//!
//! * [`Zoom`] is the search as an ask/tell state machine: [`Zoom::start`] returns the first
//!   request; answer it with [`Zoom::tell_phi`], [`Zoom::tell_dphi`] or [`Zoom::tell_extra`].
//!   [`ZoomConfig`] holds the validated parameters and is passed to every call.
//! * [`scalar_search_wolfe2`](crate::linesearch::scalar_search_wolfe2) is the loop around it for
//!   closures, with the semantics of SciPy's function of the same name.
//!
//! ```
//! use tsci_optimize::linesearch::zoom::{Step, Zoom, ZoomConfig};
//!
//! let cfg = ZoomConfig::DEFAULT;
//! let phi = |a: f64| (a - 5.0) * (a - 5.0);
//! let dphi = |a: f64| 2.0 * (a - 5.0);
//! let (mut zoom, mut step) = Zoom::start(&cfg, phi(0.0), dphi(0.0), 1.0)?;
//! for _ in 0..100 {
//!     step = match step {
//!         Step::Phi { alpha } => zoom.tell_phi(&cfg, phi(alpha)),
//!         Step::Dphi { alpha } => zoom.tell_dphi(&cfg, dphi(alpha)),
//!         Step::ExtraCondition { .. } => zoom.tell_extra(&cfg, true),
//!         Step::Done(_) => break,
//!     };
//! }
//! assert_eq!(zoom.pending(), step);
//! # Ok::<(), tsci_optimize::linesearch::zoom::StartError>(())
//! ```
//!
//! # Non-finite values
//!
//! A `+inf` φ is a failed trial: it flows through SciPy's comparisons (the sufficient-decrease test
//! fails, and in the zoom phase `a_hi` takes the trial), because a barrier in the function is not a
//! broken evaluation. A NaN φ, a `-inf` φ and any non-finite φ' end the search with
//! [`Reason::NonFiniteValue`], with the state untouched except the evaluation counts. This is a
//! documented difference from [`MoreThuente`](crate::linesearch::MoreThuente)'s rule (#38), and from
//! SciPy, which does not inspect values.
//!
//! # Descent
//!
//! There is no descent check, as in SciPy: for φ'(0) ≥ 0 the search runs anyway. The caller (the
//! BFGS driver) owns the check that the direction descends.
//!
//! # Differences from SciPy
//!
//! Each is documented where it is implemented (the file of the state machine, [`ZoomConfig`], and
//! [`scalar_search_wolfe2`](crate::linesearch::scalar_search_wolfe2)): the ask/tell inversion; `amax < 0`
//! and NaN refused; the added [`StartError`]s; a NaN or −inf φ or a non-finite φ' ends
//! the search ([`Reason::NonFiniteValue`]); a doubling that overflows ends it ([`Reason::NonFiniteStep`]);
//! the report always carries φ(0); no `LineSearchWarning` (the [`Reason`] carries it). SciPy's
//! `_zoom` safeguards use the signed `a_hi - a_lo` and this port keeps that.
//!
//! # References
//!
//! - SciPy v1.16.3 (b9105ccc2237f57acb1060202cd77f6dd264fb34), `scipy/optimize/_linesearch.py`:
//!   `scalar_search_wolfe2`, `_zoom`, `_cubicmin`, `_quadmin`. SciPy's docstrings cite
//!   J. Nocedal and S. J. Wright, *Numerical Optimization*, 1999, pp. 59–61
//!   (`scalar_search_wolfe2`) and "Algorithm 3.6", p. 61 (`_zoom`); those are SciPy's citations,
//!   and the numbers are not translated to another edition here.

mod config;
mod interp;
mod state;

pub use config::{ConfigError, ZoomConfig};
pub use state::{Phase, Reason, StartError, Step, Termination, Zoom};
