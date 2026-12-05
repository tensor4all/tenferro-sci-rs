//! `scalar_search_wolfe2`: the SciPy-style driver around [`Zoom`].
//!
//! Ported from SciPy v1.16.3 (b9105ccc2237f57acb1060202cd77f6dd264fb34)
//! scipy/optimize/_linesearch.py (`scalar_search_wolfe2`; the vector form `line_search_wolfe2`
//! needs the `Vector` trait and is not provided). SciPy's docstring cites Wright and Nocedal,
//! *Numerical Optimization*, 1999, pp. 59–61. Deviations:
//!
//! - Invalid options are an error of the driver ([`Wolfe2Error`]), raised before anything is
//!   evaluated: `0 < c1 < c2 < 1` as `_check_c1_c2`, and `amax` NaN or negative (SciPy accepts
//!   both; its "could not find a solution ≤ amax" exit is therefore unreachable).
//! - `maxiter` is an option, SciPy's `maxiter` (default 10). The limit of the zoom phase is SciPy's
//!   hard-coded 10, that is 11 zoom trials.
//! - The report always carries `best`, the evaluation counts and φ(0): on the rounding exit SciPy
//!   returns `old_phi0` as its third value, here `phi0` is φ(0) in every outcome. `alpha` is `Some`
//!   exactly where SciPy returns a step.
//! - The start inputs of the core are checked ([`Zoom::start`]): non-finite φ(0), φ'(0) or first
//!   trial and a negative first trial are reported as [`Wolfe2Outcome::Error`]; SciPy has no such
//!   check, and for φ'(0) ≥ 0 it runs anyway, as does this driver.
//! - A NaN or −inf φ or a non-finite φ' ends the search with [`Reason::NonFiniteValue`] (SciPy does
//!   not inspect values; a +inf φ is a failed trial, as in SciPy), and a doubling that overflows with [`Reason::NonFiniteStep`]; `alpha` is `None` for both.

use super::driver::initial_step;
use super::more_thuente::Point;
use super::zoom::{ConfigError, Reason, StartError, Step, Zoom, ZoomConfig};

/// Options of [`scalar_search_wolfe2`]; the [`Default`] is SciPy's.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::Wolfe2Options;
///
/// let o = Wolfe2Options::default();
/// assert_eq!((o.c1, o.c2, o.amax, o.maxiter), (1e-4, 0.9, None, 10));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wolfe2Options {
    /// Parameter of the sufficient decrease condition; `0 < c1 < c2 < 1`.
    pub c1: f64,
    /// Parameter of the curvature condition; `0 < c1 < c2 < 1`.
    pub c2: f64,
    /// The largest step; `None` is no cap (`+inf`). NaN and negative values are refused.
    pub amax: Option<f64>,
    /// The number of bracketing iterations (SciPy's `maxiter`); 0 is valid.
    pub maxiter: usize,
}

impl Default for Wolfe2Options {
    fn default() -> Self {
        Self {
            c1: 1e-4,
            c2: 0.9,
            amax: None,
            maxiter: 10,
        }
    }
}

/// Why [`scalar_search_wolfe2`] refused its options.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::{scalar_search_wolfe2, Wolfe2Error, Wolfe2Options};
/// use tsci_optimize::linesearch::zoom::ConfigError;
///
/// let o = Wolfe2Options { c1: 0.9, c2: 0.9, ..Wolfe2Options::default() };
/// let e = scalar_search_wolfe2(|a| a, |_| 1.0, Some(0.0), None, Some(-1.0), &o, None).unwrap_err();
/// assert_eq!(e, Wolfe2Error::Config(ConfigError::InvalidWolfeParameters));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
pub enum Wolfe2Error {
    /// The options are not a valid [`ZoomConfig`].
    #[error(transparent)]
    Config(#[from] ConfigError),
}

/// How [`scalar_search_wolfe2`] ended.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::{scalar_search_wolfe2, Wolfe2Options, Wolfe2Outcome};
///
/// let rep = scalar_search_wolfe2(|a| (a - 5.0) * (a - 5.0), |a| 2.0 * (a - 5.0),
///     None, None, None, &Wolfe2Options::default(), None)?;
/// match rep.outcome {
///     Wolfe2Outcome::Converged | Wolfe2Outcome::MaxIterLastTrial => {}
///     Wolfe2Outcome::Failed(_) | Wolfe2Outcome::Error(_) => {}
/// }
/// # Ok::<(), tsci_optimize::linesearch::Wolfe2Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wolfe2Outcome {
    /// Strong Wolfe (and the extra condition) holds at `alpha`.
    Converged,
    /// The bracketing loop was exhausted: `alpha` is the last trial, untested (SciPy returns it
    /// with a "did not converge" warning). The step may be non-Wolfe (the last trial is never
    /// tested) and φ may be +inf; a caller that applies it must check.
    MaxIterLastTrial,
    /// The search ended without a step; `alpha` is `None`.
    Failed(Reason),
    /// The start was refused; nothing was requested.
    Error(StartError),
}

/// Result of [`scalar_search_wolfe2`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::{scalar_search_wolfe2, Wolfe2Options};
///
/// let rep = scalar_search_wolfe2(|a| (a - 5.0) * (a - 5.0), |a| 2.0 * (a - 5.0),
///     Some(25.0), None, Some(-10.0), &Wolfe2Options::default(), None)?;
/// assert_eq!(rep.phi0, 25.0);
/// assert!(rep.best.alpha >= 0.0);
/// # Ok::<(), tsci_optimize::linesearch::Wolfe2Error>(())
/// ```
///
/// Floats compare by bits: NaN equals the same NaN, `0.0 != -0.0`.
#[derive(Clone, Copy, Debug)]
pub struct Wolfe2Report {
    /// The step; `Some` exactly where SciPy returns a step (`Converged`, `MaxIterLastTrial`). After
    /// `MaxIterLastTrial` the step may be non-Wolfe (the last trial is never tested) and φ may be
    /// +inf; a caller that applies it must check.
    pub alpha: Option<f64>,
    /// SciPy's second return value: φ(`alpha`); φ(0) on the rounding exit; `None` where the zoom
    /// phase was exhausted.
    pub phi: Option<f64>,
    /// φ(0), in every outcome (SciPy returns `old_phi0` on the rounding exit).
    pub phi0: f64,
    /// SciPy's fourth return value: φ'(`alpha`), if it was requested.
    pub dphi: Option<f64>,
    /// The best point, see [`Termination`](crate::linesearch::zoom::Termination).
    pub best: Point,
    /// How the search ended.
    pub outcome: Wolfe2Outcome,
    /// Calls of φ, including φ(0) if the driver evaluated it (SciPy's counting).
    pub phi_evals: usize,
    /// Calls of φ', including φ'(0) if the driver evaluated it.
    pub dphi_evals: usize,
}

impl PartialEq for Wolfe2Report {
    fn eq(&self, other: &Self) -> bool {
        let bits = |x: Option<f64>| x.map(f64::to_bits);
        bits(self.alpha) == bits(other.alpha)
            && bits(self.phi) == bits(other.phi)
            && self.phi0.to_bits() == other.phi0.to_bits()
            && bits(self.dphi) == bits(other.dphi)
            && self.best.alpha.to_bits() == other.best.alpha.to_bits()
            && self.best.phi.to_bits() == other.best.phi.to_bits()
            && self.best.dphi.to_bits() == other.best.dphi.to_bits()
            && self.outcome == other.outcome
            && self.phi_evals == other.phi_evals
            && self.dphi_evals == other.dphi_evals
    }
}

/// Strong-Wolfe search for a step on the scalar functions `phi` and `dphi` (= φ'), with the
/// semantics of SciPy's `scalar_search_wolfe2`.
///
/// φ(0) and φ'(0) are evaluated if not given. If `old_phi0` is given and φ'(0) ≠ 0, the first
/// trial step is `min(1, 1.01 * 2 (φ(0) - old_phi0) / φ'(0))` (1 if negative), else 1, then capped
/// at `amax`. `extra_condition(alpha, phi)` is consulted at points satisfying the strong Wolfe
/// conditions and rejects them by returning `false`. There is no descent check, as in SciPy. A NaN
/// or −inf φ and a non-finite φ' end the search ([`Reason::NonFiniteValue`]); a +inf φ is a failed
/// trial. [`Reason::MaxIterLastTrial`] returns the last trial untested, whose φ may be +inf.
///
/// # Errors
///
/// [`Wolfe2Error::Config`] if the options are not a valid [`ZoomConfig`]
/// ([`ConfigError::InvalidWolfeParameters`], [`ConfigError::InvalidAmax`]). Problems of the start
/// values and of the search are not errors but outcomes of the report.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::{scalar_search_wolfe2, Wolfe2Options};
///
/// let phi = |a: f64| (a - 5.0) * (a - 5.0);
/// let dphi = |a: f64| 2.0 * (a - 5.0);
/// let rep = scalar_search_wolfe2(phi, dphi, Some(25.0), None, Some(-10.0),
///     &Wolfe2Options::default(), None)?;
/// assert_eq!(rep.phi0, 25.0);
/// # Ok::<(), tsci_optimize::linesearch::Wolfe2Error>(())
/// ```
pub fn scalar_search_wolfe2(
    mut phi: impl FnMut(f64) -> f64,
    mut dphi: impl FnMut(f64) -> f64,
    phi0: Option<f64>,
    old_phi0: Option<f64>,
    dphi0: Option<f64>,
    opts: &Wolfe2Options,
    extra_condition: Option<&mut dyn FnMut(f64, f64) -> bool>,
) -> Result<Wolfe2Report, Wolfe2Error> {
    let cfg = ZoomConfig::new(
        opts.c1,
        opts.c2,
        opts.amax.unwrap_or(f64::INFINITY),
        opts.maxiter,
    )?
    .with_extra_condition(extra_condition.is_some());
    let (mut phi_evals, mut dphi_evals) = (0, 0);
    let phi0 = phi0.unwrap_or_else(|| {
        phi_evals += 1;
        phi(0.0)
    });
    let dphi0 = dphi0.unwrap_or_else(|| {
        dphi_evals += 1;
        dphi(0.0)
    });
    let best = Point {
        alpha: 0.0,
        phi: phi0,
        dphi: dphi0,
    };
    let first = initial_step(phi0, old_phi0, dphi0);
    let (mut zoom, mut step) = match Zoom::start(&cfg, phi0, dphi0, first) {
        Ok(started) => started,
        Err(e) => {
            return Ok(Wolfe2Report {
                alpha: None,
                phi: None,
                phi0,
                dphi: None,
                best,
                outcome: Wolfe2Outcome::Error(e),
                phi_evals,
                dphi_evals,
            })
        }
    };
    let mut extra_condition = extra_condition;
    let term = loop {
        step = match step {
            Step::Phi { alpha } => zoom.tell_phi(&cfg, phi(alpha)),
            Step::Dphi { alpha } => zoom.tell_dphi(&cfg, dphi(alpha)),
            Step::ExtraCondition { point } => {
                // SciPy's callable takes (alpha, phi)
                let accept = extra_condition
                    .as_mut()
                    .is_none_or(|f| f(point.alpha, point.phi));
                zoom.tell_extra(&cfg, accept)
            }
            Step::Done(term) => break term,
        };
    };
    let returns_step = term.reason.returns_step();
    let outcome = match term.reason {
        Reason::Converged => Wolfe2Outcome::Converged,
        Reason::MaxIterLastTrial => Wolfe2Outcome::MaxIterLastTrial,
        other => Wolfe2Outcome::Failed(other),
    };
    Ok(Wolfe2Report {
        alpha: returns_step.then_some(term.alpha),
        // SciPy's second value: φ(alpha), or φ(0) on the rounding exit
        phi: (returns_step || term.reason == Reason::RoundingErrors).then_some(term.phi),
        phi0,
        dphi: if returns_step { term.dphi } else { None },
        best: term.best,
        outcome,
        phi_evals: phi_evals + term.phi_evals,
        dphi_evals: dphi_evals + term.dphi_evals,
    })
}
