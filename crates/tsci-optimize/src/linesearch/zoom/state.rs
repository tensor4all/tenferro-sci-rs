//! The zoom line search as an ask/tell state machine.
//!
//! Ported from SciPy v1.16.3 (b9105ccc2237f57acb1060202cd77f6dd264fb34)
//! scipy/optimize/_linesearch.py, `scalar_search_wolfe2` (the bracketing loop) and `_zoom`.
//! Deviations:
//!
//! - Inversion of control: SciPy's callbacks `phi`, `derphi` and `extra_condition` become the
//!   requests [`Step::Phi`], [`Step::Dphi`] and [`Step::ExtraCondition`], answered by
//!   [`Zoom::tell_phi`], [`Zoom::tell_dphi`] and [`Zoom::tell_extra`]. A tell that does not answer
//!   the pending request is a no-op that returns the pending step.
//! - [`Zoom::start`] takes φ(0), φ'(0) and the first trial as inputs and evaluates nothing; it
//!   rejects non-finite inputs ([`StartError::NonFiniteStart`]) and a negative step
//!   ([`StartError::NegativeStep`]). There is no descent check, as in SciPy: for φ'(0) ≥ 0 the
//!   search runs anyway.
//! - A NaN or −inf φ and a non-finite φ' end the search with [`Reason::NonFiniteValue`]; SciPy does
//!   not inspect values (a NaN passes every `>` test as false). A +inf φ is a failed trial, as in
//!   SciPy: it fails the sufficient-decrease test and `a_hi` takes the trial.
//! - The doubling of the bracketing step overflowing ends the search with
//!   [`Reason::NonFiniteStep`]; SciPy would evaluate φ(inf).
//! - Every termination reports `best`, the point SciPy's algorithm keeps as its low end; `pending`,
//!   `phase` and `bracket` expose the state. They are additions.
//! - SciPy's "could not find a solution ≤ amax" exit is unreachable: the configuration refuses
//!   `amax < 0`, and for `amax ≥ 0` that branch is dead (`alpha1` is capped at `amax`, and `alpha0`
//!   only takes earlier values of `alpha1`).
//! - SciPy's `LineSearchWarning`s are the [`Reason`]s. On the rounding exit SciPy returns
//!   `old_phi0` where it returns φ(0) elsewhere; the report of `scalar_search_wolfe2` always carries φ(0).
//!
//! `_zoom`'s safeguards use the signed `dalpha = a_hi - a_lo`; this port keeps that (for
//! `dalpha < 0` they reject only points beyond the bracket widened by 20%, or 10%).

use super::config::ZoomConfig;
use super::interp::{cubicmin, quadmin};
use crate::linesearch::Point;

/// The next thing the search needs.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::zoom::{Step, Zoom, ZoomConfig};
///
/// let (_, step) = Zoom::start(&ZoomConfig::DEFAULT, 1.0, -1.0, 1.0)?;
/// match step {
///     Step::Phi { alpha } => assert!(alpha > 0.0),
///     Step::Dphi { .. } | Step::ExtraCondition { .. } | Step::Done(_) => {}
/// }
/// # Ok::<(), tsci_optimize::linesearch::zoom::StartError>(())
/// ```
///
/// Floats compare by bits: NaN equals the same NaN, `0.0 != -0.0`.
#[derive(Clone, Copy, Debug)]
pub enum Step {
    /// Evaluate φ at `alpha`; answer with [`Zoom::tell_phi`].
    Phi {
        /// The trial step.
        alpha: f64,
    },
    /// Evaluate φ' at the same `alpha` as the preceding [`Step::Phi`]; answer with [`Zoom::tell_dphi`].
    /// Asked only where SciPy asks: after φ passed the sufficient-decrease/increase test.
    Dphi {
        /// The trial step (equal to that of the preceding `Phi`).
        alpha: f64,
    },
    /// Only if [`ZoomConfig::extra_condition`]: accept or reject the strong-Wolfe point `point`;
    /// answer with [`Zoom::tell_extra`].
    ExtraCondition {
        /// The strong-Wolfe point offered to the caller.
        point: Point,
    },
    /// The search ended.
    Done(Termination),
}

impl PartialEq for Step {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Step::Phi { alpha: a }, Step::Phi { alpha: b })
            | (Step::Dphi { alpha: a }, Step::Dphi { alpha: b }) => bits_eq(*a, *b),
            (Step::ExtraCondition { point: p }, Step::ExtraCondition { point: q }) => {
                point_bits_eq(p, q)
            }
            (Step::Done(s), Step::Done(t)) => s == t,
            _ => false,
        }
    }
}

fn bits_eq(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

fn point_bits_eq(p: &Point, q: &Point) -> bool {
    bits_eq(p.alpha, q.alpha) && bits_eq(p.phi, q.phi) && bits_eq(p.dphi, q.dphi)
}

/// Why a search ended.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::zoom::Reason;
///
/// assert!(Reason::Converged.is_converged());
/// assert!(!Reason::MaxIterLastTrial.is_converged());
/// assert!(Reason::MaxIterLastTrial.returns_step() && !Reason::ZoomMaxIter.returns_step());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// Strong Wolfe (and the extra condition, if asked) holds at `alpha`; `dphi` is `Some`.
    Converged,
    /// The bracketing loop was exhausted: `alpha` is the last trial, φ evaluated there but never
    /// tested, `dphi = None`. SciPy returns it with "did not converge". Not a Wolfe step. The
    /// untested `phi` may be +inf; a caller that applies the step must check.
    MaxIterLastTrial,
    /// `_zoom` was exhausted after 11 trials; SciPy returns `None`. `alpha`, `phi`, `dphi` are the
    /// last zoom trial.
    ZoomMaxIter,
    /// The trial step is 0 (after φ(0) was evaluated at it, as in SciPy): rounding errors prevent
    /// progress.
    RoundingErrors,
    /// The next bracketing step `2 * alpha` overflowed (`amax = +inf` and `maxiter` of 1024 or
    /// more); `alpha` is the last finite trial.
    NonFiniteStep,
    /// φ at the last request is NaN or −inf, or φ' is NaN or infinite (a +inf φ is a failed trial,
    /// not this); `best` is the last finite best, `alpha`, `phi`, `dphi` the offending trial.
    NonFiniteValue,
}

impl Reason {
    /// Whether the search found a strong-Wolfe step.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::zoom::Reason;
    ///
    /// assert!(Reason::Converged.is_converged());
    /// assert!(!Reason::NonFiniteValue.is_converged());
    /// ```
    pub fn is_converged(&self) -> bool {
        matches!(self, Reason::Converged)
    }

    /// Whether SciPy returns a step (`Converged` and `MaxIterLastTrial`; the latter with a warning).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::zoom::Reason;
    ///
    /// assert!(Reason::Converged.returns_step() && Reason::MaxIterLastTrial.returns_step());
    /// assert!(!Reason::RoundingErrors.returns_step());
    /// ```
    pub fn returns_step(&self) -> bool {
        matches!(self, Reason::Converged | Reason::MaxIterLastTrial)
    }
}

/// The final state of a search.
///
/// `best` is the point SciPy's algorithm keeps as its low end, with φ': in the bracketing phase the
/// last accepted trial (initially `(0, φ(0), φ'(0))`), in the zoom phase `(a_lo, φ_lo, φ'_lo)`. It
/// satisfies `best.phi <= φ(0) + c1 * best.alpha * φ'(0)` and `best.phi <= φ(0)`.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::zoom::{Reason, Termination};
/// use tsci_optimize::linesearch::Point;
///
/// let t = Termination {
///     reason: Reason::Converged,
///     alpha: 1.0,
///     phi: 16.0,
///     dphi: Some(-8.0),
///     phi_evals: 1,
///     dphi_evals: 1,
///     best: Point { alpha: 0.0, phi: 25.0, dphi: -10.0 },
/// };
/// assert!(t.reason.is_converged() && t.dphi.is_some());
/// ```
///
/// Floats compare by bits: NaN equals the same NaN, `0.0 != -0.0`. So a `Done` that ended on a NaN
/// φ equals itself:
///
/// ```
/// use tsci_optimize::linesearch::zoom::{Reason, Termination};
/// use tsci_optimize::linesearch::Point;
///
/// let t = Termination {
///     reason: Reason::NonFiniteValue,
///     alpha: 2.0,
///     phi: f64::NAN,
///     dphi: None,
///     phi_evals: 2,
///     dphi_evals: 1,
///     best: Point { alpha: 1.0, phi: -1.0, dphi: -1.0 },
/// };
/// assert_eq!(t, t);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Termination {
    /// Why the search ended.
    pub reason: Reason,
    /// The returned or last trial step.
    pub alpha: f64,
    /// φ(`alpha`).
    pub phi: f64,
    /// φ'(`alpha`), if it was requested.
    pub dphi: Option<f64>,
    /// Answered [`Step::Phi`] requests (φ(0) is not included).
    pub phi_evals: usize,
    /// Answered [`Step::Dphi`] requests (φ'(0) is not included).
    pub dphi_evals: usize,
    /// The best point, see above.
    pub best: Point,
}

impl PartialEq for Termination {
    fn eq(&self, other: &Self) -> bool {
        self.reason == other.reason
            && bits_eq(self.alpha, other.alpha)
            && bits_eq(self.phi, other.phi)
            && self.dphi.map(f64::to_bits) == other.dphi.map(f64::to_bits)
            && self.phi_evals == other.phi_evals
            && self.dphi_evals == other.dphi_evals
            && point_bits_eq(&self.best, &other.best)
    }
}

/// Why [`Zoom::start`] refused its inputs.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::zoom::{StartError, Zoom, ZoomConfig};
///
/// let cfg = ZoomConfig::DEFAULT;
/// assert_eq!(Zoom::start(&cfg, f64::NAN, -1.0, 1.0).err(), Some(StartError::NonFiniteStart));
/// assert_eq!(Zoom::start(&cfg, 1.0, -1.0, -0.5).err(), Some(StartError::NegativeStep));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StartError {
    /// `phi0`, `dphi0` or `alpha1` is NaN or infinite. A documented addition: SciPy has no such check.
    #[error("phi0, dphi0 and alpha1 must be finite")]
    NonFiniteStart,
    /// `alpha1 < 0`. (A `<` comparison, so `-0.0` is accepted: SciPy's initial step is `-0.0` when
    /// `phi0 == old_phi0`.) SciPy maps a negative computed first trial to 1 before this point.
    #[error("alpha1 must not be negative")]
    NegativeStep,
}

/// Which phase the search is in.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::zoom::{Phase, Zoom, ZoomConfig};
///
/// let (zoom, _) = Zoom::start(&ZoomConfig::DEFAULT, 1.0, -1.0, 1.0)?;
/// assert!(matches!(zoom.phase(), Phase::Bracketing | Phase::Zoom));
/// # Ok::<(), tsci_optimize::linesearch::zoom::StartError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// The bracketing loop of `scalar_search_wolfe2`: the step doubles until a bracket is found.
    Bracketing,
    /// `_zoom`: the bracket `[a_lo, a_hi]` is shrunk.
    Zoom,
}

/// The zoom search (SciPy's `scalar_search_wolfe2` and `_zoom`) for a step satisfying the strong
/// Wolfe conditions on φ(α), as an ask/tell state machine. Plain data, `Copy`, no allocation.
///
/// The configuration is not stored; pass the same [`ZoomConfig`] to every call.
///
/// # Use
///
/// [`start`](Self::start) returns the first request. Answer each request with the matching tell
/// until a [`Step::Done`] comes back. φ' is requested only where SciPy requests it, so the
/// evaluation counts are SciPy's: a caller that obtains φ and φ' together (a vector problem) may
/// keep φ' from the φ evaluation and answer [`Step::Dphi`] from that cache; the counts reported in
/// [`Termination`] remain the request counts.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::zoom::{Step, Zoom, ZoomConfig};
///
/// let cfg = ZoomConfig::DEFAULT;
/// let phi = |a: f64| (a - 5.0) * (a - 5.0);
/// let dphi = |a: f64| 2.0 * (a - 5.0);
/// let (mut zoom, mut step) = Zoom::start(&cfg, phi(0.0), dphi(0.0), 1.0)?;
/// let mut requests = 0;
/// while !matches!(step, Step::Done(_)) && requests < 100 {
///     requests += 1;
///     step = match step {
///         Step::Phi { alpha } => zoom.tell_phi(&cfg, phi(alpha)),
///         Step::Dphi { alpha } => zoom.tell_dphi(&cfg, dphi(alpha)),
///         Step::ExtraCondition { .. } => zoom.tell_extra(&cfg, true),
///         Step::Done(_) => break,
///     };
/// }
/// // φ(1) = 16 and φ'(1) = -8 satisfy the strong Wolfe conditions at once
/// let Step::Done(t) = step else { panic!("not done") };
/// assert!(t.reason.is_converged());
/// let d = t.dphi.expect("φ' at the step");
/// assert!(t.phi <= phi(0.0) + 1e-4 * t.alpha * dphi(0.0) && d.abs() <= -0.9 * dphi(0.0));
/// assert_eq!(zoom.pending(), step);
/// # Ok::<(), tsci_optimize::linesearch::zoom::StartError>(())
/// ```
///
/// `Zoom` is not `PartialEq`: its fields not yet in use hold NaN. Compare [`Zoom::pending`] and
/// [`Zoom::best`] instead.
#[derive(Clone, Copy, Debug)]
pub struct Zoom {
    phase: Phase,
    pending: Step,
    best: Point,
    phi0: f64,
    dphi0: f64,
    // The bracketing loop: `alpha0`, `phi_a0`, `dphi_a0` are the previous trial and `i` is the index
    // of the loop iteration the trial in flight belongs to.
    alpha0: f64,
    phi_a0: f64,
    dphi_a0: f64,
    i: usize,
    // `_zoom`: the bracket, the previous-but-one point for the cubic, and the trial counter.
    a_lo: f64,
    a_hi: f64,
    phi_lo: f64,
    phi_hi: f64,
    dphi_lo: f64,
    a_rec: f64,
    phi_rec: f64,
    j: usize,
    // The trial in flight (SciPy's `alpha1` while bracketing, `a_j` in the zoom phase) and its values.
    trial: f64,
    phi_t: f64,
    dphi_t: f64,
    phi_evals: usize,
    dphi_evals: usize,
}

impl Zoom {
    /// Starts a search from φ(0) = `phi0`, φ'(0) = `dphi0` and the first trial `alpha1`.
    ///
    /// `alpha1` is the first trial before the cap at `cfg.amax()`; `scalar_search_wolfe2` passes
    /// SciPy's choice, `min(1, 1.01 * 2 (φ(0) - old_φ(0)) / φ'(0))` (1 if negative or unknown).
    /// The first request is `Step::Phi { alpha: min(alpha1, amax) }`; nothing is evaluated here.
    /// There is no descent check (SciPy has none).
    ///
    /// # Errors
    ///
    /// - [`StartError::NonFiniteStart`] if `phi0`, `dphi0` or `alpha1` is NaN or infinite,
    /// - [`StartError::NegativeStep`] if `alpha1 < 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::zoom::{StartError, Zoom, ZoomConfig};
    ///
    /// assert!(Zoom::start(&ZoomConfig::DEFAULT, 25.0, -10.0, 1.0).is_ok());
    /// assert_eq!(Zoom::start(&ZoomConfig::DEFAULT, 25.0, f64::INFINITY, 1.0).err(),
    ///            Some(StartError::NonFiniteStart));
    /// ```
    pub fn start(
        cfg: &ZoomConfig,
        phi0: f64,
        dphi0: f64,
        alpha1: f64,
    ) -> Result<(Zoom, Step), StartError> {
        if !(phi0.is_finite() && dphi0.is_finite() && alpha1.is_finite()) {
            return Err(StartError::NonFiniteStart);
        }
        if alpha1 < 0.0 {
            return Err(StartError::NegativeStep);
        }
        let trial = if cfg.amax() < alpha1 {
            cfg.amax()
        } else {
            alpha1
        };
        let best = Point {
            alpha: 0.0,
            phi: phi0,
            dphi: dphi0,
        };
        let zoom = Zoom {
            phase: Phase::Bracketing,
            pending: Step::Phi { alpha: trial },
            best,
            phi0,
            dphi0,
            alpha0: 0.0,
            phi_a0: phi0,
            dphi_a0: dphi0,
            i: 0,
            a_lo: f64::NAN,
            a_hi: f64::NAN,
            phi_lo: f64::NAN,
            phi_hi: f64::NAN,
            dphi_lo: f64::NAN,
            a_rec: 0.0,
            phi_rec: phi0,
            j: 0,
            trial,
            phi_t: f64::NAN,
            dphi_t: f64::NAN,
            phi_evals: 0,
            dphi_evals: 0,
        };
        Ok((zoom, Step::Phi { alpha: trial }))
    }

    /// The outstanding request, or `Done` once the search has ended.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::zoom::{Zoom, ZoomConfig};
    ///
    /// let (zoom, step) = Zoom::start(&ZoomConfig::DEFAULT, 25.0, -10.0, 1.0)?;
    /// assert_eq!(zoom.pending(), step);
    /// # Ok::<(), tsci_optimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn pending(&self) -> Step {
        self.pending
    }

    /// The best point so far, see [`Termination`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::zoom::{Zoom, ZoomConfig};
    ///
    /// let (zoom, _) = Zoom::start(&ZoomConfig::DEFAULT, 25.0, -10.0, 1.0)?;
    /// assert_eq!((zoom.best().alpha, zoom.best().phi, zoom.best().dphi), (0.0, 25.0, -10.0));
    /// # Ok::<(), tsci_optimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn best(&self) -> Point {
        self.best
    }

    /// The current phase.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::zoom::{Phase, Zoom, ZoomConfig};
    ///
    /// let (zoom, _) = Zoom::start(&ZoomConfig::DEFAULT, 25.0, -10.0, 1.0)?;
    /// assert!(matches!(zoom.phase(), Phase::Bracketing | Phase::Zoom));
    /// # Ok::<(), tsci_optimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// `(a_lo, a_hi)` in [`Phase::Zoom`] (not sorted: `a_hi < a_lo` is possible), else `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::zoom::{Phase, Zoom, ZoomConfig};
    ///
    /// let (zoom, _) = Zoom::start(&ZoomConfig::DEFAULT, 25.0, -10.0, 1.0)?;
    /// assert_eq!(zoom.phase() == Phase::Zoom, zoom.bracket().is_some());
    /// # Ok::<(), tsci_optimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn bracket(&self) -> Option<(f64, f64)> {
        match self.phase {
            Phase::Bracketing => None,
            Phase::Zoom => Some((self.a_lo, self.a_hi)),
        }
    }

    /// Answers a [`Step::Phi`] request with φ at its `alpha`; returns the next request.
    ///
    /// A NaN or −inf `phi` ends the search with [`Reason::NonFiniteValue`]; a +inf `phi` is a failed
    /// trial (the sufficient-decrease test fails). If `Phi` is not the pending request the state is untouched and the pending step is returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::zoom::{Step, Zoom, ZoomConfig};
    ///
    /// let cfg = ZoomConfig::DEFAULT;
    /// let (mut zoom, step) = Zoom::start(&cfg, 25.0, -10.0, 1.0)?;
    /// if let Step::Phi { alpha } = step {
    ///     let next = zoom.tell_phi(&cfg, (alpha - 5.0) * (alpha - 5.0));
    ///     assert_eq!(zoom.pending(), next);
    /// }
    /// # Ok::<(), tsci_optimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn tell_phi(&mut self, cfg: &ZoomConfig, phi: f64) -> Step {
        if !matches!(self.pending, Step::Phi { .. }) {
            return self.pending;
        }
        self.phi_evals += 1;
        // +inf is a failed trial and flows through the comparisons; NaN and -inf end the search.
        if phi.is_nan() || phi == f64::NEG_INFINITY {
            return self.finish(Reason::NonFiniteValue, self.trial, phi, None);
        }
        self.phi_t = phi;
        let step = match self.phase {
            Phase::Bracketing => self.bracketing_phi(cfg),
            Phase::Zoom => self.zoom_phi(cfg),
        };
        self.pending = step;
        step
    }

    /// Answers a [`Step::Dphi`] request with φ' at its `alpha`; returns the next request.
    ///
    /// A non-finite `dphi` ends the search with [`Reason::NonFiniteValue`]. If `Dphi` is not the
    /// pending request the state is untouched and the pending step is returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::zoom::{Zoom, ZoomConfig};
    ///
    /// let cfg = ZoomConfig::DEFAULT;
    /// let (mut zoom, step) = Zoom::start(&cfg, 25.0, -10.0, 1.0)?;
    /// // no Dphi is pending right after start: the tell changes nothing
    /// if !matches!(step, tsci_optimize::linesearch::zoom::Step::Dphi { .. }) {
    ///     assert_eq!(zoom.tell_dphi(&cfg, -8.0), step);
    /// }
    /// # Ok::<(), tsci_optimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn tell_dphi(&mut self, cfg: &ZoomConfig, dphi: f64) -> Step {
        if !matches!(self.pending, Step::Dphi { .. }) {
            return self.pending;
        }
        self.dphi_evals += 1;
        if !dphi.is_finite() {
            return self.finish(Reason::NonFiniteValue, self.trial, self.phi_t, Some(dphi));
        }
        self.dphi_t = dphi;
        // SciPy: `abs(derphi) <= -c2 * derphi0`, then the extra condition.
        let step = if dphi.abs() <= -cfg.c2() * self.dphi0 {
            if cfg.extra_condition() {
                Step::ExtraCondition {
                    point: Point {
                        alpha: self.trial,
                        phi: self.phi_t,
                        dphi,
                    },
                }
            } else {
                self.finish(Reason::Converged, self.trial, self.phi_t, Some(dphi))
            }
        } else {
            self.after_curvature(cfg)
        };
        self.pending = step;
        step
    }

    /// Answers a [`Step::ExtraCondition`] request: `accept = true` accepts the strong-Wolfe point,
    /// `false` rejects it and the search goes on. If `ExtraCondition` is not the pending request
    /// the state is untouched and the pending step is returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::zoom::{Step, Zoom, ZoomConfig};
    ///
    /// let cfg = ZoomConfig::DEFAULT.with_extra_condition(true);
    /// let (mut zoom, step) = Zoom::start(&cfg, 25.0, -10.0, 1.0)?;
    /// if !matches!(step, Step::ExtraCondition { .. }) {
    ///     assert_eq!(zoom.tell_extra(&cfg, true), step);
    /// }
    /// # Ok::<(), tsci_optimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn tell_extra(&mut self, cfg: &ZoomConfig, accept: bool) -> Step {
        if !matches!(self.pending, Step::ExtraCondition { .. }) {
            return self.pending;
        }
        let step = if accept {
            self.finish(Reason::Converged, self.trial, self.phi_t, Some(self.dphi_t))
        } else {
            self.after_curvature(cfg)
        };
        self.pending = step;
        step
    }

    /// Ends the search; `best` and the counts are the current ones.
    fn finish(&mut self, reason: Reason, alpha: f64, phi: f64, dphi: Option<f64>) -> Step {
        let done = Step::Done(Termination {
            reason,
            alpha,
            phi,
            dphi,
            phi_evals: self.phi_evals,
            dphi_evals: self.dphi_evals,
            best: self.best,
        });
        self.pending = done;
        done
    }

    /// The bracketing loop after φ(alpha1) arrived (`self.trial`, `self.phi_t`).
    fn bracketing_phi(&mut self, cfg: &ZoomConfig) -> Step {
        let (alpha1, phi_a1) = (self.trial, self.phi_t);
        // `for i in range(maxiter)` exhausted: the last trial is returned untested.
        if self.i >= cfg.maxiter() {
            return self.finish(Reason::MaxIterLastTrial, alpha1, phi_a1, None);
        }
        if alpha1 == 0.0 {
            return self.finish(Reason::RoundingErrors, alpha1, self.phi0, None);
        }
        if phi_a1 > self.phi0 + cfg.c1() * alpha1 * self.dphi0
            || (phi_a1 >= self.phi_a0 && self.i > 0)
        {
            // `_zoom(alpha0, alpha1, phi_a0, phi_a1, derphi_a0, ...)`; `best` is already
            // (alpha0, phi_a0, derphi_a0).
            return self.enter_zoom((self.alpha0, alpha1), (self.phi_a0, phi_a1), self.dphi_a0);
        }
        Step::Dphi { alpha: alpha1 }
    }

    /// What follows a φ' that satisfied the curvature test but was rejected by the extra condition,
    /// or did not satisfy it: `derphi >= 0` enters the zoom phase, else the step doubles. In the zoom
    /// phase the bracket is updated.
    fn after_curvature(&mut self, cfg: &ZoomConfig) -> Step {
        match self.phase {
            Phase::Bracketing => self.bracketing_after_curvature(cfg),
            Phase::Zoom => self.zoom_after_curvature(),
        }
    }

    fn bracketing_after_curvature(&mut self, cfg: &ZoomConfig) -> Step {
        let (alpha1, phi_a1, dphi_a1) = (self.trial, self.phi_t, self.dphi_t);
        // The last trial answered with a φ' that did not end the phase (also the low end of the
        // zoom bracket below).
        self.best = Point {
            alpha: alpha1,
            phi: phi_a1,
            dphi: dphi_a1,
        };
        if dphi_a1 >= 0.0 {
            // `_zoom(alpha1, alpha0, phi_a1, phi_a0, derphi_a1, ...)`
            return self.enter_zoom((alpha1, self.alpha0), (phi_a1, self.phi_a0), dphi_a1);
        }
        let doubled = 2.0 * alpha1;
        let alpha2 = if cfg.amax() < doubled {
            cfg.amax()
        } else {
            doubled
        };
        if !alpha2.is_finite() {
            return self.finish(Reason::NonFiniteStep, alpha1, phi_a1, Some(dphi_a1));
        }
        self.alpha0 = alpha1;
        self.phi_a0 = phi_a1;
        self.dphi_a0 = dphi_a1;
        self.trial = alpha2;
        self.i += 1;
        Step::Phi { alpha: alpha2 }
    }

    /// Starts `_zoom` with `(a_lo, a_hi)`, `(phi_lo, phi_hi)` and `derphi_lo`, and returns its
    /// first trial.
    fn enter_zoom(&mut self, a: (f64, f64), phi: (f64, f64), dphi_lo: f64) -> Step {
        self.phase = Phase::Zoom;
        (self.a_lo, self.a_hi) = a;
        (self.phi_lo, self.phi_hi) = phi;
        self.dphi_lo = dphi_lo;
        self.a_rec = 0.0;
        self.phi_rec = self.phi0;
        self.j = 0;
        self.next_zoom_trial()
    }

    /// The next trial of `_zoom`: cubic (not on the first), quadratic, or bisection.
    fn next_zoom_trial(&mut self) -> Step {
        let dalpha = self.a_hi - self.a_lo;
        let (a, b) = if dalpha < 0.0 {
            (self.a_hi, self.a_lo)
        } else {
            (self.a_lo, self.a_hi)
        };
        let cchk = 0.2 * dalpha;
        let cubic = if self.j > 0 {
            cubicmin(
                self.a_lo,
                self.phi_lo,
                self.dphi_lo,
                self.a_hi,
                self.phi_hi,
                self.a_rec,
                self.phi_rec,
            )
            .filter(|&x| x <= b - cchk && x >= a + cchk)
        } else {
            None
        };
        let a_j = match cubic {
            Some(x) => x,
            None => {
                let qchk = 0.1 * dalpha;
                quadmin(self.a_lo, self.phi_lo, self.dphi_lo, self.a_hi, self.phi_hi)
                    .filter(|&x| x <= b - qchk && x >= a + qchk)
                    .unwrap_or(self.a_lo + 0.5 * dalpha)
            }
        };
        self.trial = a_j;
        Step::Phi { alpha: a_j }
    }

    /// `_zoom` after φ(a_j) arrived.
    fn zoom_phi(&mut self, cfg: &ZoomConfig) -> Step {
        let (a_j, phi_aj) = (self.trial, self.phi_t);
        if phi_aj > self.phi0 + cfg.c1() * a_j * self.dphi0 || phi_aj >= self.phi_lo {
            self.a_rec = self.a_hi;
            self.phi_rec = self.phi_hi;
            self.a_hi = a_j;
            self.phi_hi = phi_aj;
            return self.zoom_next(a_j, phi_aj, None);
        }
        Step::Dphi { alpha: a_j }
    }

    /// `_zoom` after the φ' of a trial that did not end the search.
    fn zoom_after_curvature(&mut self) -> Step {
        let (a_j, phi_aj, dphi_aj) = (self.trial, self.phi_t, self.dphi_t);
        if dphi_aj * (self.a_hi - self.a_lo) >= 0.0 {
            self.a_rec = self.a_hi;
            self.phi_rec = self.phi_hi;
            self.a_hi = self.a_lo;
            self.phi_hi = self.phi_lo;
        } else {
            self.a_rec = self.a_lo;
            self.phi_rec = self.phi_lo;
        }
        self.a_lo = a_j;
        self.phi_lo = phi_aj;
        self.dphi_lo = dphi_aj;
        self.best = Point {
            alpha: a_j,
            phi: phi_aj,
            dphi: dphi_aj,
        };
        self.zoom_next(a_j, phi_aj, Some(dphi_aj))
    }

    /// `i += 1; if i > maxiter: fail`, else the next trial.
    fn zoom_next(&mut self, a_j: f64, phi_aj: f64, dphi_aj: Option<f64>) -> Step {
        self.j += 1;
        if self.j > ZOOM_MAXITER {
            return self.finish(Reason::ZoomMaxIter, a_j, phi_aj, dphi_aj);
        }
        self.next_zoom_trial()
    }
}

/// `_zoom`'s hard-coded `maxiter`: the search ends once the counter exceeds it, after 11 trials.
const ZOOM_MAXITER: usize = 10;
