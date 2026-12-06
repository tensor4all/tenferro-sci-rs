//! Resumable Polak–Ribière+ conjugate-gradient iteration.
//!
//! Semantics follow SciPy 1.16.3 scipy/optimize/_optimize.py::_minimize_cg and
//! _line_search_wolfe12 (commit b9105ccc2237f57acb1060202cd77f6dd264fb34). The Rust
//! implementation is independent. See the parent module for the mapping and deviations.

use super::CgConfig;
use crate::linesearch::zoom::{
    Reason as ZoomReason, Step as ZoomStep, Termination as ZoomTermination, Zoom,
};
use crate::linesearch::{
    initial_step, MoreThuente, Reason as Wolfe1Reason, Step as Wolfe1Step, Wolfe1Next,
    Wolfe1Trials, WOLFE1_MAXITER,
};
use crate::Vector;

/// Why conjugate gradient stopped.
///
/// # Examples
///
/// ~~~
/// use tsci_optimize::cg::Termination;
/// assert_eq!(Termination::GradTol, Termination::GradTol);
/// ~~~
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    /// The infinity norm of the gradient is at most gtol.
    GradTol,
    /// The configured number of accepted iterations was reached.
    MaxIter,
    /// Neither strong-Wolfe search returned an acceptable step.
    LineSearchFailed,
    /// An objective value, gradient, or required search scalar was non-finite.
    NonFiniteValue,
}

/// Which callback results the next ask requires.
///
/// Wolfe1 requests both fields. Wolfe2 requests the objective first and requests the gradient
/// only after sufficient decrease. This distinction supports SciPy-compatible counters and
/// split/numerical callbacks.
///
/// # Examples
///
/// ~~~
/// use tsci_optimize::cg::EvaluationNeeds;
/// assert!(EvaluationNeeds::BOTH.value() && EvaluationNeeds::BOTH.gradient());
/// ~~~
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvaluationNeeds {
    value: bool,
    gradient: bool,
}

impl EvaluationNeeds {
    /// Both objective and gradient are required.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::EvaluationNeeds;
    /// assert!(EvaluationNeeds::BOTH.value());
    /// ~~~
    pub const BOTH: Self = Self {
        value: true,
        gradient: true,
    };
    const VALUE: Self = Self {
        value: true,
        gradient: false,
    };
    const GRADIENT: Self = Self {
        value: false,
        gradient: true,
    };

    /// Whether the objective value is requested.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::EvaluationNeeds;
    /// assert!(EvaluationNeeds::BOTH.value());
    /// ~~~
    pub const fn value(self) -> bool {
        self.value
    }
    /// Whether the gradient is requested.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::EvaluationNeeds;
    /// assert!(EvaluationNeeds::BOTH.gradient());
    /// ~~~
    pub const fn gradient(self) -> bool {
        self.gradient
    }
}

/// What a CgState asks the caller to do.
///
/// # Examples
///
/// ~~~
/// use tsci_optimize::cg::{CgConfig, CgState, Step};
/// let state = CgState::new(&CgConfig::scipy_default(1), &mut (), vec![2.0]);
/// assert!(matches!(state.ask(), Step::Evaluate { x } if x == &vec![2.0]));
/// ~~~
#[derive(Clone, Copy, Debug)]
pub enum Step<'a, V> {
    /// Evaluate the fields returned by CgState::needs at x, then call CgState::tell.
    Evaluate { x: &'a V },
    /// The iteration has ended.
    Converged(Termination),
}

#[derive(Clone, Debug)]
enum Search {
    None,
    Wolfe1 {
        ls: MoreThuente,
        trials: Wolfe1Trials,
    },
    Wolfe2 {
        ls: Zoom,
    },
}

/// SciPy 1.16.3 nonlinear conjugate gradient in resumable ask/tell form.
///
/// # Examples
///
/// ~~~
/// use tsci_optimize::cg::{CgConfig, CgState, Step, Termination};
/// let cfg = CgConfig::scipy_default(1);
/// let mut state = CgState::new(&cfg, &mut (), vec![2.0]);
/// loop {
///     match state.ask() {
///         Step::Evaluate { x } => state.tell(&cfg, &mut (), 0.5 * x[0] * x[0], &vec![x[0]]),
///         Step::Converged(reason) => {
///             assert_eq!(reason, Termination::GradTol);
///             break;
///         }
///     }
/// }
/// ~~~
#[derive(Clone, Debug)]
pub struct CgState<V> {
    x: V,
    f: f64,
    g: V,
    p: V,
    p_next: V,
    y: V,
    x_trial: V,
    x_eval: V,
    g_eval: V,
    compare: V,
    f_eval: f64,
    f_known: bool,
    g_known: bool,
    f_counted: bool,
    g_counted: bool,
    initialized: bool,
    need: EvaluationNeeds,
    search: Search,
    gd0: f64,
    f_old: f64,
    next_ready: bool,
    iterations: usize,
    searches: usize,
    nfev: usize,
    njev: usize,
    wolfe2_calls: usize,
    extra_checks: usize,
    extra_rejections: usize,
    pending_accept: Option<f64>,
    terminated: Option<Termination>,
}

impl<V: Vector> CgState<V> {
    /// Creates an unevaluated state at x0.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState};
    /// let state = CgState::new(&CgConfig::scipy_default(2), &mut (), vec![1.0, -1.0]);
    /// assert_eq!(state.iterations(), 0);
    /// ~~~
    pub fn new(_cfg: &CgConfig, ctx: &mut V::Ctx, x0: V) -> Self {
        let finite_start = x0.norm_inf(ctx).is_finite();
        Self {
            x: x0.clone(),
            f: f64::NAN,
            g: x0.clone(),
            p: x0.clone(),
            p_next: x0.clone(),
            y: x0.clone(),
            x_trial: x0.clone(),
            x_eval: x0.clone(),
            g_eval: x0.clone(),
            compare: x0.clone(),
            f_eval: f64::NAN,
            f_known: false,
            g_known: false,
            f_counted: false,
            g_counted: false,
            initialized: false,
            need: EvaluationNeeds::BOTH,
            search: Search::None,
            gd0: f64::NAN,
            f_old: f64::NAN,
            next_ready: false,
            iterations: 0,
            searches: 0,
            nfev: 0,
            njev: 0,
            wolfe2_calls: 0,
            extra_checks: 0,
            extra_rejections: 0,
            pending_accept: None,
            terminated: (!finite_start).then_some(Termination::NonFiniteValue),
        }
    }

    /// Returns the next requested point, or the termination reason.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState, Step};
    /// let state = CgState::new(&CgConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert!(matches!(state.ask(), Step::Evaluate { .. }));
    /// ~~~
    pub fn ask(&self) -> Step<'_, V> {
        match self.terminated {
            Some(reason) => Step::Converged(reason),
            None => Step::Evaluate { x: &self.x_trial },
        }
    }

    /// Returns the objective and gradient fields requested by the current ask.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState, EvaluationNeeds};
    /// let state = CgState::new(&CgConfig::scipy_default(1), &mut (), vec![1.0]);
    /// assert_eq!(state.needs(), EvaluationNeeds::BOTH);
    /// ~~~
    pub fn needs(&self) -> EvaluationNeeds {
        self.need
    }

    /// Supplies the objective and gradient for the point last returned by ask.
    ///
    /// Fields not requested by needs are ignored. Repeated calls after termination do nothing.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState};
    /// let cfg = CgConfig::scipy_default(1);
    /// let mut state = CgState::new(&cfg, &mut (), vec![2.0]);
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]);
    /// assert_eq!(state.x(), &vec![2.0]);
    /// ~~~
    pub fn tell(&mut self, cfg: &CgConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        let need = self.need;
        self.tell_parts(
            cfg,
            ctx,
            need.value.then_some(f),
            need.gradient.then_some(grad),
        );
    }

    pub(crate) fn tell_parts(
        &mut self,
        cfg: &CgConfig,
        ctx: &mut V::Ctx,
        f: Option<f64>,
        grad: Option<&V>,
    ) {
        if self.terminated.is_some() {
            return;
        }
        self.compare.clone_from(&self.x_trial);
        self.compare.axpy(ctx, -1.0, &self.x_eval);
        let same = self.compare.norm_inf(ctx) == 0.0;
        if !same {
            self.x_eval.clone_from(&self.x_trial);
            self.f_known = false;
            self.g_known = false;
            self.f_counted = false;
            self.g_counted = false;
        }
        if let (true, Some(value)) = (self.need.value, f) {
            self.f_eval = value;
            self.f_known = true;
        }
        if let (true, Some(value)) = (self.need.gradient, grad) {
            self.g_eval.clone_from(value);
            self.g_known = true;
        }
        self.pump_cached(cfg, ctx);
    }

    fn trial_matches_eval(&mut self, ctx: &mut V::Ctx) -> bool {
        self.compare.clone_from(&self.x_trial);
        self.compare.axpy(ctx, -1.0, &self.x_eval);
        self.compare.norm_inf(ctx) == 0.0
    }

    fn pump_cached(&mut self, cfg: &CgConfig, ctx: &mut V::Ctx) {
        loop {
            if self.terminated.is_some() || !self.trial_matches_eval(ctx) {
                return;
            }
            if (self.need.value && !self.f_known) || (self.need.gradient && !self.g_known) {
                return;
            }
            self.count_requested();
            self.feed(cfg, ctx);
        }
    }

    fn count_requested(&mut self) {
        if self.need.value && !self.f_counted {
            self.nfev += 1;
            self.f_counted = true;
        }
        if self.need.gradient && !self.g_counted {
            self.njev += 1;
            self.g_counted = true;
        }
    }

    fn feed(&mut self, cfg: &CgConfig, ctx: &mut V::Ctx) {
        if let Some(alpha) = self.pending_accept {
            if !self.f_eval.is_finite() || !self.g_finite(ctx) {
                self.stop(Termination::NonFiniteValue);
                return;
            }
            self.pending_accept = None;
            self.accept(cfg, ctx, self.f_eval, alpha);
            return;
        }
        if !self.initialized {
            self.initialized = true;
            if !self.f_eval.is_finite() || !self.g_finite(ctx) {
                self.stop(Termination::NonFiniteValue);
                return;
            }
            self.f = self.f_eval;
            self.g.clone_from(&self.g_eval);
            if self.g.norm_inf(ctx) <= cfg.gtol() {
                self.stop(Termination::GradTol);
                return;
            }
            self.f_old = self.f + self.g.norm(ctx) / 2.0;
            self.start_search(cfg, ctx);
            return;
        }
        match self.search.clone() {
            Search::Wolfe1 { .. } => {
                // SciPy falls back on +inf before inspecting the derivative at this trial.
                if self.f_eval == f64::INFINITY {
                    self.start_wolfe2(cfg, ctx);
                    return;
                }
                if !self.f_eval.is_finite() || !self.g_finite(ctx) {
                    self.stop(Termination::NonFiniteValue);
                    return;
                }
                let dphi = self.g_eval.dot(ctx, &self.p);
                if !dphi.is_finite() {
                    self.stop(Termination::NonFiniteValue);
                    return;
                }
                let next = match &mut self.search {
                    Search::Wolfe1 { ls, trials } => {
                        trials.tell(ls, cfg.line_search(), self.f_eval, dphi)
                    }
                    _ => return,
                };
                match next {
                    Wolfe1Next::Evaluate { alpha } => {
                        self.set_trial(ctx, alpha, EvaluationNeeds::BOTH)
                    }
                    Wolfe1Next::MaxIter => self.start_wolfe2(cfg, ctx),
                    Wolfe1Next::Done(t) => match t.reason {
                        Wolfe1Reason::NonFiniteValue => self.stop(Termination::NonFiniteValue),
                        reason if reason.is_converged() => self.check_wolfe1(cfg, ctx, t.alpha),
                        _ => self.start_wolfe2(cfg, ctx),
                    },
                }
            }
            Search::Wolfe2 { mut ls } => {
                let step = if self.need == EvaluationNeeds::VALUE {
                    ls.tell_phi(cfg.zoom_line_search(), self.f_eval)
                } else if self.need == EvaluationNeeds::GRADIENT {
                    if !self.g_finite(ctx) {
                        self.stop(Termination::NonFiniteValue);
                        return;
                    }
                    let dphi = self.g_eval.dot(ctx, &self.p);
                    if !dphi.is_finite() {
                        self.stop(Termination::NonFiniteValue);
                        return;
                    }
                    ls.tell_dphi(cfg.zoom_line_search(), dphi)
                } else {
                    self.stop(Termination::NonFiniteValue);
                    return;
                };
                self.search = Search::Wolfe2 { ls };
                self.zoom_next(cfg, ctx, step);
            }
            Search::None => self.stop(Termination::LineSearchFailed),
        }
    }

    fn g_finite(&self, ctx: &mut V::Ctx) -> bool {
        self.g_eval.norm_inf(ctx).is_finite()
    }

    fn start_search(&mut self, cfg: &CgConfig, ctx: &mut V::Ctx) {
        self.searches += 1;
        if self.iterations == 0 {
            self.p.clone_from(&self.g);
            self.p.scale(ctx, -1.0);
        }
        self.gd0 = self.g.dot(ctx, &self.p);
        if !self.gd0.is_finite() {
            self.stop(Termination::NonFiniteValue);
            return;
        }
        let alpha = initial_step(self.f, Some(self.f_old), self.gd0);
        match MoreThuente::start(cfg.line_search(), self.f, self.gd0, alpha) {
            Ok((ls, Wolfe1Step::Evaluate { alpha })) => {
                self.search = Search::Wolfe1 {
                    ls,
                    trials: Wolfe1Trials::new(WOLFE1_MAXITER),
                };
                self.set_trial(ctx, alpha, EvaluationNeeds::BOTH);
            }
            Ok((_, Wolfe1Step::Done(_))) | Err(_) => self.start_wolfe2(cfg, ctx),
        }
    }

    fn start_wolfe2(&mut self, cfg: &CgConfig, ctx: &mut V::Ctx) {
        self.wolfe2_calls += 1;
        let alpha = initial_step(self.f, Some(self.f_old), self.gd0);
        match Zoom::start(cfg.zoom_line_search(), self.f, self.gd0, alpha) {
            Ok((ls, step)) => {
                self.search = Search::Wolfe2 { ls };
                self.zoom_next(cfg, ctx, step);
            }
            Err(_) => self.stop(Termination::LineSearchFailed),
        }
    }

    fn set_trial(&mut self, ctx: &mut V::Ctx, alpha: f64, need: EvaluationNeeds) {
        self.x_trial.clone_from(&self.x);
        self.x_trial.axpy(ctx, alpha, &self.p);
        if !self.x_trial.norm_inf(ctx).is_finite() {
            self.stop(Termination::NonFiniteValue);
            return;
        }
        self.need = need;
    }

    fn make_next_direction(&mut self, ctx: &mut V::Ctx) -> (f64, f64) {
        self.y.clone_from(&self.g_eval);
        self.y.axpy(ctx, -1.0, &self.g);
        let delta = self.g.dot(ctx, &self.g);
        let beta = if delta > 0.0 {
            (self.y.dot(ctx, &self.g_eval) / delta).max(0.0)
        } else {
            0.0
        };
        self.p_next.clone_from(&self.g_eval);
        self.p_next.scale(ctx, -1.0);
        self.p_next.axpy(ctx, beta, &self.p);
        let delta_next = self.g_eval.dot(ctx, &self.g_eval);
        let descent = self.p_next.dot(ctx, &self.g_eval);
        (descent, delta_next)
    }

    fn check_descent(&mut self, cfg: &CgConfig, ctx: &mut V::Ctx) -> bool {
        self.extra_checks += 1;
        let (descent, delta_next) = self.make_next_direction(ctx);
        self.next_ready = true;
        self.g_eval.norm_inf(ctx) <= cfg.gtol() || descent <= -0.01 * delta_next
    }

    fn check_wolfe1(&mut self, cfg: &CgConfig, ctx: &mut V::Ctx, alpha: f64) {
        if self.check_descent(cfg, ctx) {
            self.accept(cfg, ctx, self.f_eval, alpha);
        } else {
            self.extra_rejections += 1;
            self.next_ready = false;
            self.start_wolfe2(cfg, ctx);
        }
    }

    fn zoom_next(&mut self, cfg: &CgConfig, ctx: &mut V::Ctx, mut step: ZoomStep) {
        loop {
            match step {
                ZoomStep::Phi { alpha } => {
                    self.set_trial(ctx, alpha, EvaluationNeeds::VALUE);
                    return;
                }
                ZoomStep::Dphi { alpha } => {
                    self.set_trial(ctx, alpha, EvaluationNeeds::GRADIENT);
                    return;
                }
                ZoomStep::ExtraCondition { .. } => {
                    let accept = self.check_descent(cfg, ctx);
                    if !accept {
                        self.extra_rejections += 1;
                        self.next_ready = false;
                    }
                    let Search::Wolfe2 { mut ls } = self.search else {
                        return;
                    };
                    step = ls.tell_extra(cfg.zoom_line_search(), accept);
                    self.search = Search::Wolfe2 { ls };
                }
                ZoomStep::Done(t) => {
                    self.zoom_done(cfg, ctx, t);
                    return;
                }
            }
        }
    }

    fn zoom_done(&mut self, cfg: &CgConfig, ctx: &mut V::Ctx, t: ZoomTermination) {
        match t.reason {
            ZoomReason::Converged => {
                if !self.next_ready {
                    let _ = self.make_next_direction(ctx);
                    self.next_ready = true;
                }
                self.accept(cfg, ctx, t.phi, t.alpha);
            }
            ZoomReason::MaxIterLastTrial => {
                if !t.phi.is_finite() {
                    self.stop(Termination::NonFiniteValue);
                    return;
                }
                self.pending_accept = Some(t.alpha);
                self.set_trial(ctx, t.alpha, EvaluationNeeds::GRADIENT);
            }
            ZoomReason::ZoomMaxIter | ZoomReason::RoundingErrors | ZoomReason::NonFiniteStep => {
                self.stop(Termination::LineSearchFailed)
            }
            ZoomReason::NonFiniteValue => self.stop(Termination::NonFiniteValue),
        }
    }

    fn accept(&mut self, cfg: &CgConfig, ctx: &mut V::Ctx, f: f64, _alpha: f64) {
        if !self.next_ready {
            let _ = self.make_next_direction(ctx);
        }
        self.f_old = self.f;
        self.x.clone_from(&self.x_trial);
        self.g.clone_from(&self.g_eval);
        self.f = f;
        self.p.clone_from(&self.p_next);
        self.next_ready = false;
        self.search = Search::None;
        self.pending_accept = None;
        self.iterations += 1;
        if self.iterations >= cfg.maxiter() {
            self.stop(Termination::MaxIter);
        } else if self.g.norm_inf(ctx) <= cfg.gtol() {
            self.stop(Termination::GradTol);
        } else {
            self.start_search(cfg, ctx);
        }
    }

    fn stop(&mut self, reason: Termination) {
        self.search = Search::None;
        self.terminated = Some(reason);
    }

    /// Accepted iterate.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState};
    /// let s = CgState::new(&CgConfig::scipy_default(1), &mut (), vec![2.0]);
    /// assert_eq!(s.x(), &vec![2.0]);
    /// ~~~
    pub fn x(&self) -> &V {
        &self.x
    }
    /// Objective value at the accepted iterate; NaN before the first tell.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState};
    /// let s = CgState::new(&CgConfig::scipy_default(1), &mut (), vec![2.0]);
    /// assert!(s.f().is_nan());
    /// ~~~
    pub fn f(&self) -> f64 {
        self.f
    }
    /// Gradient at the accepted iterate.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState};
    /// let s = CgState::new(&CgConfig::scipy_default(2), &mut (), vec![1.0, 2.0]);
    /// assert_eq!(s.grad().len(), 2);
    /// ~~~
    pub fn grad(&self) -> &V {
        &self.g
    }
    /// Number of accepted iterations.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState};
    /// let s = CgState::new(&CgConfig::scipy_default(1), &mut (), vec![2.0]);
    /// assert_eq!(s.iterations(), 0);
    /// ~~~
    pub fn iterations(&self) -> usize {
        self.iterations
    }
    /// Objective requests following SciPy nfev cache semantics.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState};
    /// let s = CgState::new(&CgConfig::scipy_default(1), &mut (), vec![2.0]);
    /// assert_eq!(s.evaluations(), 0);
    /// ~~~
    pub fn evaluations(&self) -> usize {
        self.nfev
    }
    /// Gradient requests following SciPy njev cache semantics.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState};
    /// let s = CgState::new(&CgConfig::scipy_default(1), &mut (), vec![2.0]);
    /// assert_eq!(s.gradient_requests(), 0);
    /// ~~~
    pub fn gradient_requests(&self) -> usize {
        self.njev
    }
    /// Number of fallbacks from Moré–Thuente to Wolfe2.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState};
    /// let s = CgState::new(&CgConfig::scipy_default(1), &mut (), vec![2.0]);
    /// assert_eq!(s.wolfe2_calls(), 0);
    /// ~~~
    pub fn wolfe2_calls(&self) -> usize {
        self.wolfe2_calls
    }
    /// Number of PR+ descent checks on strong-Wolfe candidates.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState};
    /// let s = CgState::new(&CgConfig::scipy_default(1), &mut (), vec![2.0]);
    /// assert_eq!(s.extra_condition_checks(), 0);
    /// ~~~
    pub fn extra_condition_checks(&self) -> usize {
        self.extra_checks
    }
    /// Number of candidates rejected by the PR+ descent condition.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState};
    /// let s = CgState::new(&CgConfig::scipy_default(1), &mut (), vec![2.0]);
    /// assert_eq!(s.extra_condition_rejections(), 0);
    /// ~~~
    pub fn extra_condition_rejections(&self) -> usize {
        self.extra_rejections
    }
    /// Current termination reason, if the state ended.
    ///
    /// # Examples
    ///
    /// ~~~
    /// use tsci_optimize::cg::{CgConfig, CgState};
    /// let s = CgState::new(&CgConfig::scipy_default(1), &mut (), vec![2.0]);
    /// assert_eq!(s.termination(), None);
    /// ~~~
    pub fn termination(&self) -> Option<Termination> {
        self.terminated
    }

    pub(crate) fn add_evaluations(&mut self, count: usize) {
        self.nfev += count;
    }

    pub(crate) fn abort(&mut self, reason: Termination) {
        self.stop(reason);
    }
}
