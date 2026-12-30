//! Resumable Hager–Zhang CG_DESCENT iteration.

use super::{
    config::{CgDescentConfig, CgDescentMode},
    direction, CgDescentLineSearchFailure, CgDescentTermination, DirectionFailure,
};
use crate::linesearch::{
    HagerZhang, HagerZhangReason, HagerZhangStep, HagerZhangTermination, MoreThuente,
    MoreThuenteConfig, Point, Reason as MoreThuenteReason, StartError as MoreThuenteStartError,
    Step as MoreThuenteStep,
};
use crate::Vector;

#[derive(Clone, Debug)]
enum Phase {
    Initial,
    Probe { alpha: f64 },
    Hager { search: HagerZhang },
    Wolfe { search: MoreThuente, alpha: f64 },
    Done(CgDescentTermination),
    Ready,
}

#[derive(Clone, Debug)]
struct CachedTrial<V> {
    point: Point,
    gradient: V,
}

/// What [`CgDescentState::ask`] requests next.
///
/// # Examples
///
/// ```
/// use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentState, CgDescentStep};
/// let state = CgDescentState::new(&CgDescentConfig::default(), &mut (), vec![2.0]);
/// assert!(matches!(state.ask(), CgDescentStep::Evaluate { x } if x == &vec![2.0]));
/// ```
#[derive(Clone, Copy, Debug)]
pub enum CgDescentStep<'a, V> {
    /// Evaluate the objective and analytic gradient at this point, then call `tell`.
    Evaluate {
        /// Point requested by the optimizer.
        x: &'a V,
    },
    /// The optimizer has stopped.
    Converged(CgDescentTermination),
}

/// Result of a CG_DESCENT run.
///
/// # Examples
///
/// ```
/// # use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentTermination};
/// let f = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
///     g[0] = x[0] - 1.0;
///     0.5 * (x[0] - 1.0).powi(2)
/// };
/// let report = tsci_optimize::cg_descent::minimize(f, vec![0.0], &CgDescentConfig::default(), &mut ());
/// assert_eq!(report.termination, CgDescentTermination::GradientTolerance);
/// ```
#[derive(Clone, Debug)]
pub struct CgDescentReport<V> {
    /// Last accepted iterate.
    pub x: V,
    /// Objective value at `x`.
    pub f: f64,
    /// Gradient at `x`.
    pub grad: V,
    /// Typed termination reason.
    pub termination: CgDescentTermination,
    /// Successfully accepted outer steps.
    pub iterations: usize,
    /// Objective-gradient callback calls, including the starting point.
    pub evaluations: usize,
    /// Distinct trial evaluations over all line searches, including I1 probes.
    pub line_search_evaluations: usize,
    /// True if V3 switched to V2 under equation (25); the switch is permanent.
    pub used_v2_after_switch: bool,
}

/// Resumable nonlinear conjugate-gradient state.
///
/// The state owns accepted iterates, line-search history, the previous step, and the active V2/V3
/// policy. The same configuration must be passed to each call. Every accepted outer iterate is
/// committed only after the active search accepts it.
///
/// # Examples
///
/// ```
/// use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentState, CgDescentStep};
/// let cfg = CgDescentConfig::default();
/// let mut state = CgDescentState::new(&cfg, &mut (), vec![2.0]);
/// loop {
///     match state.ask() {
///         CgDescentStep::Evaluate { x } => {
///             let value = 0.5 * x[0] * x[0];
///             state.tell(&cfg, &mut (), value, &vec![x[0]]);
///         }
///         CgDescentStep::Converged(reason) => {
///             assert_eq!(reason, tsci_optimize::cg_descent::CgDescentTermination::GradientTolerance);
///             break;
///         }
///     }
/// }
/// ```
#[derive(Clone, Debug)]
pub struct CgDescentState<V> {
    x: V,
    x_trial: V,
    grad: V,
    grad_trial: V,
    direction: V,
    direction_next: V,
    y: V,
    f: f64,
    initial_grad_norm: f64,
    history_q: f64,
    history_c: f64,
    previous_alpha: Option<f64>,
    iterations: usize,
    evaluations: usize,
    line_search_evaluations: usize,
    current_search_evaluations: usize,
    approximate_mode: bool,
    used_v2_after_switch: bool,
    trial_cache: Vec<CachedTrial<V>>,
    phase: Phase,
}

impl<V: Vector> CgDescentState<V> {
    /// Creates an unevaluated optimizer state at `x0`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentState};
    /// let state = CgDescentState::new(&CgDescentConfig::default(), &mut (), vec![1.0, -1.0]);
    /// assert_eq!(state.iterations(), 0);
    /// ```
    pub fn new(cfg: &CgDescentConfig, ctx: &mut V::Ctx, x0: V) -> Self {
        let finite_start = x0.norm_inf(ctx).is_finite();
        Self {
            x: x0.clone(),
            x_trial: x0.clone(),
            grad: x0.clone(),
            grad_trial: x0.clone(),
            direction: x0.clone(),
            direction_next: x0.clone(),
            y: x0.clone(),
            f: f64::NAN,
            initial_grad_norm: f64::NAN,
            history_q: 0.0,
            history_c: 0.0,
            previous_alpha: None,
            iterations: 0,
            evaluations: 0,
            line_search_evaluations: 0,
            current_search_evaluations: 0,
            approximate_mode: cfg.mode == CgDescentMode::V2,
            used_v2_after_switch: false,
            trial_cache: Vec::new(),
            phase: if finite_start {
                Phase::Initial
            } else {
                Phase::Done(CgDescentTermination::NonFiniteInitialValue)
            },
        }
    }

    /// Returns the next requested vector or the termination reason.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentState, CgDescentStep};
    /// let state = CgDescentState::new(&CgDescentConfig::default(), &mut (), vec![0.0]);
    /// assert!(matches!(state.ask(), CgDescentStep::Evaluate { .. }));
    /// ```
    pub fn ask(&self) -> CgDescentStep<'_, V> {
        match &self.phase {
            Phase::Done(reason) => CgDescentStep::Converged(*reason),
            _ => CgDescentStep::Evaluate { x: &self.x_trial },
        }
    }

    /// Supplies the value and gradient for the point returned by the previous `ask`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentState, CgDescentStep};
    /// let cfg = CgDescentConfig::default();
    /// let mut state = CgDescentState::new(&cfg, &mut (), vec![1.0]);
    /// let CgDescentStep::Evaluate { x } = state.ask() else { unreachable!() };
    /// state.tell(&cfg, &mut (), 0.5 * x[0] * x[0], &vec![x[0]]);
    /// ```
    pub fn tell(&mut self, cfg: &CgDescentConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        let phase = std::mem::replace(&mut self.phase, Phase::Ready);
        if let Phase::Done(reason) = phase {
            self.phase = Phase::Done(reason);
            return;
        }
        self.evaluations += 1;
        self.grad_trial.clone_from(grad);
        let gradient_is_finite = grad.norm_inf(ctx).is_finite();
        match phase {
            Phase::Initial => {
                if gradient_is_finite {
                    self.tell_initial(cfg, ctx, f, grad);
                } else {
                    self.finish(CgDescentTermination::NonFiniteInitialValue);
                }
            }
            Phase::Probe { alpha } => self.tell_probe(cfg, ctx, alpha, f, grad, gradient_is_finite),
            Phase::Hager { mut search } => {
                let dphi = if gradient_is_finite {
                    grad.dot(ctx, &self.direction)
                } else {
                    f64::NAN
                };
                self.count_trial();
                let step = search.tell(cfg.line_search_config(), f, dphi);
                self.advance_hager(cfg, ctx, search, step);
            }
            Phase::Wolfe { mut search, alpha } => {
                let dphi = if gradient_is_finite {
                    grad.dot(ctx, &self.direction)
                } else {
                    f64::NAN
                };
                let point = Point {
                    alpha,
                    phi: f,
                    dphi,
                };
                self.count_trial();
                self.trial_cache.push(CachedTrial {
                    point,
                    gradient: grad.clone(),
                });
                match more_thuente_config(cfg) {
                    Ok(more_cfg) => {
                        let step = search.tell(&more_cfg, f, dphi);
                        self.advance_wolfe(cfg, ctx, search, step);
                    }
                    Err(_) => self.finish(CgDescentTermination::NonFiniteArithmetic),
                }
            }
            Phase::Done(reason) => self.phase = Phase::Done(reason),
            Phase::Ready => self.finish(CgDescentTermination::NonFiniteArithmetic),
        }
    }

    /// Returns the number of accepted outer steps.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentState};
    /// let state = CgDescentState::new(&CgDescentConfig::default(), &mut (), vec![1.0]);
    /// assert_eq!(state.iterations(), 0);
    /// ```
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns a report containing the last accepted iterate and counters.
    ///
    /// Call this after [`ask`](Self::ask) returns `Converged`. Before the initial point is
    /// evaluated, `f` is NaN and `grad` is a placeholder cloned from `x0`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentState};
    /// let mut state = CgDescentState::new(&CgDescentConfig::default(), &mut (), vec![1.0]);
    /// let x = match state.ask() { tsci_optimize::cg_descent::CgDescentStep::Evaluate { x } => x.clone(), _ => unreachable!() };
    /// state.tell(&CgDescentConfig::default(), &mut (), 0.5 * x[0] * x[0], &x);
    /// assert_eq!(state.report().evaluations, 1);
    /// ```
    pub fn report(&self) -> CgDescentReport<V> {
        let termination = match self.phase {
            Phase::Done(reason) => reason,
            _ => CgDescentTermination::NonFiniteArithmetic,
        };
        CgDescentReport {
            x: self.x.clone(),
            f: self.f,
            grad: self.grad.clone(),
            termination,
            iterations: self.iterations,
            evaluations: self.evaluations,
            line_search_evaluations: self.line_search_evaluations,
            used_v2_after_switch: self.used_v2_after_switch,
        }
    }

    fn tell_initial(&mut self, cfg: &CgDescentConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        let grad_norm = grad.norm_inf(ctx);
        if !(f.is_finite() && grad_norm.is_finite()) {
            self.finish(CgDescentTermination::NonFiniteInitialValue);
            return;
        }
        self.f = f;
        self.grad.clone_from(grad);
        self.initial_grad_norm = grad_norm;
        if !self.update_history(cfg, f) {
            self.finish(CgDescentTermination::NonFiniteArithmetic);
            return;
        }
        if grad_norm <= self.gradient_tolerance(cfg) {
            self.finish(CgDescentTermination::GradientTolerance);
            return;
        }
        self.direction.clone_from(grad);
        self.direction.scale(ctx, -1.0);
        let slope = grad.dot(ctx, &self.direction);
        if !(slope.is_finite() && slope < 0.0) {
            self.finish(CgDescentTermination::DirectionUpdateFailed(
                DirectionFailure::NonDescent,
            ));
            return;
        }
        self.start_next_search(cfg, ctx);
    }

    fn start_next_search(&mut self, cfg: &CgDescentConfig, ctx: &mut V::Ctx) {
        self.current_search_evaluations = 0;
        self.trial_cache.clear();
        let dphi0 = self.grad.dot(ctx, &self.direction);
        if !dphi0.is_finite() {
            self.finish(CgDescentTermination::NonFiniteArithmetic);
            return;
        }
        if dphi0 >= 0.0 {
            self.finish(CgDescentTermination::DirectionUpdateFailed(
                DirectionFailure::NonDescent,
            ));
            return;
        }
        if self.iterations == 0 {
            let alpha = match cfg.initial_step {
                Some(alpha) => alpha,
                None => match self.i0_initial_step(cfg, ctx) {
                    Ok(alpha) => alpha,
                    Err(reason) => {
                        self.fail_hager(reason);
                        return;
                    }
                },
            };
            self.begin_search(cfg, ctx, alpha, None);
        } else if cfg.quad_step {
            let Some(previous_alpha) = self.previous_alpha else {
                self.finish(CgDescentTermination::NonFiniteArithmetic);
                return;
            };
            let alpha = cfg.psi1 * previous_alpha;
            if !(alpha.is_finite() && alpha > 0.0) {
                self.fail_hager(HagerZhangReason::NonFiniteArithmetic);
                return;
            }
            if !self.set_trial(ctx, alpha) {
                self.fail_hager(HagerZhangReason::NonFiniteArithmetic);
                return;
            }
            self.phase = Phase::Probe { alpha };
        } else {
            let Some(previous_alpha) = self.previous_alpha else {
                self.finish(CgDescentTermination::NonFiniteArithmetic);
                return;
            };
            let alpha = cfg.psi2 * previous_alpha;
            if !(alpha.is_finite() && alpha > 0.0) {
                self.fail_hager(HagerZhangReason::NonFiniteArithmetic);
                return;
            }
            self.begin_search(cfg, ctx, alpha, None);
        }
    }

    fn tell_probe(
        &mut self,
        cfg: &CgDescentConfig,
        ctx: &mut V::Ctx,
        r: f64,
        f: f64,
        grad: &V,
        gradient_is_finite: bool,
    ) {
        // Rule I1 evaluates r = psi1 * alpha_(k-1) before either line-search policy starts.
        let dphi = if gradient_is_finite {
            grad.dot(ctx, &self.direction)
        } else {
            f64::NAN
        };
        let seed = Point {
            alpha: r,
            phi: f,
            dphi,
        };
        self.count_trial();
        self.trial_cache.push(CachedTrial {
            point: seed,
            gradient: grad.clone(),
        });
        if !(f.is_finite() && dphi.is_finite()) {
            self.fail_hager(HagerZhangReason::NonFiniteValue);
            return;
        }
        if !self.approximate_mode {
            match strong_wolfe(
                cfg.line_search_config(),
                self.f,
                self.grad.dot(ctx, &self.direction),
                seed,
            ) {
                Ok(true) => {
                    self.accept(cfg, ctx, seed);
                    return;
                }
                Ok(false) => {}
                Err(_) => {
                    self.finish(CgDescentTermination::NonFiniteArithmetic);
                    return;
                }
            }
        } else {
            let dphi0 = self.grad.dot(ctx, &self.direction);
            let allowance = cfg.epsilon * self.history_c;
            if !allowance.is_finite() {
                self.fail_hager(HagerZhangReason::NonFiniteArithmetic);
                return;
            }
            match HagerZhang::seed_acceptance(
                cfg.line_search_config(),
                self.f,
                dphi0,
                allowance,
                seed,
            ) {
                Ok(Some(_)) => {
                    self.accept(cfg, ctx, seed);
                    return;
                }
                Ok(None) => {}
                Err(reason) => {
                    self.fail_hager(reason);
                    return;
                }
            }
        }
        let initial = match self.quad_initial(cfg, ctx, r, f) {
            Ok(Some(alpha)) => alpha,
            Ok(None) => cfg.psi2 * self.previous_alpha.unwrap_or(f64::NAN),
            Err(reason) => {
                self.fail_hager(reason);
                return;
            }
        };
        if !(initial.is_finite() && initial > 0.0) {
            self.fail_hager(HagerZhangReason::NonFiniteArithmetic);
            return;
        }
        self.begin_search(cfg, ctx, initial, Some(seed));
    }

    fn i0_initial_step(
        &self,
        cfg: &CgDescentConfig,
        ctx: &mut V::Ctx,
    ) -> Result<f64, HagerZhangReason> {
        // I0 from Hager–Zhang (2006), §4, p. 124; the zero-origin case uses |f|/||g||^2.
        let x_norm = self.x.norm_inf(ctx);
        let g_norm_inf = self.grad.norm_inf(ctx);
        if !(x_norm.is_finite() && g_norm_inf.is_finite() && g_norm_inf > 0.0) {
            return Err(HagerZhangReason::NonFiniteArithmetic);
        }
        let alpha = if x_norm > 0.0 {
            cfg.psi0 * x_norm / g_norm_inf
        } else if self.f != 0.0 {
            let g_norm = self.grad.norm(ctx);
            if !(g_norm.is_finite() && g_norm > 0.0) {
                return Err(HagerZhangReason::NonFiniteArithmetic);
            }
            cfg.psi0 * (self.f.abs() / g_norm) / g_norm
        } else {
            1.0
        };
        if alpha.is_finite() && alpha > 0.0 {
            Ok(alpha)
        } else {
            Err(HagerZhangReason::NonFiniteArithmetic)
        }
    }

    fn quad_initial(
        &self,
        cfg: &CgDescentConfig,
        ctx: &mut V::Ctx,
        r: f64,
        f_r: f64,
    ) -> Result<Option<f64>, HagerZhangReason> {
        // The I1 quadratic estimate is used only when the probe did not increase f and has
        // positive curvature; otherwise I2 uses psi2 * alpha_(k-1).
        if !cfg.quad_step || f_r > self.f {
            return Ok(None);
        }
        let dphi0 = self.grad.dot(ctx, &self.direction);
        if !dphi0.is_finite() {
            return Err(HagerZhangReason::NonFiniteArithmetic);
        }
        let r2 = r * r;
        if !r2.is_finite() {
            return Err(HagerZhangReason::NonFiniteArithmetic);
        }
        if r2 == 0.0 {
            return Ok(None);
        }
        let numerator = f_r - self.f - r * dphi0;
        if !numerator.is_finite() {
            return Err(HagerZhangReason::NonFiniteArithmetic);
        }
        let h = numerator / r2;
        if !h.is_finite() {
            return Err(HagerZhangReason::NonFiniteArithmetic);
        }
        if h <= 0.0 {
            return Ok(None);
        }
        let alpha = -dphi0 / (2.0 * h);
        if alpha.is_finite() && alpha > 0.0 {
            Ok(Some(alpha))
        } else {
            Err(HagerZhangReason::NonFiniteArithmetic)
        }
    }

    fn begin_search(
        &mut self,
        cfg: &CgDescentConfig,
        ctx: &mut V::Ctx,
        initial_alpha: f64,
        seed: Option<Point>,
    ) {
        let dphi0 = self.grad.dot(ctx, &self.direction);
        if !(dphi0.is_finite() && dphi0 < 0.0) {
            self.finish(CgDescentTermination::DirectionUpdateFailed(
                DirectionFailure::NonDescent,
            ));
            return;
        }
        if self.approximate_mode {
            let allowance = cfg.epsilon * self.history_c;
            if !allowance.is_finite() {
                self.fail_hager(HagerZhangReason::NonFiniteArithmetic);
                return;
            }
            let (search, step) = match seed {
                Some(seed) => HagerZhang::start_seeded(
                    cfg.line_search_config(),
                    self.f,
                    dphi0,
                    initial_alpha,
                    allowance,
                    seed,
                ),
                None => HagerZhang::start(
                    cfg.line_search_config(),
                    self.f,
                    dphi0,
                    initial_alpha,
                    allowance,
                ),
            };
            self.advance_hager(cfg, ctx, search, step);
        } else {
            self.start_wolfe(cfg, ctx, initial_alpha);
        }
    }

    fn start_wolfe(&mut self, cfg: &CgDescentConfig, ctx: &mut V::Ctx, initial_alpha: f64) {
        let dphi0 = self.grad.dot(ctx, &self.direction);
        let more_cfg = match more_thuente_config(cfg) {
            Ok(cfg) => cfg,
            Err(_) => {
                self.fail_more_thuente(MoreThuenteReason::NonFiniteStep);
                return;
            }
        };
        match MoreThuente::start(&more_cfg, self.f, dphi0, initial_alpha) {
            Ok((search, step)) => self.advance_wolfe(cfg, ctx, search, step),
            Err(error) => self.fail_more_thuente_start(error),
        }
    }

    fn advance_hager(
        &mut self,
        cfg: &CgDescentConfig,
        ctx: &mut V::Ctx,
        search: HagerZhang,
        step: HagerZhangStep,
    ) {
        match step {
            HagerZhangStep::Evaluate { alpha } => {
                if self.current_search_evaluations >= cfg.line_search_config().max_evaluations() {
                    self.fail_hager(HagerZhangReason::EvaluationBudget);
                } else if !self.set_trial(ctx, alpha) {
                    self.fail_hager(HagerZhangReason::NonFiniteArithmetic);
                } else {
                    self.phase = Phase::Hager { search };
                }
            }
            HagerZhangStep::Done(done) => self.finish_hager(cfg, ctx, done),
        }
    }

    fn finish_hager(
        &mut self,
        cfg: &CgDescentConfig,
        ctx: &mut V::Ctx,
        done: HagerZhangTermination,
    ) {
        if done.reason.is_converged() {
            if let Some(point) = done.point {
                self.accept(cfg, ctx, point);
            } else {
                self.fail_hager(HagerZhangReason::Stagnation);
            }
        } else {
            self.fail_hager(done.reason);
        }
    }

    fn advance_wolfe(
        &mut self,
        cfg: &CgDescentConfig,
        ctx: &mut V::Ctx,
        mut search: MoreThuente,
        mut step: MoreThuenteStep,
    ) {
        let more_cfg = match more_thuente_config(cfg) {
            Ok(cfg) => cfg,
            Err(_) => {
                self.fail_more_thuente(MoreThuenteReason::NonFiniteStep);
                return;
            }
        };
        loop {
            match step {
                MoreThuenteStep::Evaluate { alpha } => {
                    if let Some((cached_point, cached_gradient)) = self
                        .trial_cache
                        .iter()
                        .find(|cached| cached.point.alpha == alpha)
                        .map(|cached| (cached.point, cached.gradient.clone()))
                    {
                        if !self.set_trial(ctx, cached_point.alpha) {
                            self.fail_more_thuente(MoreThuenteReason::NonFiniteStep);
                            return;
                        }
                        self.grad_trial.clone_from(&cached_gradient);
                        step = search.tell(&more_cfg, cached_point.phi, cached_point.dphi);
                    } else if self.current_search_evaluations
                        >= cfg.line_search_config().max_evaluations()
                    {
                        self.fail_hager(HagerZhangReason::EvaluationBudget);
                        return;
                    } else if !self.set_trial(ctx, alpha) {
                        self.fail_hager(HagerZhangReason::NonFiniteArithmetic);
                        return;
                    } else {
                        self.phase = Phase::Wolfe { search, alpha };
                        return;
                    }
                }
                MoreThuenteStep::Done(done) => {
                    if done.reason.is_converged() {
                        self.accept(
                            cfg,
                            ctx,
                            Point {
                                alpha: done.alpha,
                                phi: done.phi,
                                dphi: done.dphi,
                            },
                        );
                    } else {
                        self.fail_more_thuente(done.reason);
                    }
                    return;
                }
            }
        }
    }

    fn accept(&mut self, cfg: &CgDescentConfig, ctx: &mut V::Ctx, point: Point) {
        if !self.set_trial(ctx, point.alpha) {
            self.finish(CgDescentTermination::NonFiniteArithmetic);
            return;
        }
        let old_f = self.f;
        let old_history_c = self.history_c;
        if cfg.mode == CgDescentMode::V3 && !self.approximate_mode {
            // Equation (25) uses the accepted-step change and C_k from before this iterate
            // updates the history; once true, approximate_mode stays true for the rest of the run.
            let change = (point.phi - old_f).abs();
            let threshold = cfg.omega * old_history_c;
            if !(change.is_finite() && threshold.is_finite()) {
                self.finish(CgDescentTermination::NonFiniteArithmetic);
                return;
            }
            if change <= threshold {
                self.approximate_mode = true;
                self.used_v2_after_switch = true;
            }
        }

        self.x.clone_from(&self.x_trial);
        self.f = point.phi;
        self.previous_alpha = Some(point.alpha);
        self.iterations += 1;
        if !self.update_history(cfg, point.phi) {
            self.grad.clone_from(&self.grad_trial);
            self.finish(CgDescentTermination::NonFiniteArithmetic);
            return;
        }
        let grad_norm = self.grad_trial.norm_inf(ctx);
        if !grad_norm.is_finite() {
            self.grad.clone_from(&self.grad_trial);
            self.finish(CgDescentTermination::NonFiniteArithmetic);
            return;
        }
        if grad_norm <= self.gradient_tolerance(cfg) {
            self.grad.clone_from(&self.grad_trial);
            self.finish(CgDescentTermination::GradientTolerance);
            return;
        }
        if self.iterations >= cfg.max_iterations {
            self.grad.clone_from(&self.grad_trial);
            self.finish(CgDescentTermination::MaxIterations);
            return;
        }

        match direction::update_into(
            ctx,
            &self.grad,
            &self.grad_trial,
            &self.direction,
            &mut self.y,
            &mut self.direction_next,
            cfg.eta,
        ) {
            Ok(_) => {
                self.grad.clone_from(&self.grad_trial);
                std::mem::swap(&mut self.direction, &mut self.direction_next);
                self.start_next_search(cfg, ctx);
            }
            Err(reason) => {
                self.grad.clone_from(&self.grad_trial);
                self.finish(CgDescentTermination::DirectionUpdateFailed(reason));
            }
        }
    }

    fn set_trial(&mut self, ctx: &mut V::Ctx, alpha: f64) -> bool {
        if !(alpha.is_finite() && alpha > 0.0) {
            return false;
        }
        self.x_trial.clone_from(&self.x);
        self.x_trial.axpy(ctx, alpha, &self.direction);
        self.x_trial.norm_inf(ctx).is_finite()
    }

    fn update_history(&mut self, cfg: &CgDescentConfig, f: f64) -> bool {
        // Equations (26)–(28): update Q_k first, then the running |f|-average C_k.
        let q = 1.0 + cfg.history_decay * self.history_q;
        let c = self.history_c + (f.abs() - self.history_c) / q;
        if !(q.is_finite() && q > 0.0 && c.is_finite()) {
            return false;
        }
        self.history_q = q;
        self.history_c = c;
        true
    }

    fn gradient_tolerance(&self, cfg: &CgDescentConfig) -> f64 {
        cfg.gradient_atol
            .max(cfg.gradient_rtol * self.initial_grad_norm)
    }

    fn count_trial(&mut self) {
        self.current_search_evaluations += 1;
        self.line_search_evaluations += 1;
    }

    fn fail_hager(&mut self, reason: HagerZhangReason) {
        self.finish(CgDescentTermination::LineSearchFailed {
            failure: CgDescentLineSearchFailure::HagerZhang(reason),
            evaluations: self.current_search_evaluations,
        });
    }

    fn fail_more_thuente(&mut self, reason: MoreThuenteReason) {
        self.finish(CgDescentTermination::LineSearchFailed {
            failure: CgDescentLineSearchFailure::MoreThuente(reason),
            evaluations: self.current_search_evaluations,
        });
    }

    fn fail_more_thuente_start(&mut self, reason: MoreThuenteStartError) {
        self.finish(CgDescentTermination::LineSearchFailed {
            failure: CgDescentLineSearchFailure::MoreThuenteStart(reason),
            evaluations: self.current_search_evaluations,
        });
    }

    fn finish(&mut self, reason: CgDescentTermination) {
        self.phase = Phase::Done(reason);
    }
}

fn more_thuente_config(cfg: &CgDescentConfig) -> Result<MoreThuenteConfig, ()> {
    MoreThuenteConfig::new(
        cfg.line_search_config().delta(),
        cfg.line_search_config().sigma(),
        1e-14,
        0.0,
        f64::INFINITY,
    )
    .map_err(|_| ())
}

fn strong_wolfe(
    cfg: &crate::linesearch::HagerZhangConfig,
    phi0: f64,
    dphi0: f64,
    point: Point,
) -> Result<bool, HagerZhangReason> {
    let decrease = point.phi - phi0;
    let sufficient_decrease = cfg.delta() * point.alpha * dphi0;
    let curvature = -cfg.sigma() * dphi0;
    if !(decrease.is_finite() && sufficient_decrease.is_finite() && curvature.is_finite()) {
        return Err(HagerZhangReason::NonFiniteArithmetic);
    }
    Ok(decrease <= sufficient_decrease && point.dphi.abs() <= curvature)
}

#[cfg(test)]
#[path = "state/tests.rs"]
mod tests;
