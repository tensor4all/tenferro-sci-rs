//! The Newton-CG state machine in ask/tell form.
//!
//! Semantics derived from reading SciPy v1.16.3 (commit b9105ccc2237f57acb1060202cd77f6dd264fb34)
//! `scipy/optimize/_optimize.py::_minimize_newtoncg` and `_line_search_wolfe12`, with the line
//! searches of [`crate::linesearch`]; the Rust is not a translation. SciPy is BSD-3-Clause
//! (`LICENSE-BSD-3-Clause-scipy`).
//!
//! # Algorithm
//!
//! Each outer iteration solves the Newton system `H p = -g` by an inner conjugate-gradient
//! loop that needs only Hessian-vector products, then takes a strong-Wolfe line search step
//! along the resulting direction. The inner CG loop follows SciPy's `_minimize_newtoncg`
//! (algorithm 7.1 of Nocedal & Wright, 2nd ed., p. 140): it stops when
//! `‖r‖₁ <= min(0.5, √‖g‖₁) · ‖g‖₁`, when the curvature `dᵀHd` leaves `(3ε, ∞)`, or after
//! `20·n` iterations. A negative curvature at the first inner iteration falls back to the
//! steepest-descent direction `(rᵀr / -dᵀHd) · (-g)`; at a later iteration it stops the
//! inner loop and keeps the current approximate solution.
//!
//! # Ask/tell protocol
//!
//! Two request kinds interleave:
//!
//! - [`Step::HessVec`] asks for the Hessian-vector product `H(x) · p` at the current
//!   iterate. The caller answers by automatic differentiation, by finite differences of
//!   the gradient, in closed form, or by multiplying a cached dense Hessian. Each request
//!   counts one `nhev` (SciPy's `hessp=` counting: one per CG inner iteration).
//! - [`Step::Evaluate`] asks for `f(x)` and its gradient, as in [`crate::bfgs`] and
//!   [`crate::cg`]. The line search is the same `wolfe1` → `wolfe2` fallback.
//!
//! # Order of work
//!
//! 1. The first [`tell`](Self::tell) at `x0` must be finite, else
//!    [`Termination::NonFiniteValue`]. The outer loop's convergence test is
//!    `‖α p‖₁ <= xtol · n` on the *last accepted step* (SciPy's `update_l1norm > xtol`
//!    with `xtol` pre-scaled by `n`), so the first iteration always runs.
//! 2. The CG inner loop asks [`Step::HessVec`] for each product. When it ends (converged,
//!    curvature stop, or negative-curvature fallback), the direction `p = xsupi` goes to
//!    the line search.
//! 3. The line search is the same `wolfe1` → `wolfe2` fallback as [`crate::bfgs`]; its
//!    trial points are [`Step::Evaluate`] requests. A failed search ends with
//!    [`Termination::LineSearchFailed`] (SciPy's `_LineSearchError` → status 2).
//! 4. An accepted step `x += α p` checks `‖α p‖₁ <= xtol · n` ([`Termination::Success`],
//!    SciPy's status 0), then starts the next outer iteration, which checks
//!    `k >= maxiter` at its top ([`Termination::MaxIter`], status 1). The convergence
//!    check runs before the `maxiter` check, so `Success` wins when the last allowed
//!    iteration is also the converging one (SciPy's `while update_l1norm > xtol` is
//!    evaluated before the loop body's `k >= maxiter` test).
//! 5. Exhausting the CG inner loop's `20·n` iterations without meeting any stop
//!    criterion ends with [`Termination::CgNotConverged`] (SciPy's status 3).

use super::config::NewtonCgConfig;
use crate::linesearch::zoom::{
    Reason as ZoomReason, Step as ZoomStep, Termination as ZoomTermination, Zoom,
};
use crate::linesearch::{
    initial_step, MoreThuente, Reason, Step as LsStep, Wolfe1Next, Wolfe1Trials, WOLFE1_MAXITER,
};
use crate::Vector;

/// Why the iteration ended.
///
/// # Examples
///
/// ```
/// use tsci_optimize::newton_cg::Termination;
///
/// assert_ne!(Termination::Success, Termination::MaxIter);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    /// The last accepted step satisfied `‖α p‖₁ <= xtol * n` (SciPy's status 0).
    Success,
    /// `maxiter` iterations were done (SciPy's status 1). Checked at the top of the
    /// outer loop, after the convergence test of the previous accepted step, so
    /// `Success` wins when the last allowed iteration is also the converging one.
    MaxIter,
    /// Neither `wolfe1` nor `wolfe2` found a step (SciPy's `_LineSearchError`, status 2).
    LineSearchFailed,
    /// `f`, `g` or a Hessian-vector product was NaN or infinite: the iteration stops at
    /// the last finite iterate.
    NonFiniteValue,
    /// The CG inner loop exhausted its `20 * n` iterations without meeting any stop
    /// criterion (SciPy's status 3, "CG iterations didn't converge. The Hessian is not
    /// positive definite.").
    CgNotConverged,
}

/// What the caller does next.
///
/// # Examples
///
/// ```
/// use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState, Step};
///
/// let cfg = NewtonCgConfig::scipy_default(2);
/// let state = NewtonCgState::new(&cfg, &mut (), vec![1.0, -1.0]);
/// match state.ask() {
///     Step::Evaluate { x } => assert_eq!(x, &vec![1.0, -1.0]),
///     _ => panic!("nothing is evaluated yet"),
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step<'a, V> {
    /// Compute `f(x)` and its gradient, then call [`NewtonCgState::tell`].
    Evaluate {
        /// The point to evaluate, borrowed from the state.
        x: &'a V,
    },
    /// Compute the Hessian-vector product `H(x) · p`, then call
    /// [`NewtonCgState::tell_hessp`].
    HessVec {
        /// The point at which the Hessian is evaluated (the current iterate).
        x: &'a V,
        /// The vector to multiply the Hessian by (the current CG direction).
        p: &'a V,
    },
    /// The iteration is over.
    Converged(Termination),
}

/// The line search in progress: none, `wolfe1` (Moré–Thuente) or the `wolfe2` fallback (zoom).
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

/// Where the state machine is within one outer iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Waiting for the first evaluation at `x0`.
    Start,
    /// The CG inner loop is in progress: the next ask is a [`Step::HessVec`].
    CgLoop,
    /// The line search is in progress: the next ask is a [`Step::Evaluate`].
    LineSearch,
}

/// The state of a Newton-CG run: iterate, gradient, the CG inner-loop workspace and the
/// line-search state.
///
/// # Examples
///
/// ```
/// use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState};
///
/// let cfg = NewtonCgConfig::scipy_default(2);
/// let state = NewtonCgState::new(&cfg, &mut (), vec![1.0, -1.0]);
/// assert_eq!(state.x(), &vec![1.0, -1.0]);
/// assert_eq!((state.iterations(), state.evaluations()), (0, 0));
/// ```
#[derive(Clone, Debug)]
pub struct NewtonCgState<V> {
    x: V,
    f: f64,
    g: V,
    phase: Phase,
    // CG inner-loop workspace. `cg_b = -g`, `cg_ri` the residual, `cg_psupi` the CG
    // direction, `cg_xsupi` the accumulated solution (the search direction when the loop
    // ends), `cg_ap` the last Hessian-vector product, `cg_dri0 = ri·ri`, `cg_termcond`
    // the stop tolerance, `cg_i` the inner iteration count, `cg_maxiter = 20 * n`.
    cg_b: V,
    cg_ri: V,
    cg_psupi: V,
    cg_xsupi: V,
    cg_ap: V,
    cg_dri0: f64,
    cg_termcond: f64,
    cg_i: usize,
    cg_maxiter: usize,
    // The search direction from the CG loop and the line search in progress.
    p: V,
    search: Search,
    gd0: f64,
    f_old: f64,
    // Trial point and the last evaluated point's values (SciPy's `ScalarFunction` cache).
    x_trial: V,
    x_eval: V,
    compare: V,
    g_last: V,
    f_last: f64,
    f_known: bool,
    g_known: bool,
    f_counted: bool,
    g_counted: bool,
    // Counters.
    iterations: usize,
    nfev: usize,
    njev: usize,
    nhev: usize,
    terminated: Option<Termination>,
}

impl<V: Vector> NewtonCgState<V> {
    /// A state at `x0`; nothing is evaluated yet. The workspace is allocated here by
    /// cloning `x0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState};
    ///
    /// let cfg = NewtonCgConfig::scipy_default(3);
    /// let state = NewtonCgState::new(&cfg, &mut (), vec![0.0; 3]);
    /// assert_eq!(state.x(), &vec![0.0; 3]);
    /// ```
    pub fn new(_cfg: &NewtonCgConfig, _ctx: &mut V::Ctx, x0: V) -> Self {
        Self {
            g: x0.clone(),
            p: x0.clone(),
            cg_b: x0.clone(),
            cg_ri: x0.clone(),
            cg_psupi: x0.clone(),
            cg_xsupi: x0.clone(),
            cg_ap: x0.clone(),
            x_trial: x0.clone(),
            x_eval: x0.clone(),
            compare: x0.clone(),
            g_last: x0.clone(),
            f_last: f64::NAN,
            f_known: false,
            g_known: false,
            f_counted: false,
            g_counted: false,
            x: x0,
            f: f64::NAN,
            phase: Phase::Start,
            cg_dri0: f64::NAN,
            cg_termcond: f64::NAN,
            cg_i: 0,
            cg_maxiter: 0, // set in tell_start from x0.dim()
            search: Search::None,
            gd0: f64::NAN,
            f_old: f64::NAN,
            iterations: 0,
            nfev: 0,
            njev: 0,
            nhev: 0,
            terminated: None,
        }
    }

    /// What to do next: evaluate a point, provide a Hessian-vector product, or the run is
    /// over.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState, Step};
    ///
    /// let cfg = NewtonCgConfig::scipy_default(1);
    /// let state = NewtonCgState::new(&cfg, &mut (), vec![2.0]);
    /// assert!(matches!(state.ask(), Step::Evaluate { .. }));
    /// ```
    pub fn ask(&self) -> Step<'_, V> {
        match self.terminated {
            Some(t) => Step::Converged(t),
            None => match self.phase {
                Phase::Start | Phase::LineSearch => Step::Evaluate { x: &self.x_trial },
                Phase::CgLoop => Step::HessVec {
                    x: &self.x,
                    p: &self.cg_psupi,
                },
            },
        }
    }

    /// Passes `f` and the gradient at the point last asked by [`Step::Evaluate`]; the next
    /// [`ask`](Self::ask) says what is next. Calling it after [`Step::Converged`] does
    /// nothing.
    ///
    /// `tell` follows [`ask`](Self::ask): the values are those of the point that call
    /// returned, and `grad` must have the length of `x0`. A length mismatch is a
    /// programming error: it is caught by a `debug_assert!`, and a release build ends the
    /// run with [`Termination::NonFiniteValue`] instead of reading past a slice.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState, Step};
    ///
    /// let cfg = NewtonCgConfig::scipy_default(1);
    /// let mut state = NewtonCgState::new(&cfg, &mut (), vec![2.0]);
    /// // f(x) = x^2 / 2 at x = 2: f = 2, g = 2
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]);
    /// assert!(matches!(state.ask(), Step::HessVec { .. } | Step::Evaluate { .. }));
    /// ```
    pub fn tell(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        if self.terminated.is_some() {
            return;
        }
        let ok = grad.dim() == self.x.dim();
        debug_assert!(ok, "tell: grad must have the length of x0");
        if !ok {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        // Update the evaluation cache: this point is now the last evaluated one.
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
        self.f_last = f;
        self.f_known = true;
        self.g_last.clone_from(grad);
        self.g_known = true;
        match self.phase {
            Phase::Start => {
                self.count_f();
                self.tell_start(cfg, ctx, f, grad);
            }
            Phase::LineSearch => {
                self.count_f();
                self.tell_trial(cfg, ctx, f);
            }
            Phase::CgLoop => self.stop(Termination::NonFiniteValue),
        }
        self.pump_cached(cfg, ctx);
    }

    /// Passes the Hessian-vector product `H(x) · p` for the [`Step::HessVec`] last asked;
    /// the next [`ask`](Self::ask) says what is next. Calling it after
    /// [`Step::Converged`] does nothing.
    ///
    /// `hp` must have the length of `x0`. A length mismatch is a programming error: it is
    /// caught by a `debug_assert!`, and a release build ends the run with
    /// [`Termination::NonFiniteValue`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState, Step};
    ///
    /// let cfg = NewtonCgConfig::scipy_default(1);
    /// let mut state = NewtonCgState::new(&cfg, &mut (), vec![2.0]);
    /// // f(x) = x^2 / 2: f=2, g=2 at x=2; H(x) = [[1]]
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]);
    /// if let Step::HessVec { p, .. } = state.ask() {
    ///     let hp = vec![p[0]]; // H = [[1]]
    ///     state.tell_hessp(&cfg, &mut (), &hp);
    /// }
    /// ```
    pub fn tell_hessp(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx, hp: &V) {
        if self.terminated.is_some() {
            return;
        }
        if self.phase != Phase::CgLoop {
            // Protocol violation: tell_hessp without a HessVec ask.
            self.stop(Termination::NonFiniteValue);
            return;
        }
        let ok = hp.dim() == self.x.dim();
        debug_assert!(ok, "tell_hessp: hp must have the length of x0");
        if !ok {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        self.nhev += 1;
        self.cg_ap.clone_from(hp);
        self.cg_step(cfg, ctx);
    }

    /// The last accepted iterate (`x0` before the first iteration).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState};
    /// let state = NewtonCgState::new(&NewtonCgConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.x(), &vec![3.0]);
    /// ```
    pub fn x(&self) -> &V {
        &self.x
    }

    /// `f` at [`x`](Self::x); NaN before the first `tell`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState};
    /// let state = NewtonCgState::new(&NewtonCgConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert!(state.f().is_nan());
    /// ```
    pub fn f(&self) -> f64 {
        self.f
    }

    /// The gradient at [`x`](Self::x).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState};
    /// let state = NewtonCgState::new(&NewtonCgConfig::scipy_default(2), &mut (), vec![3.0, 4.0]);
    /// assert_eq!(state.grad().len(), 2);
    /// ```
    pub fn grad(&self) -> &V {
        &self.g
    }

    /// The current search direction `p` (the CG inner-loop result).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState};
    /// let state = NewtonCgState::new(&NewtonCgConfig::scipy_default(2), &mut (), vec![3.0, 4.0]);
    /// assert_eq!(state.direction().len(), 2);
    /// ```
    pub fn direction(&self) -> &V {
        &self.p
    }

    /// Accepted iterations (SciPy's `nit`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState};
    /// let state = NewtonCgState::new(&NewtonCgConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.iterations(), 0);
    /// ```
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Evaluations passed to [`tell`](Self::tell) so far (SciPy's `nfev`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState};
    /// let state = NewtonCgState::new(&NewtonCgConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.evaluations(), 0);
    /// ```
    pub fn evaluations(&self) -> usize {
        self.nfev
    }

    /// Gradient evaluations SciPy would count (its `njev`): the start and every line-search
    /// trial that requests a gradient.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState};
    /// let state = NewtonCgState::new(&NewtonCgConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.gradient_requests(), 0);
    /// ```
    pub fn gradient_requests(&self) -> usize {
        self.njev
    }

    /// Hessian-vector product requests (SciPy's `nhev` for the `hessp=` path): one per CG
    /// inner iteration.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState};
    /// let state = NewtonCgState::new(&NewtonCgConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.hess_vec_requests(), 0);
    /// ```
    pub fn hess_vec_requests(&self) -> usize {
        self.nhev
    }

    /// Why the run ended, `None` while it is running.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::newton_cg::{NewtonCgConfig, NewtonCgState};
    /// let state = NewtonCgState::new(&NewtonCgConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.termination(), None);
    /// ```
    pub fn termination(&self) -> Option<Termination> {
        self.terminated
    }
}

impl<V: Vector> NewtonCgState<V> {
    /// Counts the function evaluation SciPy would count at the last evaluated point,
    /// unless it already did there (its `ScalarFunction` cache).
    fn count_f(&mut self) {
        if !self.f_counted {
            self.f_counted = true;
            self.nfev += 1;
        }
    }

    /// Counts the gradient evaluation SciPy would count at the last evaluated point,
    /// unless it already did there (its `ScalarFunction` cache). Called only where the
    /// line search actually requests the gradient: the start, every `wolfe1` trial,
    /// `ZoomStep::Dphi`, and `ZoomReason::MaxIterLastTrial` with finite `phi`.
    fn count_grad(&mut self) {
        if !self.g_counted {
            self.g_counted = true;
            self.njev += 1;
        }
    }

    /// Whether the current trial point equals the last evaluated point.
    fn trial_matches_eval(&mut self, ctx: &mut V::Ctx) -> bool {
        self.compare.clone_from(&self.x_trial);
        self.compare.axpy(ctx, -1.0, &self.x_eval);
        self.compare.norm_inf(ctx) == 0.0
    }

    /// Feeds cached values to the line search while the trial point equals the last
    /// evaluated point (SciPy's `ScalarFunction` cache): the caller is not asked again
    /// and no evaluation is counted.
    fn pump_cached(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx) {
        loop {
            if self.terminated.is_some() || self.phase != Phase::LineSearch {
                return;
            }
            if !self.trial_matches_eval(ctx) {
                return;
            }
            if !self.f_known || !self.g_known {
                return;
            }
            // The trial point is the last evaluated one: feed the stored values to the
            // search without asking the caller and without counting an evaluation.
            let f = self.f_last;
            self.tell_trial(cfg, ctx, f);
        }
    }

    /// Ends the run with `t`, the iterate untouched.
    fn stop(&mut self, t: Termination) {
        self.search = Search::None;
        self.terminated = Some(t);
    }

    /// The evaluation at `x0`: finiteness, then the first outer iteration.
    fn tell_start(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        self.count_grad();
        let gnorm = grad.norm_inf(ctx);
        if !(f.is_finite() && gnorm.is_finite()) {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        self.f = f;
        self.g.clone_from(grad);
        self.cg_maxiter = 20usize.saturating_mul(self.x.dim()).max(1);
        self.start_outer(cfg, ctx);
    }

    /// Starts one outer iteration: initialize the CG inner loop and ask for the first
    /// Hessian-vector product.
    fn start_outer(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx) {
        // SciPy checks maxiter at the top of the while loop.
        if self.iterations >= cfg.maxiter() {
            self.stop(Termination::MaxIter);
            return;
        }
        // b = -g, maggrad = ||b||_1, eta = min(0.5, sqrt(maggrad)), termcond = eta * maggrad
        self.cg_b.clone_from(&self.g);
        self.cg_b.scale(ctx, -1.0);
        let maggrad = self.cg_b.norm_l1(ctx);
        if !maggrad.is_finite() {
            self.stop(Termination::NonFiniteValue);
            return;
        }
        let eta = 0.5f64.min(maggrad.sqrt());
        self.cg_termcond = eta * maggrad;
        // xsupi = 0, ri = -b = g, psupi = -ri = -g, i = 0, dri0 = ri·ri
        self.cg_xsupi.clone_from(&self.cg_b);
        self.cg_xsupi.scale(ctx, 0.0);
        self.cg_ri.clone_from(&self.g);
        self.cg_psupi.clone_from(&self.g);
        self.cg_psupi.scale(ctx, -1.0);
        self.cg_i = 0;
        self.cg_dri0 = self.cg_ri.dot(ctx, &self.cg_ri);
        if !self.cg_dri0.is_finite() {
            self.stop(Termination::NonFiniteValue);
            return;
        }
        self.phase = Phase::CgLoop;
        self.cg_check_or_ask(cfg, ctx);
    }

    /// Top of the CG inner loop: check the stop criteria, then ask for the next
    /// Hessian-vector product or leave the loop for the line search.
    fn cg_check_or_ask(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx) {
        // Convergence: ||ri||_1 <= termcond
        let ri_l1 = self.cg_ri.norm_l1(ctx);
        if !ri_l1.is_finite() {
            self.stop(Termination::NonFiniteValue);
            return;
        }
        if ri_l1 <= self.cg_termcond {
            self.cg_done(cfg, ctx);
            return;
        }
        // Exhausted the cg_maxiter budget: SciPy's for...else clause.
        if self.cg_i >= self.cg_maxiter {
            self.stop(Termination::CgNotConverged);
        }
        // Otherwise the next ask() returns Step::HessVec { x, p: &cg_psupi }.
        // (phase is already Phase::CgLoop.)
    }

    /// Processes one Hessian-vector product `Ap = H(x) · psupi` in the CG inner loop.
    fn cg_step(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx) {
        // curv = psupi · Ap
        let curv = self.cg_psupi.dot(ctx, &self.cg_ap);
        if !curv.is_finite() {
            self.stop(Termination::NonFiniteValue);
            return;
        }
        let eps3 = 3.0 * f64::EPSILON;
        if 0.0 <= curv && curv <= eps3 {
            // Curvature too small: stop the inner loop, keep the current xsupi.
            self.cg_done(cfg, ctx);
            return;
        }
        if curv < 0.0 {
            if self.cg_i == 0 {
                // First inner iteration: fall back to steepest descent.
                // xsupi = dri0 / (-curv) * b
                self.cg_xsupi.clone_from(&self.cg_b);
                self.cg_xsupi.scale(ctx, self.cg_dri0 / (-curv));
            }
            // At a later iteration: keep the current xsupi.
            self.cg_done(cfg, ctx);
            return;
        }
        // alphai = dri0 / curv
        let alphai = self.cg_dri0 / curv;
        // xsupi += alphai * psupi
        self.cg_xsupi.axpy(ctx, alphai, &self.cg_psupi);
        // ri += alphai * Ap
        self.cg_ri.axpy(ctx, alphai, &self.cg_ap);
        // dri1 = ri·ri, betai = dri1 / dri0, psupi = -ri + betai * psupi
        let dri1 = self.cg_ri.dot(ctx, &self.cg_ri);
        if !dri1.is_finite() {
            self.stop(Termination::NonFiniteValue);
            return;
        }
        let betai = dri1 / self.cg_dri0;
        // psupi = -ri + betai * psupi: scale psupi by betai, then add -ri
        self.cg_psupi.scale(ctx, betai);
        self.cg_psupi.axpy(ctx, -1.0, &self.cg_ri);
        self.cg_i += 1;
        self.cg_dri0 = dri1;
        // Back to the top of the CG loop.
        self.cg_check_or_ask(cfg, ctx);
    }

    /// The CG inner loop ended: `p = xsupi` goes to the line search.
    fn cg_done(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx) {
        self.p.clone_from(&self.cg_xsupi);
        self.gd0 = self.g.dot(ctx, &self.p);
        if !self.gd0.is_finite() {
            self.stop(Termination::NonFiniteValue);
            return;
        }
        self.start_search(cfg, ctx);
    }

    /// Starts the line search along `p` with SciPy's initial step.
    fn start_search(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx) {
        let alpha0 = initial_step(self.f, Some(self.f_old), self.gd0);
        match MoreThuente::start(cfg.line_search(), self.f, self.gd0, alpha0) {
            Ok((ls, LsStep::Evaluate { alpha })) => {
                self.search = Search::Wolfe1 {
                    ls,
                    trials: Wolfe1Trials::new(WOLFE1_MAXITER),
                };
                self.phase = Phase::LineSearch;
                self.set_trial(ctx, alpha);
            }
            Ok((_, LsStep::Done(_))) | Err(_) => self.start_wolfe2(cfg, ctx),
        }
    }

    /// SciPy's `_line_search_wolfe12` fallback: `scalar_search_wolfe2` with the inputs
    /// `wolfe1` had.
    fn start_wolfe2(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx) {
        let alpha0 = initial_step(self.f, Some(self.f_old), self.gd0);
        match Zoom::start(cfg.zoom_line_search(), self.f, self.gd0, alpha0) {
            Ok((ls, step)) => {
                self.search = Search::Wolfe2 { ls };
                self.phase = Phase::LineSearch;
                self.zoom_next(cfg, ctx, step);
            }
            Err(_) => self.stop(Termination::LineSearchFailed),
        }
    }

    /// An evaluation at a trial point of the line search in progress.
    fn tell_trial(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx, f: f64) {
        match self.search {
            Search::Wolfe1 { .. } => self.step_wolfe1(cfg, ctx, f),
            Search::Wolfe2 { ls } => {
                let mut ls = ls;
                let next = ls.tell_phi(cfg.zoom_line_search(), f);
                self.search = Search::Wolfe2 { ls };
                self.zoom_next(cfg, ctx, next);
            }
            Search::None => self.stop(Termination::LineSearchFailed),
        }
    }

    /// One `wolfe1` trial. Every `wolfe1` end that is not a converged step goes to `wolfe2`.
    fn step_wolfe1(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx, f: f64) {
        // `wolfe1` asks φ' at every trial, together with φ.
        self.count_grad();
        if f == f64::INFINITY {
            self.start_wolfe2(cfg, ctx);
            return;
        }
        if !f.is_finite() {
            self.stop(Termination::NonFiniteValue);
            return;
        }
        let dphi = self.g_last.dot(ctx, &self.p);
        if !dphi.is_finite() {
            self.stop(Termination::NonFiniteValue);
            return;
        }
        let next = match &mut self.search {
            Search::Wolfe1 { ls, trials } => trials.tell(ls, cfg.line_search(), f, dphi),
            _ => return,
        };
        match next {
            Wolfe1Next::Evaluate { alpha } => self.set_trial(ctx, alpha),
            Wolfe1Next::MaxIter => self.start_wolfe2(cfg, ctx),
            Wolfe1Next::Done(t) => match t.reason {
                Reason::NonFiniteValue => self.stop(Termination::NonFiniteValue),
                r if r.is_converged() => self.accept(cfg, ctx, f, t.alpha),
                _ => self.start_wolfe2(cfg, ctx),
            },
        }
    }

    /// Drives `zoom` until it needs a point from the caller, or ends.
    fn zoom_next(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx, first: ZoomStep) {
        let mut step = first;
        loop {
            let Search::Wolfe2 { mut ls } = self.search else {
                return;
            };
            step = match step {
                ZoomStep::Phi { alpha } => {
                    self.set_trial(ctx, alpha);
                    return;
                }
                ZoomStep::Dphi { .. } => {
                    self.count_grad();
                    let dphi = self.g_last.dot(ctx, &self.p);
                    if !dphi.is_finite() {
                        self.stop(Termination::NonFiniteValue);
                        return;
                    }
                    let next = ls.tell_dphi(cfg.zoom_line_search(), dphi);
                    self.search = Search::Wolfe2 { ls };
                    next
                }
                ZoomStep::ExtraCondition { .. } => {
                    let next = ls.tell_extra(cfg.zoom_line_search(), true);
                    self.search = Search::Wolfe2 { ls };
                    next
                }
                ZoomStep::Done(t) => {
                    self.zoom_done(cfg, ctx, t);
                    return;
                }
            };
        }
    }

    /// The end of `wolfe2`.
    fn zoom_done(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx, t: ZoomTermination) {
        match t.reason {
            ZoomReason::Converged => self.accept(cfg, ctx, t.phi, t.alpha),
            ZoomReason::MaxIterLastTrial => {
                if !t.phi.is_finite() {
                    self.stop(Termination::NonFiniteValue);
                    return;
                }
                // SciPy: `gfkp1 = myfprime(xkp1)` for a step `wolfe2` returned without φ'.
                self.count_grad();
                self.accept(cfg, ctx, t.phi, t.alpha);
            }
            ZoomReason::ZoomMaxIter | ZoomReason::RoundingErrors | ZoomReason::NonFiniteStep => {
                self.stop(Termination::LineSearchFailed)
            }
            ZoomReason::NonFiniteValue => self.stop(Termination::NonFiniteValue),
        }
    }

    /// `x_trial = x + α p`.
    fn set_trial(&mut self, ctx: &mut V::Ctx, alpha: f64) {
        self.x_trial.clone_from(&self.x);
        self.x_trial.axpy(ctx, alpha, &self.p);
    }

    /// Takes the trial `(x_trial, f, g_last)` as the iterate and runs SciPy's tests.
    fn accept(&mut self, cfg: &NewtonCgConfig, ctx: &mut V::Ctx, f: f64, alpha: f64) {
        // update = α p; update_l1norm = ||α p||_1 = |α| * ||p||_1
        let update_l1 = alpha.abs() * self.p.norm_l1(ctx);
        self.f_old = self.f;
        self.x.clone_from(&self.x_trial);
        self.g.clone_from(&self.g_last);
        self.f = f;
        self.search = Search::None;
        self.iterations += 1;
        // SciPy: while update_l1norm > xtol (with xtol pre-scaled by n).
        // The loop condition is checked at the top; here we check after accepting.
        // NaN is checked first: `!(NaN > xtol)` would be true and silently report
        // success, so the NaN case is separated out (SciPy's status 3).
        let n = self.x.dim() as f64;
        let xtol_scaled = cfg.xtol() * n;
        if f.is_nan() || update_l1.is_nan() {
            self.stop(Termination::NonFiniteValue);
            return;
        }
        if update_l1 <= xtol_scaled {
            self.stop(Termination::Success);
            return;
        }
        // Continue to the next outer iteration (which checks maxiter at its top).
        self.start_outer(cfg, ctx);
    }
}
