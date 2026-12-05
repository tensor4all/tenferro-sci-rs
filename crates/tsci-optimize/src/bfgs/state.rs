//! The BFGS state machine in ask/tell form.
//!
//! Semantics derived from reading SciPy v1.16.3 (commit b9105ccc2237f57acb1060202cd77f6dd264fb34)
//! `scipy/optimize/_optimize.py::_minimize_bfgs` and `_line_search_wolfe12` (both branches: `wolfe1` and the `wolfe2` fallback),
//! `scipy/optimize/_differentiable_functions.py::ScalarFunction` (the evaluation cache), with the line searches of
//! [`crate::linesearch`]; the update is written independently, see
//! [`inverse_update`](crate::bfgs::inverse_update). Optim.jl and LineSearches.jl are references
//! only; nothing is ported from them.
//!
//! # Order of work in `tell`
//!
//! 1. the first evaluation (at `x0`) must be finite, else the run ends with [`Termination::NonFiniteValue`]; then
//!    `‖g‖∞ <= gtol` is [`Termination::GradTol`] and otherwise the first search starts with `p = −g`
//!    (`H = I`), the old value `f₀ + ‖g‖₂/2` and SciPy's first trial step;
//! 2. later evaluations go to the search in progress (φ = f, φ' = gᵀp). `wolfe1` ([`crate::linesearch::MoreThuente`] with the
//!    trial counting of `scalar_search_wolfe1`) ends the run on a NaN or `−inf` φ or a non-finite φ'; a `+inf` φ (tested
//!    first) and every other end without a converged step (a warning, the 100-trial limit, a start refused) start
//!    `wolfe2` ([`crate::linesearch::zoom::Zoom`]) with the inputs `wolfe1` had. Its φ' requests are answered from the gradient of the
//!    tell that caused them. It maps as: `Converged` accepts; `MaxIterLastTrial` accepts if φ is finite (not a Wolfe step; its
//!    gradient request, SciPy's `myfprime(xkp1)`, is counted) and ends with `NonFiniteValue`, applying nothing, if φ is `+inf`;
//!    `ZoomMaxIter`, `RoundingErrors` and `NonFiniteStep` are [`Termination::LineSearchFailed`]; `NonFiniteValue` is
//!    [`Termination::NonFiniteValue`]. A trial point equal to the last evaluated one is answered from the stored values
//!    without asking (SciPy's cache; see the [module docs](crate::bfgs));
//! 3. an accepted step `s = α p`, `y = g₊ − g`, then SciPy's order: `‖g‖∞ <= gtol`, `α‖p‖₂ <= xrtol (xrtol + ‖x‖₂)`,
//!    (a non-finite `f` cannot get here: the searches refuse it), the update (skipped for `yᵀs <= 0`), and only then `k >= maxiter`; a
//!    break on the first two tests and the `maxiter` test both end the run, and `MaxIter` wins on the last allowed iteration.

use super::config::BfgsConfig;
use super::inverse_hessian::InverseHessian;
use super::update::{inverse_update, neg_apply};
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
/// use tsci_optimize::bfgs::Termination;
///
/// assert_ne!(Termination::GradTol, Termination::StepTol);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    /// `‖g‖∞ <= gtol`.
    GradTol,
    /// The last step satisfied `α‖p‖₂ <= xrtol (xrtol + ‖x‖₂)`.
    StepTol,
    /// `maxiter` iterations were done. As in SciPy this wins over [`Termination::GradTol`] when the
    /// last allowed iteration is the converging one.
    MaxIter,
    /// Neither `wolfe1` nor `wolfe2` found a step (SciPy's `warnflag = 2`): `wolfe2` ended with its zoom phase exhausted, with
    /// rounding errors, or on a non-finite step. No step is taken and `x` is the last accepted iterate.
    LineSearchFailed,
    /// `f` or `g` was NaN or infinite at a trial point (#38, option (b)), or `gᵀp` was (a finite `f` and gradient
    /// whose dot product overflows): the iteration stops at the last finite iterate, which is what `x`, `f` and `g`
    /// hold. A `+inf` value is not a stop in `wolfe1` (it starts `wolfe2`) nor in `wolfe2` (a failed trial). It is one at
    /// the last trial of an exhausted `wolfe2` bracketing phase, a step SciPy takes and the port does not apply. (A release build also reports it for a [`BfgsState::tell`] whose gradient has the wrong length, a
    /// programming error that debug builds assert.)
    NonFiniteValue,
}

/// What the caller does next.
///
/// # Examples
///
/// ```
/// use tsci_optimize::bfgs::{BfgsConfig, BfgsState, Step};
///
/// let cfg = BfgsConfig::scipy_default(2);
/// let state = BfgsState::new(&cfg, &mut (), vec![1.0, -1.0]);
/// match state.ask() {
///     Step::Evaluate { x } => assert_eq!(x, &vec![1.0, -1.0]),
///     Step::Converged(t) => panic!("nothing is evaluated yet, got {t:?}"),
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step<'a, V> {
    /// Compute `f(x)` and its gradient, then call [`BfgsState::tell`].
    Evaluate {
        /// The point to evaluate, borrowed from the state.
        x: &'a V,
    },
    /// The iteration is over.
    Converged(Termination),
}

/// The line search in progress: none, `wolfe1` (Moré–Thuente with its trial counting) or the `wolfe2` fallback (zoom).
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

/// The state of a BFGS run: iterate, gradient, direction and the dense inverse Hessian
/// approximation ([`InverseHessian`], host memory).
///
/// **Dense BFGS is host-only because its state is dense.** `V` must therefore expose its entries (`AsRef<[f64]>`,
/// `AsMut<[f64]>`) because the dense matrix product `H g` needs them; this is a bound of this state alone, not of
/// [`Vector`] and not of [`Optimizer`](crate::Optimizer) (decision on #42: `AsRef<[f64]>` is a host-memory promise that
/// every future device `Vector` would have to fake; revisit when `tenferro-optimize` needs a device BFGS).
///
/// # Examples
///
/// ```
/// use tsci_optimize::bfgs::{BfgsConfig, BfgsState};
///
/// let cfg = BfgsConfig::scipy_default(2);
/// let state = BfgsState::new(&cfg, &mut (), vec![1.0, -1.0]);
/// assert_eq!(state.x(), &vec![1.0, -1.0]);
/// assert_eq!((state.iterations(), state.evaluations()), (0, 0));
/// assert_eq!(state.inverse_hessian().dim(), 2);
/// ```
#[derive(Clone, Debug)]
pub struct BfgsState<V> {
    x: V,
    f: f64,
    g: V,
    p: V,
    h: InverseHessian,
    // Workspace, allocated in `new` (cloned from `x0`).
    x_trial: V,
    s: V,
    y: V,
    // The last evaluated point's values (SciPy's `ScalarFunction` cache): `x_trial` is the point, `x_trial_known` says that
    // `f_last` and `g_last` belong to it, `g_counted` that SciPy would already have counted its gradient.
    g_last: V,
    f_last: f64,
    x_trial_known: bool,
    g_counted: bool,
    // The search in progress (plain data, no allocation), its `φ'(0) = gᵀp`, and SciPy's `old_old_fval` (the value at the
    // previous iterate, or `f₀ + ‖g₀‖₂/2` for the first search).
    search: Search,
    gd0: f64,
    f_old: f64,
    iterations: usize,
    nfev: usize,
    njev: usize,
    terminated: Option<Termination>,
}

impl<V: Vector + AsRef<[f64]> + AsMut<[f64]>> BfgsState<V> {
    /// A state at `x0` with `H = I`; nothing is evaluated yet. The workspace is allocated here
    /// by cloning `x0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::bfgs::{BfgsConfig, BfgsState};
    ///
    /// let cfg = BfgsConfig::scipy_default(3);
    /// let state = BfgsState::new(&cfg, &mut (), vec![0.0; 3]);
    /// assert_eq!(state.inverse_hessian().dim(), 3);
    /// ```
    pub fn new(_cfg: &BfgsConfig, _ctx: &mut V::Ctx, x0: V) -> Self {
        let n = x0.as_ref().len();
        Self {
            g: x0.clone(),
            p: x0.clone(),
            x_trial: x0.clone(),
            s: x0.clone(),
            y: x0.clone(),
            g_last: x0.clone(),
            f_last: f64::NAN,
            x_trial_known: false,
            g_counted: false,
            x: x0,
            f: f64::NAN,
            h: InverseHessian::identity(n),
            search: Search::None,
            gd0: f64::NAN,
            f_old: f64::NAN,
            iterations: 0,
            nfev: 0,
            njev: 0,
            terminated: None,
        }
    }

    /// What to do next: evaluate a point, or the run is over.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::bfgs::{BfgsConfig, BfgsState, Step};
    ///
    /// let cfg = BfgsConfig::scipy_default(1);
    /// let state = BfgsState::new(&cfg, &mut (), vec![2.0]);
    /// assert!(matches!(state.ask(), Step::Evaluate { .. }));
    /// ```
    pub fn ask(&self) -> Step<'_, V> {
        match self.terminated {
            Some(t) => Step::Converged(t),
            None => Step::Evaluate { x: &self.x_trial },
        }
    }

    /// Passes `f` and the gradient at the point last asked; the next [`ask`](Self::ask) says what is next. Calling it
    /// after [`Step::Converged`] does nothing.
    ///
    /// `tell` follows [`ask`](Self::ask): the values are those of the point that call returned, and `grad` must have the
    /// length of `x0`. A length mismatch is a programming error: it is caught by a `debug_assert!`, and a release build
    /// ends the run with [`Termination::NonFiniteValue`] instead of reading past a slice.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::bfgs::{BfgsConfig, BfgsState, Step};
    ///
    /// let cfg = BfgsConfig::scipy_default(1);
    /// let mut state = BfgsState::new(&cfg, &mut (), vec![2.0]);
    /// // f(x) = x^2 / 2 at x = 2: f = 2, g = 2
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]);
    /// assert!(matches!(state.ask(), Step::Evaluate { x } if x[0] != 2.0));
    /// ```
    pub fn tell(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        if self.terminated.is_some() {
            return;
        }
        let ok = grad.as_ref().len() == self.x.as_ref().len();
        debug_assert!(ok, "tell: grad must have the length of x0");
        if !ok {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        self.nfev += 1;
        // this point is now the last evaluated one, its gradient not yet counted
        self.f_last = f;
        self.g_last.clone_from(grad);
        self.x_trial_known = true;
        self.g_counted = false;
        if self.nfev == 1 {
            self.tell_start(cfg, ctx, f, grad);
        } else {
            self.tell_trial(cfg, ctx, f);
        }
    }

    /// The last accepted iterate (`x0` before the first iteration).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(1), &mut (), vec![3.0]);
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
    /// # use tsci_optimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(1), &mut (), vec![3.0]);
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
    /// # use tsci_optimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(2), &mut (), vec![3.0, 4.0]);
    /// assert_eq!(state.grad().len(), 2);
    /// ```
    pub fn grad(&self) -> &V {
        &self.g
    }

    /// The search direction `p = −H g` of the current iteration.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(2), &mut (), vec![3.0, 4.0]);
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
    /// # use tsci_optimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(1), &mut (), vec![3.0]);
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
    /// # use tsci_optimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.evaluations(), 0);
    /// ```
    pub fn evaluations(&self) -> usize {
        self.nfev
    }

    /// Gradient evaluations SciPy would count (its `njev`): the start, every `wolfe1` trial (also the trial that meets `+inf` and
    /// starts `wolfe2`), every φ' request of `wolfe2`, and the gradient SciPy fetches for a `wolfe2` step that is its last trial (not
    /// when that step is refused for `f = +inf`). A request at a point whose gradient was already counted, and a point answered from
    /// the cache of the last evaluation, add nothing. The ask/tell caller computes a gradient on every [`tell`](Self::tell) anyway, so this is a
    /// parity counter with SciPy's `njev`, not a cost: [`evaluations`](Self::evaluations) is the number of tells.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.gradient_requests(), 0);
    /// ```
    pub fn gradient_requests(&self) -> usize {
        self.njev
    }

    /// Why the run ended, `None` while it is running.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.termination(), None);
    /// ```
    pub fn termination(&self) -> Option<super::Termination> {
        self.terminated
    }

    /// The current inverse Hessian approximation `H` (`H = I` before the first update).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(2), &mut (), vec![3.0, 4.0]);
    /// let h = state.inverse_hessian();
    /// assert_eq!((h.get(0, 0), h.get(0, 1), h.get(1, 1)), (Some(1.0), Some(0.0), Some(1.0)));
    /// ```
    pub fn inverse_hessian(&self) -> &InverseHessian {
        &self.h
    }
}

impl<V: Vector + AsRef<[f64]> + AsMut<[f64]>> BfgsState<V> {
    /// Counts the gradient SciPy would request at the last evaluated point, unless it already did there (its
    /// `ScalarFunction` keeps `g_updated` per point).
    fn count_grad(&mut self) {
        if !self.g_counted {
            self.g_counted = true;
            self.njev += 1;
        }
    }

    /// The evaluation at `x0`: finiteness, gradient test, first search.
    fn tell_start(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        self.count_grad();
        // `norm_inf` is NaN for a NaN entry and infinite for an infinite one.
        let gnorm = grad.norm_inf(ctx);
        if !(f.is_finite() && gnorm.is_finite()) {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        self.f = f;
        self.g.clone_from(grad);
        if gnorm <= cfg.gtol() {
            self.terminated = Some(Termination::GradTol);
            return;
        }
        // SciPy: `old_old_fval = old_fval + norm(gfk) / 2`
        self.f_old = f + grad.norm(ctx) / 2.0;
        let flow = self.start_search(cfg, ctx);
        self.run(cfg, ctx, flow);
    }

    /// Follows the cache: while the next trial point is the one just evaluated, answers the search from the stored
    /// `f_last` and `g_last` without asking the caller and without counting an evaluation.
    fn run(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx, mut flow: Flow) {
        while let Flow::Cached = flow {
            flow = self.search_step(cfg, ctx, self.f_last);
        }
    }

    /// An evaluation at a trial point of the search in progress.
    fn tell_trial(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx, f: f64) {
        let flow = self.search_step(cfg, ctx, f);
        self.run(cfg, ctx, flow);
    }

    /// Tells the search in progress the value `f` and the gradient `g_last` at `x_trial`.
    fn search_step(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx, f: f64) -> Flow {
        match self.search {
            Search::Wolfe1 { .. } => self.step_wolfe1(cfg, ctx, f),
            Search::Wolfe2 { ls } => {
                let mut ls = ls;
                let next = ls.tell_phi(cfg.zoom_line_search(), f);
                self.search = Search::Wolfe2 { ls };
                self.zoom_next(cfg, ctx, next)
            }
            // a tell without a search in progress: nothing to do (ask/tell protocol violation)
            Search::None => Flow::Stop,
        }
    }

    /// One `wolfe1` trial. Every `wolfe1` end that is not a converged step goes to `wolfe2`.
    fn step_wolfe1(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx, f: f64) -> Flow {
        // `wolfe1` asks φ' at every trial, together with φ
        self.count_grad();
        // Q1: a `+inf` φ is a failed trial, tested before φ' (`φ' = inf·1 + inf·0` can be NaN); NaN and `-inf` φ and a
        // non-finite φ' with a finite φ end the run in `MoreThuente`
        if f == f64::INFINITY {
            return self.start_wolfe2(cfg, ctx);
        }
        let dphi = self.g_last.dot(ctx, &self.p);
        let next = match &mut self.search {
            Search::Wolfe1 { ls, trials } => trials.tell(ls, cfg.line_search(), f, dphi),
            Search::Wolfe2 { .. } | Search::None => return Flow::Stop,
        };
        match next {
            Wolfe1Next::Evaluate { alpha } => self.set_trial(ctx, alpha),
            // `wolfe1` returned `None` (limit of trials)
            Wolfe1Next::MaxIter => self.start_wolfe2(cfg, ctx),
            Wolfe1Next::Done(t) => match t.reason {
                Reason::NonFiniteValue => self.stop(Termination::NonFiniteValue),
                r if r.is_converged() => self.accept(cfg, ctx, f, t.alpha),
                // a warning of `wolfe1`
                _ => self.start_wolfe2(cfg, ctx),
            },
        }
    }

    /// SciPy's `_line_search_wolfe12` fallback: `scalar_search_wolfe2` with the inputs `wolfe1` had (`φ(0)`, `φ'(0)`, and the
    /// same first step from `old_old_fval`).
    fn start_wolfe2(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx) -> Flow {
        let alpha0 = initial_step(self.f, Some(self.f_old), self.gd0);
        match Zoom::start(cfg.zoom_line_search(), self.f, self.gd0, alpha0) {
            Ok((ls, step)) => {
                self.search = Search::Wolfe2 { ls };
                self.zoom_next(cfg, ctx, step)
            }
            // non-finite inputs or a negative first step: not reachable (`φ(0)`, `φ'(0)` are finite, `initial_step` is
            // not negative), the run fails rather than panics
            Err(_) => self.stop(Termination::LineSearchFailed),
        }
    }

    /// Drives `zoom` until it needs a point from the caller (or the cache), or ends. A `Dphi` request is answered from
    /// the gradient of the tell that triggered it (the same point), and counted like SciPy counts it.
    fn zoom_next(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx, first: ZoomStep) -> Flow {
        let mut step = first;
        loop {
            let Search::Wolfe2 { mut ls } = self.search else {
                return Flow::Stop;
            };
            step = match step {
                ZoomStep::Phi { alpha } => return self.set_trial(ctx, alpha),
                ZoomStep::Dphi { .. } => {
                    self.count_grad();
                    let dphi = self.g_last.dot(ctx, &self.p);
                    let next = ls.tell_dphi(cfg.zoom_line_search(), dphi);
                    self.search = Search::Wolfe2 { ls };
                    next
                }
                // not reachable: the extra condition is off. Defensive: accept the point, never panic.
                ZoomStep::ExtraCondition { .. } => {
                    let next = ls.tell_extra(cfg.zoom_line_search(), true);
                    self.search = Search::Wolfe2 { ls };
                    next
                }
                ZoomStep::Done(t) => return self.zoom_done(cfg, ctx, t),
            };
        }
    }

    /// The end of `wolfe2` (the mapping of `Reason`).
    fn zoom_done(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx, t: ZoomTermination) -> Flow {
        match t.reason {
            // `t.phi` is the value of the last tell, `g_last` its gradient
            ZoomReason::Converged => self.accept(cfg, ctx, t.phi, t.alpha),
            ZoomReason::MaxIterLastTrial => {
                // Q2: a `+inf` φ at the last trial is not a step; nothing is applied
                if !t.phi.is_finite() {
                    return self.stop(Termination::NonFiniteValue);
                }
                // SciPy: `gfkp1 = myfprime(xkp1)` for a step `wolfe2` returned without φ'
                self.count_grad();
                self.accept(cfg, ctx, t.phi, t.alpha)
            }
            ZoomReason::ZoomMaxIter | ZoomReason::RoundingErrors | ZoomReason::NonFiniteStep => {
                self.stop(Termination::LineSearchFailed)
            }
            ZoomReason::NonFiniteValue => self.stop(Termination::NonFiniteValue),
        }
    }

    /// Ends the run with `t`, the iterate untouched.
    fn stop(&mut self, t: Termination) -> Flow {
        self.search = Search::None;
        self.terminated = Some(t);
        Flow::Stop
    }

    /// `x_trial = x + α p`. Answers `Cached` if that is, componentwise (`==`, as `np.array_equal`), the point last evaluated,
    /// else the caller is asked for it.
    fn set_trial(&mut self, ctx: &mut V::Ctx, alpha: f64) -> Flow {
        // the candidate is built in `s` (free until `accept`), so that `x_trial` still holds the last evaluated point
        self.s.clone_from(&self.x);
        self.s.axpy(ctx, alpha, &self.p);
        let hit = self.x_trial_known
            && self
                .s
                .as_ref()
                .iter()
                .zip(self.x_trial.as_ref())
                .all(|(a, b)| a == b);
        self.x_trial.clone_from(&self.s);
        if hit {
            Flow::Cached
        } else {
            self.x_trial_known = false;
            Flow::Ask
        }
    }

    /// Takes the trial `(x_trial, f, g_last)` as the iterate and runs SciPy's tests and the update in its order.
    fn accept(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx, f: f64, alpha: f64) -> Flow {
        // s = α p, y = g₊ − g (before g is overwritten)
        self.s.clone_from(&self.p);
        self.s.scale(ctx, alpha);
        self.y.clone_from(&self.g_last);
        self.y.axpy(ctx, -1.0, &self.g);
        // SciPy: `old_old_fval` is the value at the start of the search, `old_fval` the new one
        self.f_old = self.f;
        self.x.clone_from(&self.x_trial);
        self.g.clone_from(&self.g_last);
        self.f = f;
        self.search = Search::None;
        self.iterations += 1;
        let done = self.iterations >= cfg.maxiter();

        let finish = |t: Termination| if done { Termination::MaxIter } else { t };
        if self.g.norm_inf(ctx) <= cfg.gtol() {
            return self.stop(finish(Termination::GradTol));
        }
        let xr = cfg.xrtol();
        if alpha * self.p.norm(ctx) <= xr * (xr + self.x.norm(ctx)) {
            return self.stop(finish(Termination::StepTol));
        }
        // A non-finite `f` cannot reach this point (a search refuses it, and so does the last-trial rule), SciPy's test of it
        // has no counterpart. `yᵀs <= 0` is reachable after a `wolfe2` step that is its last trial (not a Wolfe step); the pair
        // is skipped (`H` unchanged, so it stays positive definite) rather than turned into SciPy's `ρ = 1000`.
        let _ = inverse_update(&mut self.h, self.s.as_ref(), self.y.as_ref());
        if done {
            return self.stop(Termination::MaxIter);
        }
        self.start_search(cfg, ctx)
    }

    /// `p = −H g`, then the first trial of a new search with SciPy's initial step.
    fn start_search(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx) -> Flow {
        if neg_apply(&self.h, self.g.as_ref(), self.p.as_mut()).is_err() {
            return self.stop(Termination::NonFiniteValue);
        }
        let gd0 = self.g.dot(ctx, &self.p);
        if !gd0.is_finite() {
            return self.stop(Termination::NonFiniteValue);
        }
        self.gd0 = gd0;
        // the first-trial formula of `scalar_search_wolfe1`, at every iteration
        let alpha0 = initial_step(self.f, Some(self.f_old), gd0);
        // `MoreThuente::start` always answers `Evaluate` (the search cannot be done before its first trial), so a start that
        // is refused (a non-descent direction, a step outside `[stpmin, stpmax]`) is the only other case: `wolfe1`
        // returned `None`, so `wolfe2` runs.
        if let Ok((ls, LsStep::Evaluate { alpha })) =
            MoreThuente::start(cfg.line_search(), self.f, gd0, alpha0)
        {
            self.search = Search::Wolfe1 {
                ls,
                trials: Wolfe1Trials::new(WOLFE1_MAXITER),
            };
            self.set_trial(ctx, alpha)
        } else {
            self.start_wolfe2(cfg, ctx)
        }
    }
}

/// What a step of the search machinery leaves to do.
#[derive(Clone, Copy, Debug)]
enum Flow {
    /// `x_trial` is a new point: the caller evaluates it.
    Ask,
    /// `x_trial` is the point last evaluated: answer from the stored values.
    Cached,
    /// The run is over (`terminated` is set).
    Stop,
}
