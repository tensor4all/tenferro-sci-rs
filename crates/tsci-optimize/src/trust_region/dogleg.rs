//! Dogleg trust-region subproblem solver (SciPy's `minimize(method="dogleg")`).
//!
//! Semantics derived from reading SciPy `scipy/optimize/_trustregion.py`
//! (`_minimize_trust_region`, `BaseQuadraticSubproblem`) and
//! `scipy/optimize/_trustregion_dogleg.py` (`DoglegSubproblem`), v1.16.3
//! (commit b9105ccc2237f57acb1060202cd77f6dd264fb34); the Rust is not a
//! translation. SciPy is BSD-3-Clause (`LICENSE-BSD-3-Clause-scipy`).
//!
//! The dogleg method (Nocedal & Wright, *Numerical Optimization*, 2nd ed.,
//! page 73) solves the trust-region subproblem by computing two points:
//!
//! - the **Newton point** `p_n = -H⁻¹ g`, the global minimum of the quadratic
//!   model, computed by Cholesky factorization of the dense Hessian (through
//!   `colmat`); the Hessian must be positive definite,
//! - the **Cauchy point** `p_u = -(gᵀg / gᵀHg) g`, the minimum along the
//!   steepest-descent direction.
//!
//! If the Newton point lies inside the trust region it is the step. Otherwise
//! the step follows the dogleg path from the Cauchy point toward the Newton
//! point until it hits the trust-region boundary.
//!
//! Unlike [`super::TrustRegionState`] (trust-ncg), dogleg requires the dense
//! Hessian at every outer iteration; there is no Hessian-vector-product-only
//! path. The caller supplies it as a column-major `n × n` slice through
//! [`DoglegStep::Hessian`]. All linear algebra (Cholesky factorization and
//! solve for the Newton point, matrix-vector products for the Cauchy point
//! and model prediction) goes through `colmat` inside the state.
//!
//! The outer loop (trial acceptance, radius updates, counters, stopping rules)
//! is the one trust-ncg uses. The state is generic over [`crate::Vector`] with
//! the host-memory bound of [`crate::bfgs::BfgsState`]; see [`DoglegState`].

use colmat::linalg::solvers::Solve;
use colmat::mat::MatRef;
use colmat::{Par, Side};

use super::config::TrustRegionConfig;
use super::dense;
use super::outer::{boundary_intersections, OuterLoop};
use super::state::Termination;
use crate::Vector;

/// What the caller does next in a dogleg run.
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::{DoglegStep, DoglegState};
/// use tsci_optimize::trust_region::TrustRegionConfig;
///
/// let cfg = TrustRegionConfig::scipy_default(2);
/// let state = DoglegState::new(&cfg, &mut (), vec![1.0, -1.0]);
/// match state.ask() {
///     DoglegStep::Evaluate { x } => assert_eq!(x, &vec![1.0, -1.0]),
///     _ => panic!("nothing is evaluated yet"),
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DoglegStep<'a, V> {
    /// Compute `f(x)` and its gradient, then call [`DoglegState::tell`].
    Evaluate {
        /// The point to evaluate, borrowed from the state.
        x: &'a V,
    },
    /// Compute the dense Hessian `H(x)` as a column-major `n × n` slice, then
    /// call [`DoglegState::tell_hessian`].
    Hessian {
        /// The point at which the Hessian is evaluated (the current iterate).
        x: &'a V,
    },
    /// The run is over.
    Converged(Termination),
}

/// Where the state machine is within one outer iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Waiting for the initial evaluation at `x0`.
    Start,
    /// Waiting for the dense Hessian at the current iterate.
    Hessian,
    /// Waiting for the evaluation at the trial point `x + p`.
    EvaluateTrial,
}

/// The state of a dogleg trust-region run.
///
/// The caller answers [`DoglegStep::Evaluate`] with `f` and the gradient, and
/// [`DoglegStep::Hessian`] with the dense Hessian as a column-major `n × n`
/// slice. All linear algebra goes through `colmat` inside the state; the
/// caller never sees a factorization.
///
/// **Dogleg is host-only because its state is dense.** `V` must therefore
/// expose its entries (`AsRef<[f64]>`, `AsMut<[f64]>`), because the Cholesky
/// factorization of the dense Hessian needs them. This is a bound of this state
/// alone, not of [`Vector`], as for [`BfgsState`](crate::bfgs::BfgsState).
///
/// The Hessian is cached in the state: on a rejected step the iterate `x` is
/// unchanged, so the next outer iteration re-solves the subproblem with the
/// cached Hessian and the updated trust radius, without requesting the
/// Hessian again. This matches SciPy's `ScalarFunction` cache, where
/// `sf.hess(x)` is evaluated once per distinct `x`.
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::DoglegState;
/// use tsci_optimize::trust_region::TrustRegionConfig;
///
/// let cfg = TrustRegionConfig::scipy_default(3);
/// let state = DoglegState::new(&cfg, &mut (), vec![0.0; 3]);
/// assert_eq!(state.x(), &[0.0; 3]);
/// assert_eq!((state.iterations(), state.evaluations()), (0, 0));
/// ```
#[derive(Clone, Debug)]
pub struct DoglegState<V> {
    // Iterate, trust radius, acceptance, stopping rules and counters.
    outer: OuterLoop<V>,
    phase: Phase,
    // Cached dense Hessian at the current iterate (column-major n×n); a
    // rejected step reuses it.
    hess: Vec<f64>,
}

impl<V: Vector + AsRef<[f64]> + AsMut<[f64]>> DoglegState<V> {
    /// A state at `x0`; nothing is evaluated yet.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::DoglegState;
    /// use tsci_optimize::trust_region::TrustRegionConfig;
    ///
    /// let cfg = TrustRegionConfig::scipy_default(3);
    /// let state = DoglegState::new(&cfg, &mut (), vec![0.0; 3]);
    /// assert_eq!(state.x(), &[0.0; 3]);
    /// ```
    pub fn new(cfg: &TrustRegionConfig, _ctx: &mut V::Ctx, x0: V) -> Self {
        let n = x0.as_ref().len();
        Self {
            hess: vec![0.0; n * n],
            outer: OuterLoop::new(cfg, x0),
            phase: Phase::Start,
        }
    }

    /// What to do next: evaluate a point, provide the dense Hessian, or the
    /// run is over.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{DoglegState, DoglegStep};
    /// use tsci_optimize::trust_region::TrustRegionConfig;
    ///
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let state = DoglegState::new(&cfg, &mut (), vec![2.0]);
    /// assert!(matches!(state.ask(), DoglegStep::Evaluate { .. }));
    /// ```
    pub fn ask(&self) -> DoglegStep<'_, V> {
        match self.outer.terminated {
            Some(t) => DoglegStep::Converged(t),
            None => match self.phase {
                Phase::Start => DoglegStep::Evaluate { x: &self.outer.x },
                Phase::Hessian => DoglegStep::Hessian { x: &self.outer.x },
                Phase::EvaluateTrial => DoglegStep::Evaluate {
                    x: &self.outer.x_trial,
                },
            },
        }
    }

    /// Passes `f` and the gradient at the point last asked by
    /// [`DoglegStep::Evaluate`]; the next [`ask`](Self::ask) says what is next.
    ///
    /// A `grad` whose length differs from that of `x` stops the run with
    /// [`Termination::NonFiniteValue`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{DoglegState, DoglegStep};
    /// use tsci_optimize::trust_region::TrustRegionConfig;
    ///
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, &mut (), vec![2.0]);
    /// // f(x) = x^2 / 2 at x = 2: f = 2, g = 2
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]);
    /// assert!(matches!(state.ask(), DoglegStep::Hessian { .. } | DoglegStep::Converged(_)));
    /// ```
    pub fn tell(&mut self, cfg: &TrustRegionConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        if self.outer.terminated.is_some() {
            return;
        }
        if grad.as_ref().len() != self.outer.x.as_ref().len() {
            self.outer.stop(Termination::NonFiniteValue);
            return;
        }
        match self.phase {
            Phase::Start => {
                if self.outer.start(cfg, ctx, f, grad) {
                    self.phase = Phase::Hessian;
                }
            }
            Phase::EvaluateTrial => {
                self.tell_trial(cfg, ctx, f, grad);
            }
            // A tell during Hessian is a protocol violation.
            Phase::Hessian => {
                self.outer.stop(Termination::NonFiniteValue);
            }
        }
    }

    /// Passes the dense Hessian `H(x)` at the point last asked by
    /// [`DoglegStep::Hessian`], as a column-major `n × n` slice; the next
    /// [`ask`](Self::ask) says what is next.
    ///
    /// The Hessian must be symmetric. This is not checked: the Cholesky
    /// factorization reads only the lower triangle, while the Cauchy point and
    /// the model prediction use the full matrix, so for an asymmetric `hess` the
    /// step and its model disagree.
    ///
    /// The Hessian must also be positive definite: the Newton point is computed by
    /// Cholesky factorization, and a non-PD Hessian ends the run with
    /// [`Termination::LinalgError`] (SciPy's status 3).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{DoglegState, DoglegStep};
    /// use tsci_optimize::trust_region::TrustRegionConfig;
    ///
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, &mut (), vec![2.0]);
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]);
    /// // H = [[1]] (column-major 1x1)
    /// state.tell_hessian(&cfg, &mut (), &[1.0]);
    /// assert!(matches!(state.ask(), DoglegStep::Evaluate { .. } | DoglegStep::Converged(_)));
    /// ```
    pub fn tell_hessian(&mut self, _cfg: &TrustRegionConfig, ctx: &mut V::Ctx, hess: &[f64]) {
        if self.outer.terminated.is_some() {
            return;
        }
        if self.phase != Phase::Hessian {
            self.outer.stop(Termination::NonFiniteValue);
            return;
        }
        if hess.len() != self.hess.len() {
            self.outer.stop(Termination::NonFiniteValue);
            return;
        }
        self.outer.nhev += 1;
        // Cache the Hessian for potential reuse on rejected steps.
        self.hess.clone_from_slice(hess);
        self.solve_subproblem(ctx);
    }

    /// The last accepted iterate (`x0` before the first iteration).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::DoglegState;
    /// # use tsci_optimize::trust_region::TrustRegionConfig;
    /// let state = DoglegState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.x(), &[3.0]);
    /// ```
    pub fn x(&self) -> &V {
        &self.outer.x
    }

    /// `f` at [`x`](Self::x); NaN before the first `tell`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, &mut (), vec![2.0]);
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.f(), 2.0);
    /// ```
    pub fn f(&self) -> f64 {
        self.outer.f
    }

    /// The gradient at [`x`](Self::x).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, &mut (), vec![2.0]);
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.grad(), &[2.0]);
    /// ```
    pub fn grad(&self) -> &V {
        &self.outer.g
    }

    /// The current trust radius.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, &mut (), vec![2.0]);
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.trust_radius(), cfg.initial_trust_radius());
    /// ```
    pub fn trust_radius(&self) -> f64 {
        self.outer.trust_radius
    }

    /// Accepted iterations (SciPy's `nit`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, &mut (), vec![2.0]);
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.iterations(), 0);
    /// ```
    pub fn iterations(&self) -> usize {
        self.outer.iterations
    }

    /// Function evaluations (SciPy's `nfev`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, &mut (), vec![2.0]);
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.evaluations(), 1);
    /// ```
    pub fn evaluations(&self) -> usize {
        self.outer.nfev
    }

    /// Gradient evaluations (SciPy's `njev`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, &mut (), vec![2.0]);
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.gradient_requests(), 1);
    /// ```
    pub fn gradient_requests(&self) -> usize {
        self.outer.njev
    }

    /// Dense Hessian evaluations.
    ///
    /// Counts [`DoglegStep::Hessian`] requests, which equals the number of
    /// distinct points where the Hessian was evaluated. SciPy's `nhev` for
    /// dogleg reports `sf.nhev + nhessp[0]`; `sf.nhev` counts distinct dense
    /// Hessian evaluations (matching this counter) and `nhessp[0]` is zero on
    /// the `hess=` path because the subproblem's `hessp` method falls through
    /// to `np.dot(self.hess, p)` without calling the wrapped callable.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, &mut (), vec![2.0]);
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]); // f(x) = x^2 / 2 at x = 2
    /// state.tell_hessian(&cfg, &mut (), &[1.0]);
    /// assert_eq!(state.hessian_requests(), 1);
    /// ```
    pub fn hessian_requests(&self) -> usize {
        self.outer.nhev
    }

    /// Why the run ended, `None` while it is running.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, &mut (), vec![2.0]);
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.termination(), None);
    /// ```
    pub fn termination(&self) -> Option<Termination> {
        self.outer.terminated
    }
}

impl<V: Vector + AsRef<[f64]> + AsMut<[f64]>> DoglegState<V> {
    /// Solves the subproblem at the current iterate with the cached Hessian and
    /// sets up the trial point.
    fn solve_subproblem(&mut self, ctx: &mut V::Ctx) {
        let outer = &mut self.outer;
        let (p, hits_boundary) = match dogleg_step(&self.hess, outer.g.as_ref(), outer.trust_radius)
        {
            Ok(step) => step,
            Err(reason) => {
                outer.stop(reason);
                return;
            }
        };
        let hp = dense::vector_like(&outer.x, &dense::product(&self.hess, &p));
        let p = dense::vector_like(&outer.x, &p);
        if outer.propose(ctx, &p, &hp, hits_boundary) {
            self.phase = Phase::EvaluateTrial;
        }
    }

    /// The trial point evaluation.
    fn tell_trial(&mut self, cfg: &TrustRegionConfig, ctx: &mut V::Ctx, f_trial: f64, grad: &V) {
        let g_trial_norm = grad.norm(ctx);
        let Some(accepted) = self.outer.judge(cfg, f_trial, g_trial_norm) else {
            return;
        };
        if accepted {
            self.outer.accept(f_trial, grad, g_trial_norm);
        }
        if !self.outer.end_iteration(cfg) {
            return;
        }
        // On a rejected step the iterate is unchanged: re-solve with the cached
        // Hessian and the updated radius, matching SciPy's ScalarFunction cache
        // (sf.hess(x) is evaluated once per distinct x).
        if accepted {
            self.phase = Phase::Hessian;
        } else {
            self.solve_subproblem(ctx);
        }
    }
}

/// The dogleg step for the column-major Hessian `hess` and gradient `g`, and
/// whether it lies on the trust boundary (SciPy's `DoglegSubproblem.solve`).
fn dogleg_step(
    hess: &[f64],
    g: &[f64],
    trust_radius: f64,
) -> Result<(Vec<f64>, bool), Termination> {
    let ctx = &mut ();
    if hess.iter().any(|v| !v.is_finite()) {
        return Err(Termination::NonFiniteValue);
    }
    let n = g.len();

    // Newton point: solve H p_n = -g via Cholesky (H must be PD).
    // SciPy: cho_solve(cho_factor(B), -g).
    let llt = MatRef::from_column_major_slice(hess, n, n)
        .llt(Side::Lower, Par::Seq)
        .map_err(|_| Termination::LinalgError)?;
    let mut neg_g = g.to_vec();
    neg_g.scale(ctx, -1.0);
    let newton = llt.solve(MatRef::from_column_major_slice(&neg_g, n, 1), Par::Seq);
    let p_newton: Vec<f64> = newton.col(0).iter().copied().collect();
    let newton_norm = p_newton.norm(ctx);
    if !newton_norm.is_finite() {
        return Err(Termination::NonFiniteValue);
    }
    if newton_norm < trust_radius {
        return Ok((p_newton, false));
    }

    // Cauchy point: p_u = -(gᵀg / gᵀHg) g. SciPy's cauchy_point has no
    // curvature check either.
    let hg = dense::product(hess, g);
    let mut p_cauchy = g.to_vec();
    let alpha = p_cauchy.dot(ctx, &p_cauchy) / p_cauchy.dot(ctx, &hg);
    p_cauchy.scale(ctx, -alpha);
    let cauchy_norm = p_cauchy.norm(ctx);
    if !cauchy_norm.is_finite() {
        return Err(Termination::NonFiniteValue);
    }
    if cauchy_norm >= trust_radius {
        p_cauchy.scale(ctx, trust_radius / cauchy_norm);
        return Ok((p_cauchy, true));
    }

    // The segment from the Cauchy to the Newton point leaves the region at the
    // larger root.
    let mut diff = p_newton;
    diff.axpy(ctx, -1.0, &p_cauchy);
    let (ta, tb) = boundary_intersections(ctx, &p_cauchy, &diff, trust_radius);
    if !(ta.is_finite() && tb.is_finite()) {
        return Err(Termination::NonFiniteValue);
    }
    p_cauchy.axpy(ctx, tb, &diff);
    Ok((p_cauchy, true))
}

/// Final result of a dogleg run.
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::minimize_dogleg;
/// use tsci_optimize::trust_region::{Termination, TrustRegionConfig};
///
/// // f(x) = (x - 3)^2 / 2, f'(x) = x - 3, H(x) = [[1]]
/// let f = |x: &[f64], g: &mut [f64]| {
///     g[0] = x[0] - 3.0;
///     0.5 * (x[0] - 3.0) * (x[0] - 3.0)
/// };
/// let hess = |_x: &[f64], h: &mut [f64]| {
///     h[0] = 1.0;
/// };
/// let rep = minimize_dogleg(f, hess, vec![0.0], &TrustRegionConfig::scipy_default(1));
/// assert_eq!(rep.termination, Termination::GradTol);
/// assert!((rep.x[0] - 3.0).abs() < 1e-4);
/// ```
#[derive(Clone, Debug)]
pub struct DoglegReport {
    /// Last accepted point.
    pub x: Vec<f64>,
    /// Objective at x.
    pub f: f64,
    /// Gradient at x.
    pub grad: Vec<f64>,
    /// Why the solver stopped.
    pub termination: Termination,
    /// Outer iterations, SciPy nit.
    pub iterations: usize,
    /// Function evaluations, SciPy nfev.
    pub evaluations: usize,
    /// Gradient evaluations, SciPy njev.
    pub gradient_requests: usize,
    /// Dense Hessian evaluations.
    pub hessian_requests: usize,
}

/// Minimizes with a combined objective+gradient callback and a dense Hessian
/// callback, using the dogleg trust-region method (SciPy's
/// `method="dogleg"`).
///
/// The objective callback evaluates value and gradient together. The Hessian
/// callback receives the current iterate `x` and writes the dense `n × n`
/// Hessian in column-major order into `h`. The Hessian must be symmetric
/// (see [`DoglegState::tell_hessian`]) and positive definite at every iterate; a non-PD Hessian ends the run with
/// [`Termination::LinalgError`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::minimize_dogleg;
/// use tsci_optimize::trust_region::{Termination, TrustRegionConfig};
///
/// // Rosenbrock's function with analytic gradient and Hessian.
/// let rosen = |x: &[f64], g: &mut [f64]| {
///     let (a, b) = (x[0], x[1]);
///     g[0] = -2.0 * (1.0 - a) - 400.0 * a * (b - a * a);
///     g[1] = 200.0 * (b - a * a);
///     (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2)
/// };
/// let rosen_hess = |x: &[f64], h: &mut [f64]| {
///     let (a, b) = (x[0], x[1]);
///     let h00 = 2.0 - 400.0 * b + 1200.0 * a * a;
///     let h01 = -400.0 * a;
///     let h11 = 200.0;
///     // Column-major 2×2: [h00, h01, h01, h11]
///     h[0] = h00; h[1] = h01; h[2] = h01; h[3] = h11;
/// };
/// let rep = minimize_dogleg(rosen, rosen_hess, vec![-1.2, 1.0],
///     &TrustRegionConfig::scipy_default(2));
/// assert_eq!(rep.termination, Termination::GradTol);
/// assert!((rep.x[0] - 1.0).abs() < 1e-3 && (rep.x[1] - 1.0).abs() < 1e-3);
/// ```
pub fn minimize_dogleg<F, H>(
    mut f: F,
    mut hess: H,
    x0: Vec<f64>,
    cfg: &TrustRegionConfig,
) -> DoglegReport
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
    H: FnMut(&[f64], &mut [f64]),
{
    let n = x0.len();
    let mut state = DoglegState::new(cfg, &mut (), x0);
    let mut grad = vec![0.0; n];
    let mut hess_buf = vec![0.0; n * n];
    let termination = loop {
        match state.ask() {
            DoglegStep::Evaluate { x } => {
                let value = f(x, &mut grad);
                state.tell(cfg, &mut (), value, &grad);
            }
            DoglegStep::Hessian { x } => {
                hess(x, &mut hess_buf);
                state.tell_hessian(cfg, &mut (), &hess_buf);
            }
            DoglegStep::Converged(reason) => break reason,
        }
    };
    DoglegReport {
        x: state.x().to_vec(),
        f: state.f(),
        grad: state.grad().to_vec(),
        termination,
        iterations: state.iterations(),
        evaluations: state.evaluations(),
        gradient_requests: state.gradient_requests(),
        hessian_requests: state.hessian_requests(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_step_takes_the_larger_root() {
        // H = diag(1, 10), g = (1, 1): Newton point (-1, -0.1), Cauchy point
        // -(2/11)(1, 1). For radius 0.5 the step lies between them, on the
        // boundary and ahead of the Cauchy point.
        let (p, hits) = dogleg_step(&[1.0, 0.0, 0.0, 10.0], &[1.0, 1.0], 0.5).unwrap();
        assert!(hits);
        assert!((p.norm(&mut ()) - 0.5).abs() < 1e-15);
        let t = (p[0] + 2.0 / 11.0) / (-1.0 + 2.0 / 11.0);
        assert!(t > 0.0 && t < 1.0, "t = {t}");
        assert!((p[1] - (-2.0 / 11.0 + t * (-0.1 + 2.0 / 11.0))).abs() < 1e-15);
    }
}
