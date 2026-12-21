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
//! The state works on `Vec<f64>` directly (like [`crate::least_squares`]),
//! not on the generic [`crate::Vector`] trait: the dense Cholesky
//! factorization needs raw slice access that the BLAS-1 `Vector` trait
//! deliberately does not expose.

use colmat::linalg::solvers::Solve;
use colmat::mat::MatRef;
use colmat::{Par, Side};

use super::config::TrustRegionConfig;
use super::state::Termination;

/// What the caller does next in a dogleg run.
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::{DoglegStep, DoglegState};
/// use tsci_optimize::trust_region::TrustRegionConfig;
///
/// let cfg = TrustRegionConfig::scipy_default(2);
/// let state = DoglegState::new(&cfg, vec![1.0, -1.0]);
/// match state.ask() {
///     DoglegStep::Evaluate { x } => assert_eq!(x, &vec![1.0, -1.0]),
///     _ => panic!("nothing is evaluated yet"),
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DoglegStep<'a> {
    /// Compute `f(x)` and its gradient, then call [`DoglegState::tell`].
    Evaluate {
        /// The point to evaluate, borrowed from the state.
        x: &'a [f64],
    },
    /// Compute the dense Hessian `H(x)` as a column-major `n × n` slice, then
    /// call [`DoglegState::tell_hessian`].
    Hessian {
        /// The point at which the Hessian is evaluated (the current iterate).
        x: &'a [f64],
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
/// let state = DoglegState::new(&cfg, vec![0.0; 3]);
/// assert_eq!(state.x(), &[0.0; 3]);
/// assert_eq!((state.iterations(), state.evaluations()), (0, 0));
/// ```
#[derive(Clone, Debug)]
pub struct DoglegState {
    // Current accepted iterate.
    x: Vec<f64>,
    f: f64,
    g: Vec<f64>,
    g_norm: f64,
    // Trust radius.
    trust_radius: f64,
    phase: Phase,
    // Dimension (fixed at construction).
    n: usize,
    // Cached dense Hessian at the current iterate (column-major n×n).
    // Valid when `phase == Phase::EvaluateTrial` or after a rejected step.
    hess: Vec<f64>,
    // Proposed step from the subproblem solve.
    p: Vec<f64>,
    hits_boundary: bool,
    // Model prediction at p.
    predicted_value: f64,
    // Trial point.
    x_trial: Vec<f64>,
    // Counters.
    iterations: usize,
    nfev: usize,
    njev: usize,
    nhev: usize,
    terminated: Option<Termination>,
}

impl DoglegState {
    /// A state at `x0`; nothing is evaluated yet.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::DoglegState;
    /// use tsci_optimize::trust_region::TrustRegionConfig;
    ///
    /// let cfg = TrustRegionConfig::scipy_default(3);
    /// let state = DoglegState::new(&cfg, vec![0.0; 3]);
    /// assert_eq!(state.x(), &[0.0; 3]);
    /// ```
    pub fn new(cfg: &TrustRegionConfig, x0: Vec<f64>) -> Self {
        let n = x0.len();
        Self {
            g: vec![0.0; n],
            p: vec![0.0; n],
            x_trial: vec![0.0; n],
            hess: vec![0.0; n * n],
            x: x0,
            f: f64::NAN,
            g_norm: f64::NAN,
            trust_radius: cfg.initial_trust_radius(),
            phase: Phase::Start,
            n,
            hits_boundary: false,
            predicted_value: f64::NAN,
            iterations: 0,
            nfev: 0,
            njev: 0,
            nhev: 0,
            terminated: None,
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
    /// let state = DoglegState::new(&cfg, vec![2.0]);
    /// assert!(matches!(state.ask(), DoglegStep::Evaluate { .. }));
    /// ```
    pub fn ask(&self) -> DoglegStep<'_> {
        match self.terminated {
            Some(t) => DoglegStep::Converged(t),
            None => match self.phase {
                Phase::Start => DoglegStep::Evaluate { x: &self.x },
                Phase::Hessian => DoglegStep::Hessian { x: &self.x },
                Phase::EvaluateTrial => DoglegStep::Evaluate { x: &self.x_trial },
            },
        }
    }

    /// Passes `f` and the gradient at the point last asked by
    /// [`DoglegStep::Evaluate`]; the next [`ask`](Self::ask) says what is next.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{DoglegState, DoglegStep};
    /// use tsci_optimize::trust_region::TrustRegionConfig;
    ///
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, vec![2.0]);
    /// // f(x) = x^2 / 2 at x = 2: f = 2, g = 2
    /// state.tell(&cfg, 2.0, &[2.0]);
    /// assert!(matches!(state.ask(), DoglegStep::Hessian { .. } | DoglegStep::Converged(_)));
    /// ```
    pub fn tell(&mut self, cfg: &TrustRegionConfig, f: f64, grad: &[f64]) {
        if self.terminated.is_some() {
            return;
        }
        if grad.len() != self.n {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        match self.phase {
            Phase::Start => self.tell_start(cfg, f, grad),
            Phase::EvaluateTrial => self.tell_trial(cfg, f, grad),
            // A tell during Hessian is a protocol violation.
            Phase::Hessian => {
                self.terminated = Some(Termination::NonFiniteValue);
            }
        }
    }

    /// Passes the dense Hessian `H(x)` at the point last asked by
    /// [`DoglegStep::Hessian`], as a column-major `n × n` slice; the next
    /// [`ask`](Self::ask) says what is next.
    ///
    /// The Hessian must be positive definite: the Newton point is computed by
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
    /// let mut state = DoglegState::new(&cfg, vec![2.0]);
    /// state.tell(&cfg, 2.0, &[2.0]);
    /// // H = [[1]] (column-major 1x1)
    /// state.tell_hessian(&cfg, &[1.0]);
    /// assert!(matches!(state.ask(), DoglegStep::Evaluate { .. } | DoglegStep::Converged(_)));
    /// ```
    pub fn tell_hessian(&mut self, cfg: &TrustRegionConfig, hess: &[f64]) {
        if self.terminated.is_some() {
            return;
        }
        if self.phase != Phase::Hessian {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        if hess.len() != self.n * self.n {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        self.nhev += 1;
        // Cache the Hessian for potential reuse on rejected steps.
        self.hess.clone_from_slice(hess);
        self.solve_subproblem(cfg);
    }

    /// The last accepted iterate (`x0` before the first iteration).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::DoglegState;
    /// # use tsci_optimize::trust_region::TrustRegionConfig;
    /// let state = DoglegState::new(&TrustRegionConfig::scipy_default(1), vec![3.0]);
    /// assert_eq!(state.x(), &[3.0]);
    /// ```
    pub fn x(&self) -> &[f64] {
        &self.x
    }

    /// `f` at [`x`](Self::x); NaN before the first `tell`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, vec![2.0]);
    /// state.tell(&cfg, 2.0, &[2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.f(), 2.0);
    /// ```
    pub fn f(&self) -> f64 {
        self.f
    }

    /// The gradient at [`x`](Self::x).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, vec![2.0]);
    /// state.tell(&cfg, 2.0, &[2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.grad(), &[2.0]);
    /// ```
    pub fn grad(&self) -> &[f64] {
        &self.g
    }

    /// The current trust radius.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, vec![2.0]);
    /// state.tell(&cfg, 2.0, &[2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.trust_radius(), cfg.initial_trust_radius());
    /// ```
    pub fn trust_radius(&self) -> f64 {
        self.trust_radius
    }

    /// Accepted iterations (SciPy's `nit`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, vec![2.0]);
    /// state.tell(&cfg, 2.0, &[2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.iterations(), 0);
    /// ```
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Function evaluations (SciPy's `nfev`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, vec![2.0]);
    /// state.tell(&cfg, 2.0, &[2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.evaluations(), 1);
    /// ```
    pub fn evaluations(&self) -> usize {
        self.nfev
    }

    /// Gradient evaluations (SciPy's `njev`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, vec![2.0]);
    /// state.tell(&cfg, 2.0, &[2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.gradient_requests(), 1);
    /// ```
    pub fn gradient_requests(&self) -> usize {
        self.njev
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
    /// let mut state = DoglegState::new(&cfg, vec![2.0]);
    /// state.tell(&cfg, 2.0, &[2.0]); // f(x) = x^2 / 2 at x = 2
    /// state.tell_hessian(&cfg, &[1.0]);
    /// assert_eq!(state.hessian_requests(), 1);
    /// ```
    pub fn hessian_requests(&self) -> usize {
        self.nhev
    }

    /// Why the run ended, `None` while it is running.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{DoglegState, TrustRegionConfig};
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = DoglegState::new(&cfg, vec![2.0]);
    /// state.tell(&cfg, 2.0, &[2.0]); // f(x) = x^2 / 2 at x = 2
    /// assert_eq!(state.termination(), None);
    /// ```
    pub fn termination(&self) -> Option<Termination> {
        self.terminated
    }
}

impl DoglegState {
    /// The initial evaluation at `x0`.
    fn tell_start(&mut self, cfg: &TrustRegionConfig, f: f64, grad: &[f64]) {
        self.nfev += 1;
        self.njev += 1;
        let g_norm = l2_norm(grad);
        if !(f.is_finite() && g_norm.is_finite()) {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        self.f = f;
        self.g.clone_from_slice(grad);
        self.g_norm = g_norm;
        if g_norm < cfg.gtol() {
            self.terminated = Some(Termination::GradTol);
            return;
        }
        self.phase = Phase::Hessian;
    }

    /// Solves the dogleg subproblem at the current iterate, using the cached
    /// Hessian in `self.hess`. Computes the step `p`, the model prediction
    /// `m(p)`, and sets up the trial point evaluation.
    fn solve_subproblem(&mut self, _cfg: &TrustRegionConfig) {
        let n = self.n;
        if self.hess.iter().any(|v| !v.is_finite()) {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }

        let h_mat = MatRef::from_column_major_slice(&self.hess, n, n);

        // Newton point: solve H p_n = -g via Cholesky (H must be PD).
        // SciPy: cho_solve(cho_factor(B), -g).
        let llt = match h_mat.llt(Side::Lower, Par::Seq) {
            Ok(llt) => llt,
            Err(_) => {
                self.terminated = Some(Termination::LinalgError);
                return;
            }
        };
        let neg_g: Vec<f64> = self.g.iter().map(|v| -v).collect();
        let neg_g_mat = MatRef::from_column_major_slice(&neg_g, n, 1);
        let newton_sol = llt.solve(neg_g_mat, Par::Seq);
        let newton_col = newton_sol.col(0);
        let mut p_newton = vec![0.0; n];
        for i in 0..n {
            p_newton[i] = newton_col[i];
        }
        let newton_norm = l2_norm(&p_newton);
        if !newton_norm.is_finite() {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }

        // If the Newton point is inside the trust region, use it.
        if newton_norm < self.trust_radius {
            self.p.clone_from_slice(&p_newton);
            self.hits_boundary = false;
            self.finish_subproblem();
            return;
        }

        // Cauchy point: p_u = -(gᵀg / gᵀHg) g. Compute Hg = H @ g via colmat.
        let g_mat = MatRef::from_column_major_slice(&self.g, n, 1);
        let hg_mat = h_mat * g_mat;
        let hg_col = hg_mat.col(0);
        let mut gg = 0.0;
        let mut ghg = 0.0;
        for i in 0..n {
            gg += self.g[i] * self.g[i];
            ghg += self.g[i] * hg_col[i];
        }
        if !gg.is_finite() || !ghg.is_finite() {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        // SciPy's DoglegSubproblem.cauchy_point has no curvature check: it
        // computes -(g·g / g·Bg) * g unconditionally.
        let alpha = gg / ghg;
        let p_cauchy: Vec<f64> = self.g.iter().map(|gi| -alpha * gi).collect();
        let cauchy_norm = l2_norm(&p_cauchy);
        if !cauchy_norm.is_finite() {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }

        // If the Cauchy point is outside the trust region, scale to boundary.
        if cauchy_norm >= self.trust_radius {
            let scale = self.trust_radius / cauchy_norm;
            for (pi, &ci) in self.p.iter_mut().zip(p_cauchy.iter()) {
                *pi = ci * scale;
            }
            self.hits_boundary = true;
            self.finish_subproblem();
            return;
        }

        // Dogleg path: intersection of the segment from Cauchy to Newton
        // with the trust boundary. Solve ||p_u + t*(p_n - p_u)||² = Δ²
        // using the numerically stable form from SciPy's
        // get_boundaries_intersections (Matrix Computations p. 97).
        let mut diff = vec![0.0; n];
        for i in 0..n {
            diff[i] = p_newton[i] - p_cauchy[i];
        }
        let a = dot(&diff, &diff);
        let b = 2.0 * dot(&p_cauchy, &diff);
        let c = dot(&p_cauchy, &p_cauchy) - self.trust_radius * self.trust_radius;
        let Some(t) = segment_boundary_t(a, b, c) else {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        };
        for i in 0..n {
            self.p[i] = p_cauchy[i] + t * diff[i];
        }
        self.hits_boundary = true;
        self.finish_subproblem();
    }

    /// After the step `p` is determined, computes the model prediction
    /// `m(p) = f + gᵀp + ½pᵀ(H·p)` and sets up the trial point evaluation.
    fn finish_subproblem(&mut self) {
        let n = self.n;
        let h_mat = MatRef::from_column_major_slice(&self.hess, n, n);
        // Compute H·p via colmat.
        let p_mat = MatRef::from_column_major_slice(&self.p, n, 1);
        let hp_mat = h_mat * p_mat;
        let hp_col = hp_mat.col(0);
        // m(p) = f + gᵀp + ½pᵀ(H·p)
        let mut gp = 0.0;
        let mut php = 0.0;
        for i in 0..n {
            gp += self.g[i] * self.p[i];
            php += self.p[i] * hp_col[i];
        }
        self.predicted_value = self.f + gp + 0.5 * php;
        if !self.predicted_value.is_finite() {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        // Set up the trial point.
        for i in 0..n {
            self.x_trial[i] = self.x[i] + self.p[i];
        }
        self.phase = Phase::EvaluateTrial;
    }

    /// The trial point evaluation: compute ρ, update the trust radius, and
    /// accept or reject the step.
    fn tell_trial(&mut self, cfg: &TrustRegionConfig, f_trial: f64, grad_trial: &[f64]) {
        self.nfev += 1;
        let g_trial_norm = l2_norm(grad_trial);
        if !(f_trial.is_finite() && g_trial_norm.is_finite()) {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        let actual_reduction = self.f - f_trial;
        let predicted_reduction = self.f - self.predicted_value;
        if predicted_reduction <= 0.0 {
            self.terminated = Some(Termination::BadApproximation);
            return;
        }
        let rho = actual_reduction / predicted_reduction;
        // Update the trust radius (same rule as trust-ncg and SciPy).
        if rho < 0.25 {
            self.trust_radius *= 0.25;
        } else if rho > 0.75 && self.hits_boundary {
            self.trust_radius = (2.0 * self.trust_radius).min(cfg.max_trust_radius());
        }
        // Accept or reject. As in trust-ncg, SciPy's ScalarFunction evaluates
        // `fun` at every trial point (nfev) but `jac` only at accepted points
        // (njev).
        let accepted = rho > cfg.eta();
        if accepted {
            self.njev += 1;
            self.x.clone_from_slice(&self.x_trial);
            self.f = f_trial;
            self.g.clone_from_slice(grad_trial);
            self.g_norm = g_trial_norm;
        }
        self.iterations += 1;
        // Convergence checks (SciPy's order).
        if self.g_norm < cfg.gtol() {
            self.terminated = Some(Termination::GradTol);
            return;
        }
        if self.iterations >= cfg.maxiter() {
            self.terminated = Some(Termination::MaxIter);
            return;
        }
        // Next outer iteration. On a rejected step the iterate is unchanged:
        // re-solve the subproblem with the cached Hessian and the updated
        // trust radius, matching SciPy's ScalarFunction cache (sf.hess(x) is
        // evaluated once per distinct x). On an accepted step, request the
        // Hessian at the new iterate.
        if accepted {
            self.phase = Phase::Hessian;
        } else {
            self.solve_subproblem(cfg);
        }
    }
}

/// Euclidean norm of a slice.
/// The larger root `t` of `a t² + b t + c = 0`, where the dogleg segment
/// `p_u + t (p_n - p_u)` meets the trust boundary.
///
/// SciPy's `get_boundaries_intersections` (`_trustregion.py`, commit
/// b9105ccc2237f57acb1060202cd77f6dd264fb34) computes both roots in the stable
/// form `ta = -aux / (2a)`, `tb = -2c / aux` with `aux = b + copysign(√disc, b)`,
/// and the dogleg takes the larger. Which of the two is larger depends on the
/// sign of `b`, so both are needed. `None` if the roots are not finite.
fn segment_boundary_t(a: f64, b: f64, c: f64) -> Option<f64> {
    let sqrt_discriminant = (b * b - 4.0 * a * c).sqrt();
    let aux = b + sqrt_discriminant.copysign(b);
    let ta = -aux / (2.0 * a);
    let tb = -2.0 * c / aux;
    let t = ta.max(tb);
    (sqrt_discriminant.is_finite() && ta.is_finite() && tb.is_finite()).then_some(t)
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Inner product of two slices.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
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
/// Hessian in column-major order into `h`. The Hessian must be positive
/// definite at every iterate; a non-PD Hessian ends the run with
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
    let mut state = DoglegState::new(cfg, x0);
    let mut grad = vec![0.0; n];
    let mut hess_buf = vec![0.0; n * n];
    let termination = loop {
        match state.ask() {
            DoglegStep::Evaluate { x } => {
                let value = f(x, &mut grad);
                state.tell(cfg, value, &grad);
            }
            DoglegStep::Hessian { x } => {
                hess(x, &mut hess_buf);
                state.tell_hessian(cfg, &hess_buf);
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
    use super::segment_boundary_t;

    /// The larger root by the textbook formula, for well-conditioned inputs.
    fn larger_root(a: f64, b: f64, c: f64) -> f64 {
        (-b + (b * b - 4.0 * a * c).sqrt()) / (2.0 * a)
    }

    #[test]
    fn boundary_root_is_the_larger_root_for_every_sign_of_b() {
        // c < 0: the Cauchy point is inside the region, so one root is
        // negative and one positive; the dogleg needs the positive one.
        for (a, b, c) in [
            (1.0, 2.0, -3.0),
            (1.0, -2.0, -3.0),
            (2.0, 0.0, -8.0),
            (2.0, -0.0, -8.0),
        ] {
            let t = segment_boundary_t(a, b, c).expect("finite roots");
            let want = larger_root(a, b, c);
            assert!(t > 0.0, "a={a} b={b} c={c}: t={t}");
            assert!(
                (t - want).abs() <= 4.0 * f64::EPSILON * want,
                "a={a} b={b} c={c}: {t} vs {want}"
            );
        }
    }

    #[test]
    fn negative_b_no_longer_picks_the_negative_root() {
        // The previous code returned tb = -2c / aux only; with b < 0, aux < 0
        // and c < 0 that is the negative root (-1 here instead of 3).
        let (a, b, c): (f64, f64, f64) = (1.0, -2.0, -3.0);
        let aux = b + (b * b - 4.0 * a * c).sqrt().copysign(b);
        assert_eq!(-2.0 * c / aux, -1.0);
        assert_eq!(segment_boundary_t(a, b, c), Some(3.0));
    }

    #[test]
    fn degenerate_roots_are_rejected() {
        assert_eq!(segment_boundary_t(1.0, 0.0, 0.0), None);
        assert_eq!(segment_boundary_t(1.0, f64::NAN, -1.0), None);
    }
}
