//! The trust-region driver state machine in ask/tell form, with the
//! Steihaug CG subproblem solver (trust-ncg).
//!
//! Semantics derived from reading SciPy v1.16.3 (commit
//! b9105ccc2237f57acb1060202cd77f6dd264fb34)
//! `scipy/optimize/_trustregion.py::_minimize_trust_region` and
//! `scipy/optimize/_trustregion_ncg.py::CGSteihaugSubproblem`; the Rust is not
//! a translation. SciPy is BSD-3-Clause (`LICENSE-BSD-3-Clause-scipy`).
//!
//! # Algorithm
//!
//! The trust-region method maintains a radius Δ within which steps are
//! trusted. Each outer iteration:
//!
//! 1. Solves the subproblem `min m(p) = f + gᵀp + ½pᵀHp` subject to
//!    `‖p‖₂ ≤ Δ` using Steihaug's CG method (Nocedal & Wright, algorithm 7.2).
//!    The CG inner loop needs only Hessian-vector products and handles
//!    indefinite Hessians by terminating at the trust-region boundary.
//! 2. Evaluates the trial point `x + p` and computes the ratio
//!    `ρ = (f(x) - f(x+p)) / (m(0) - m(p))` of actual to predicted reduction.
//! 3. Shrinks Δ when `ρ < 0.25`, expands Δ when `ρ > 0.75` and the step hit
//!    the boundary, and accepts the step when `ρ > eta`.
//!
//! The loop stops when `‖g‖₂ < gtol` (status 0), `k >= maxiter` (status 1),
//! the predicted reduction is non-positive (status 2), or a linear algebra
//! error occurs in the subproblem solver (status 3).
//!
//! # Ask/tell protocol
//!
//! - [`Step::Evaluate`] asks for `f(x)` and `g(x)` at the current iterate
//!   (initial) or at the trial point `x + p`.
//! - [`Step::HessVec`] asks for `H(x) · p`. During the CG inner loop, `p` is
//!   the current CG direction; after the CG loop, `p` is the proposed step
//!   (for the model prediction `m(p)`). The caller answers by AD, finite
//!   differences, closed form, or by multiplying a cached dense Hessian.
//! - [`Step::Converged`] signals termination.

use super::config::TrustRegionConfig;
use super::outer::OuterLoop;
use crate::Vector;

/// Why the iteration ended.
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::Termination;
///
/// assert_ne!(Termination::GradTol, Termination::MaxIter);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    /// `‖g‖₂ < gtol` (SciPy's status 0, success).
    GradTol,
    /// `maxiter` outer iterations were done (SciPy's status 1).
    MaxIter,
    /// The predicted reduction was non-positive: the quadratic model cannot
    /// predict improvement (SciPy's status 2).
    BadApproximation,
    /// A linear algebra error occurred in the subproblem solver (SciPy's
    /// status 3). Not reachable for the CG subproblem solver, which never
    /// factorizes a matrix; reserved for dogleg and trust-exact.
    LinalgError,
    /// `f`, `g` or a Hessian-vector product was NaN or infinite.
    NonFiniteValue,
}

/// What the caller does next.
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState, Step};
///
/// let cfg = TrustRegionConfig::scipy_default(2);
/// let state = TrustRegionState::new(&cfg, &mut (), vec![1.0, -1.0]);
/// match state.ask() {
///     Step::Evaluate { x } => assert_eq!(x, &vec![1.0, -1.0]),
///     _ => panic!("nothing is evaluated yet"),
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step<'a, V> {
    /// Compute `f(x)` and its gradient, then call [`TrustRegionState::tell`].
    Evaluate {
        /// The point to evaluate, borrowed from the state.
        x: &'a V,
    },
    /// Compute the Hessian-vector product `H(x) · p`, then call
    /// [`TrustRegionState::tell_hessp`].
    HessVec {
        /// The point at which the Hessian is evaluated (the current iterate).
        x: &'a V,
        /// The vector to multiply the Hessian by.
        p: &'a V,
    },
    /// The iteration is over.
    Converged(Termination),
}

/// Where the state machine is within one outer iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Waiting for the initial evaluation at `x0`.
    Start,
    /// The CG subproblem solve is in progress: the next ask is a
    /// [`Step::HessVec`] for the current CG direction.
    CgSolve,
    /// Negative curvature detected in CG: comparing model values at the two
    /// boundary intersection points `pa` and `pb`. The next ask is a
    /// [`Step::HessVec`] for `pa` (stage `Pa`) or `pb` (stage `Pb`).
    BoundaryComparePa,
    BoundaryComparePb,
    /// The CG solve produced a step `p`; waiting for `H·p` to compute the
    /// model prediction `m(p)`.
    ModelPredict,
    /// Waiting for the evaluation at the trial point `x + p`.
    EvaluateTrial,
}

/// The state of a trust-region run with the Steihaug CG subproblem solver.
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState};
///
/// let cfg = TrustRegionConfig::scipy_default(2);
/// let state = TrustRegionState::new(&cfg, &mut (), vec![1.0, -1.0]);
/// assert_eq!(state.x(), &vec![1.0, -1.0]);
/// assert_eq!((state.iterations(), state.evaluations()), (0, 0));
/// ```
#[derive(Clone, Debug)]
pub struct TrustRegionState<V> {
    // Iterate, trust radius, acceptance, stopping rules and counters.
    outer: OuterLoop<V>,
    phase: Phase,
    // CG subproblem solver workspace.
    cg_z: V,
    cg_r: V,
    cg_d: V,
    cg_bd: V,
    cg_z_next: V,
    cg_r_next: V,
    cg_r_squared: f64,
    cg_tolerance: f64,
    // Boundary comparison workspace (negative curvature path).
    boundary_pa: V,
    boundary_pb: V,
    boundary_m_pa: f64,
    // Proposed step from the subproblem solve.
    p: V,
    hits_boundary: bool,
}

impl<V: Vector> TrustRegionState<V> {
    /// A state at `x0`; nothing is evaluated yet. The workspace is allocated
    /// here by cloning `x0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState};
    ///
    /// let cfg = TrustRegionConfig::scipy_default(3);
    /// let state = TrustRegionState::new(&cfg, &mut (), vec![0.0; 3]);
    /// assert_eq!(state.x(), &vec![0.0; 3]);
    /// ```
    pub fn new(cfg: &TrustRegionConfig, _ctx: &mut V::Ctx, x0: V) -> Self {
        Self {
            cg_z: x0.clone(),
            cg_r: x0.clone(),
            cg_d: x0.clone(),
            cg_bd: x0.clone(),
            cg_z_next: x0.clone(),
            cg_r_next: x0.clone(),
            boundary_pa: x0.clone(),
            boundary_pb: x0.clone(),
            p: x0.clone(),
            outer: OuterLoop::new(cfg, x0),
            phase: Phase::Start,
            cg_r_squared: f64::NAN,
            cg_tolerance: f64::NAN,
            boundary_m_pa: f64::NAN,
            hits_boundary: false,
        }
    }

    /// What to do next: evaluate a point, provide a Hessian-vector product,
    /// or the run is over.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState, Step};
    ///
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let state = TrustRegionState::new(&cfg, &mut (), vec![2.0]);
    /// assert!(matches!(state.ask(), Step::Evaluate { .. }));
    /// ```
    pub fn ask(&self) -> Step<'_, V> {
        match self.outer.terminated {
            Some(t) => Step::Converged(t),
            None => match self.phase {
                Phase::Start => Step::Evaluate { x: &self.outer.x },
                Phase::CgSolve => Step::HessVec {
                    x: &self.outer.x,
                    p: &self.cg_d,
                },
                Phase::BoundaryComparePa => Step::HessVec {
                    x: &self.outer.x,
                    p: &self.boundary_pa,
                },
                Phase::BoundaryComparePb => Step::HessVec {
                    x: &self.outer.x,
                    p: &self.boundary_pb,
                },
                Phase::ModelPredict => Step::HessVec {
                    x: &self.outer.x,
                    p: &self.p,
                },
                Phase::EvaluateTrial => Step::Evaluate {
                    x: &self.outer.x_trial,
                },
            },
        }
    }

    /// Passes `f` and the gradient at the point last asked by
    /// [`Step::Evaluate`]; the next [`ask`](Self::ask) says what is next.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState, Step};
    ///
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = TrustRegionState::new(&cfg, &mut (), vec![2.0]);
    /// // f(x) = x^2 / 2 at x = 2: f = 2, g = 2
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]);
    /// assert!(matches!(state.ask(), Step::HessVec { .. } | Step::Converged(_)));
    /// ```
    pub fn tell(&mut self, cfg: &TrustRegionConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        if self.outer.terminated.is_some() {
            return;
        }
        let ok = grad.dim() == self.outer.x.dim();
        debug_assert!(ok, "tell: grad must have the length of x0");
        if !ok {
            self.outer.stop(Termination::NonFiniteValue);
            return;
        }
        match self.phase {
            Phase::Start => self.tell_start(cfg, ctx, f, grad),
            Phase::EvaluateTrial => self.tell_trial(cfg, ctx, f, grad),
            // A tell during CG solve, boundary compare, or model predict is a protocol violation.
            Phase::CgSolve
            | Phase::BoundaryComparePa
            | Phase::BoundaryComparePb
            | Phase::ModelPredict => {
                self.outer.stop(Termination::NonFiniteValue);
            }
        }
    }

    /// Passes the Hessian-vector product `H(x) · p` for the [`Step::HessVec`]
    /// last asked; the next [`ask`](Self::ask) says what is next.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState, Step};
    ///
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = TrustRegionState::new(&cfg, &mut (), vec![2.0]);
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]);
    /// if let Step::HessVec { p, .. } = state.ask() {
    ///     let hp = vec![p[0]]; // H = [[1]]
    ///     state.tell_hessp(&cfg, &mut (), &hp);
    /// }
    /// ```
    pub fn tell_hessp(&mut self, _cfg: &TrustRegionConfig, ctx: &mut V::Ctx, hp: &V) {
        if self.outer.terminated.is_some() {
            return;
        }
        let ok = hp.dim() == self.outer.x.dim();
        debug_assert!(ok, "tell_hessp: hp must have the length of x0");
        if !ok {
            self.outer.stop(Termination::NonFiniteValue);
            return;
        }
        match self.phase {
            Phase::CgSolve => {
                self.outer.nhev += 1;
                self.cg_bd.clone_from(hp);
                self.cg_step(ctx);
            }
            Phase::BoundaryComparePa => {
                self.outer.nhev += 1;
                // m(pa) = f + gᵀpa + ½paᵀ(H·pa)
                let gpa = self.outer.g.dot(ctx, &self.boundary_pa);
                let pap = self.boundary_pa.dot(ctx, hp);
                self.boundary_m_pa = self.outer.f + gpa + 0.5 * pap;
                if !self.boundary_m_pa.is_finite() {
                    self.outer.stop(Termination::NonFiniteValue);
                    return;
                }
                self.phase = Phase::BoundaryComparePb;
            }
            Phase::BoundaryComparePb => {
                self.outer.nhev += 1;
                // m(pb) = f + gᵀpb + ½pbᵀ(H·pb)
                let gpb = self.outer.g.dot(ctx, &self.boundary_pb);
                let pbp = self.boundary_pb.dot(ctx, hp);
                let m_pb = self.outer.f + gpb + 0.5 * pbp;
                if !m_pb.is_finite() {
                    self.outer.stop(Termination::NonFiniteValue);
                    return;
                }
                // Pick the boundary point with the lower model value.
                if self.boundary_m_pa < m_pb {
                    self.p.clone_from(&self.boundary_pa);
                } else {
                    self.p.clone_from(&self.boundary_pb);
                }
                self.hits_boundary = true;
                self.phase = Phase::ModelPredict;
            }
            Phase::ModelPredict => {
                self.outer.nhev += 1;
                if self.outer.propose(ctx, &self.p, hp, self.hits_boundary) {
                    self.phase = Phase::EvaluateTrial;
                }
            }
            // A tell_hessp during Start or EvaluateTrial is a protocol violation.
            Phase::Start | Phase::EvaluateTrial => {
                self.outer.stop(Termination::NonFiniteValue);
            }
        }
    }

    /// The last accepted iterate (`x0` before the first iteration).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState};
    /// let state = TrustRegionState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.x(), &vec![3.0]);
    /// ```
    pub fn x(&self) -> &V {
        &self.outer.x
    }

    /// `f` at [`x`](Self::x); NaN before the first `tell`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState};
    /// let state = TrustRegionState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert!(state.f().is_nan());
    /// ```
    pub fn f(&self) -> f64 {
        self.outer.f
    }

    /// The gradient at [`x`](Self::x).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState};
    /// let state = TrustRegionState::new(&TrustRegionConfig::scipy_default(2), &mut (), vec![3.0, 4.0]);
    /// assert_eq!(state.grad().len(), 2);
    /// ```
    pub fn grad(&self) -> &V {
        &self.outer.g
    }

    /// The current trust radius.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState};
    /// let state = TrustRegionState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.trust_radius(), 1.0);
    /// ```
    pub fn trust_radius(&self) -> f64 {
        self.outer.trust_radius
    }

    /// Accepted iterations (SciPy's `nit`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState};
    /// let state = TrustRegionState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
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
    /// # use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState};
    /// let state = TrustRegionState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.evaluations(), 0);
    /// ```
    pub fn evaluations(&self) -> usize {
        self.outer.nfev
    }

    /// Gradient evaluations (SciPy's `njev`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState};
    /// let state = TrustRegionState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.gradient_requests(), 0);
    /// ```
    pub fn gradient_requests(&self) -> usize {
        self.outer.njev
    }

    /// Hessian-vector product requests (SciPy's `nhev` for the `hessp=` path).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState};
    /// let state = TrustRegionState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.hess_vec_requests(), 0);
    /// ```
    pub fn hess_vec_requests(&self) -> usize {
        self.outer.nhev
    }

    /// Why the run ended, `None` while it is running.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::{TrustRegionConfig, TrustRegionState};
    /// let state = TrustRegionState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.termination(), None);
    /// ```
    pub fn termination(&self) -> Option<Termination> {
        self.outer.terminated
    }
}

impl<V: Vector> TrustRegionState<V> {
    /// The initial evaluation at `x0`.
    fn tell_start(&mut self, cfg: &TrustRegionConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        if self.outer.start(cfg, ctx, f, grad) {
            self.start_subproblem(ctx);
        }
    }

    /// Starts the CG subproblem solve at the current iterate.
    fn start_subproblem(&mut self, ctx: &mut V::Ctx) {
        // tolerance = min(0.5, sqrt(||g||₂)) * ||g||₂
        self.cg_tolerance = 0.5f64.min(self.outer.g_norm.sqrt()) * self.outer.g_norm;
        // Stop if the gradient is already below the tolerance.
        if self.outer.g_norm < self.cg_tolerance {
            // p = 0, hits_boundary = false. Go directly to model prediction.
            self.p.clone_from(&self.cg_z);
            self.p.scale(ctx, 0.0);
            self.hits_boundary = false;
            self.phase = Phase::ModelPredict;
            return;
        }
        // z = 0, r = g, d = -g
        self.cg_z.clone_from(&self.outer.g);
        self.cg_z.scale(ctx, 0.0);
        self.cg_r.clone_from(&self.outer.g);
        self.cg_d.clone_from(&self.outer.g);
        self.cg_d.scale(ctx, -1.0);
        self.cg_r_squared = self.cg_r.dot(ctx, &self.cg_r);
        if !self.cg_r_squared.is_finite() {
            self.outer.stop(Termination::NonFiniteValue);
            return;
        }
        self.phase = Phase::CgSolve;
    }

    /// One step of the CG subproblem solver (Steihaug's method).
    fn cg_step(&mut self, ctx: &mut V::Ctx) {
        // dBd = d · (H·d)
        let dbd = self.cg_d.dot(ctx, &self.cg_bd);
        if !dbd.is_finite() {
            self.outer.stop(Termination::NonFiniteValue);
            return;
        }
        if dbd <= 0.0 {
            // Non-positive curvature: go to the trust-region boundary.
            // SciPy evaluates the model at both boundary intersection points
            // (self(pa) and self(pb), each one HessVec request) and picks the
            // lower. Set up the comparison: pa = z + ta·d, pb = z + tb·d.
            let (ta, tb) = self.boundary_intersections(ctx);
            self.boundary_pa.clone_from(&self.cg_z);
            self.boundary_pa.axpy(ctx, ta, &self.cg_d);
            self.boundary_pb.clone_from(&self.cg_z);
            self.boundary_pb.axpy(ctx, tb, &self.cg_d);
            self.phase = Phase::BoundaryComparePa;
            return;
        }
        // alpha = rᵀr / dᵀHd
        let alpha = self.cg_r_squared / dbd;
        // z_next = z + alpha·d (into pre-allocated workspace)
        self.cg_z_next.clone_from(&self.cg_z);
        self.cg_z_next.axpy(ctx, alpha, &self.cg_d);
        let z_next_norm = self.cg_z_next.norm(ctx);
        if !z_next_norm.is_finite() {
            self.outer.stop(Termination::NonFiniteValue);
            return;
        }
        if z_next_norm >= self.outer.trust_radius {
            // Step exceeds trust radius: go to the boundary. SciPy picks
            // p = z + tb·d (the positive root) without a model comparison.
            let (_ta, tb) = self.boundary_intersections(ctx);
            self.p.clone_from(&self.cg_z);
            self.p.axpy(ctx, tb, &self.cg_d);
            self.hits_boundary = true;
            self.phase = Phase::ModelPredict;
            return;
        }
        // r_next = r + alpha·Bd (into pre-allocated workspace)
        self.cg_r_next.clone_from(&self.cg_r);
        self.cg_r_next.axpy(ctx, alpha, &self.cg_bd);
        let r_next_squared = self.cg_r_next.dot(ctx, &self.cg_r_next);
        if !r_next_squared.is_finite() {
            self.outer.stop(Termination::NonFiniteValue);
            return;
        }
        if r_next_squared.sqrt() < self.cg_tolerance {
            // CG converged: p = z_next, interior.
            self.p.clone_from(&self.cg_z_next);
            self.hits_boundary = false;
            self.phase = Phase::ModelPredict;
            return;
        }
        // beta = r_nextᵀr_next / rᵀr
        let beta = r_next_squared / self.cg_r_squared;
        // d_next = -r_next + beta·d
        self.cg_d.scale(ctx, beta);
        self.cg_d.axpy(ctx, -1.0, &self.cg_r_next);
        // Update state: swap z/r with the next buffers (no allocation).
        std::mem::swap(&mut self.cg_z, &mut self.cg_z_next);
        std::mem::swap(&mut self.cg_r, &mut self.cg_r_next);
        self.cg_r_squared = r_next_squared;
        // Continue CG loop: next ask is HessVec for the new d.
    }

    /// Solves `‖z + t·d‖₂ == trust_radius` for `t`, returning `(ta, tb)`
    /// sorted from low to high. Uses the numerically stable form from
    /// SciPy's `get_boundaries_intersections` (Matrix Computations p. 97).
    fn boundary_intersections(&self, ctx: &mut V::Ctx) -> (f64, f64) {
        let a = self.cg_d.dot(ctx, &self.cg_d);
        let b = 2.0 * self.cg_z.dot(ctx, &self.cg_d);
        let c = self.cg_z.dot(ctx, &self.cg_z) - self.outer.trust_radius * self.outer.trust_radius;
        let sqrt_discriminant = (b * b - 4.0 * a * c).sqrt();
        // Numerically stable form (Matrix Computations p. 97).
        let aux = b + sqrt_discriminant.copysign(b);
        let ta = -aux / (2.0 * a);
        let tb = -2.0 * c / aux;
        if ta <= tb {
            (ta, tb)
        } else {
            (tb, ta)
        }
    }

    /// The trial point evaluation: judge the step, apply it if accepted, and
    /// start the next subproblem.
    fn tell_trial(
        &mut self,
        cfg: &TrustRegionConfig,
        ctx: &mut V::Ctx,
        f_trial: f64,
        grad_trial: &V,
    ) {
        let g_trial_norm = grad_trial.norm(ctx);
        let Some(accepted) = self.outer.judge(cfg, f_trial, g_trial_norm) else {
            return;
        };
        if accepted {
            self.outer.accept(f_trial, grad_trial, g_trial_norm);
        }
        if self.outer.end_iteration(cfg) {
            self.start_subproblem(ctx);
        }
    }
}
