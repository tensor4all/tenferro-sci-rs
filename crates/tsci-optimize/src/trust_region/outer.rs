//! The outer trust-region loop, shared by every subproblem solver of this
//! module.
//!
//! Semantics derived from reading SciPy v1.16.3 (commit
//! b9105ccc2237f57acb1060202cd77f6dd264fb34)
//! `scipy/optimize/_trustregion.py` (`_minimize_trust_region`,
//! `BaseQuadraticSubproblem`); the Rust is not a translation. SciPy is BSD-3-Clause (`LICENSE-BSD-3-Clause-scipy`).
//!
//! A solver's state machine holds one [`OuterLoop`] and decides only how a step
//! `p` is found and which evaluations that takes. The iterate, the trust
//! radius, step acceptance, the stopping rules and the counters live here.

use super::config::TrustRegionConfig;
use super::state::Termination;
use crate::Vector;

/// The part of a trust-region run that does not depend on the subproblem solver.
#[derive(Clone, Debug)]
pub(super) struct OuterLoop<V> {
    /// Current accepted iterate.
    pub(super) x: V,
    /// Objective at `x`; NaN before [`start`](Self::start).
    pub(super) f: f64,
    /// Gradient at `x`.
    pub(super) g: V,
    /// `‖g‖₂`.
    pub(super) g_norm: f64,
    pub(super) trust_radius: f64,
    /// Trial point `x + p` of the last [`propose`](Self::propose).
    pub(super) x_trial: V,
    /// Model value `m(p)` and whether `p` lies on the trust boundary.
    predicted_value: f64,
    hits_boundary: bool,
    /// SciPy's `nit`, `nfev`, `njev`; `nhev` is counted by the solver.
    pub(super) iterations: usize,
    pub(super) nfev: usize,
    pub(super) njev: usize,
    pub(super) nhev: usize,
    pub(super) terminated: Option<Termination>,
}

impl<V: Vector> OuterLoop<V> {
    pub(super) fn new(cfg: &TrustRegionConfig, x0: V) -> Self {
        Self {
            g: x0.clone(),
            x_trial: x0.clone(),
            x: x0,
            f: f64::NAN,
            g_norm: f64::NAN,
            trust_radius: cfg.initial_trust_radius(),
            predicted_value: f64::NAN,
            hits_boundary: false,
            iterations: 0,
            nfev: 0,
            njev: 0,
            nhev: 0,
            terminated: None,
        }
    }

    pub(super) fn stop(&mut self, reason: Termination) {
        self.terminated = Some(reason);
    }

    /// Takes the evaluation at `x0`. Returns whether the run goes on.
    pub(super) fn start(
        &mut self,
        cfg: &TrustRegionConfig,
        ctx: &mut V::Ctx,
        f: f64,
        grad: &V,
    ) -> bool {
        self.nfev += 1;
        self.njev += 1;
        let g_norm = grad.norm(ctx);
        if !(f.is_finite() && g_norm.is_finite()) {
            self.stop(Termination::NonFiniteValue);
            return false;
        }
        self.f = f;
        self.g.clone_from(grad);
        self.g_norm = g_norm;
        // SciPy: while m.jac_mag >= gtol — do not even start if the gradient
        // is small enough.
        if g_norm < cfg.gtol() {
            self.stop(Termination::GradTol);
            return false;
        }
        true
    }

    /// Takes the subproblem's step `p` with its product `hp = H·p`: computes the
    /// model prediction `m(p) = f + gᵀp + ½pᵀ(H·p)` and the trial point `x + p`.
    /// Returns whether the run goes on.
    pub(super) fn propose(&mut self, ctx: &mut V::Ctx, p: &V, hp: &V, hits_boundary: bool) -> bool {
        self.predicted_value = self.f + self.g.dot(ctx, p) + 0.5 * p.dot(ctx, hp);
        if !self.predicted_value.is_finite() {
            self.stop(Termination::NonFiniteValue);
            return false;
        }
        self.hits_boundary = hits_boundary;
        self.x_trial.clone_from(&self.x);
        self.x_trial.axpy(ctx, 1.0, p);
        true
    }

    /// Judges the trial point from its objective and gradient norm: counts the
    /// iteration, updates the trust radius and returns whether the step is
    /// accepted, or `None` if the run ended. The iterate does not change; an
    /// accepted step is applied by [`accept`](Self::accept).
    pub(super) fn judge(
        &mut self,
        cfg: &TrustRegionConfig,
        f_trial: f64,
        g_trial_norm: f64,
    ) -> Option<bool> {
        self.nfev += 1;
        if !(f_trial.is_finite() && g_trial_norm.is_finite()) {
            self.stop(Termination::NonFiniteValue);
            return None;
        }
        let actual_reduction = self.f - f_trial;
        let predicted_reduction = self.f - self.predicted_value;
        if predicted_reduction <= 0.0 {
            self.stop(Termination::BadApproximation);
            return None;
        }
        let rho = actual_reduction / predicted_reduction;
        if rho < 0.25 {
            self.trust_radius *= 0.25;
        } else if rho > 0.75 && self.hits_boundary {
            self.trust_radius = (2.0 * self.trust_radius).min(cfg.max_trust_radius());
        }
        self.iterations += 1;
        Some(rho > cfg.eta())
    }

    /// Moves to the trial point. SciPy's `ScalarFunction` evaluates `fun` at
    /// every trial point but `jac` only at accepted ones, so `njev` is counted
    /// here and not in [`judge`](Self::judge).
    pub(super) fn accept(&mut self, f_trial: f64, grad_trial: &V, g_trial_norm: f64) {
        self.njev += 1;
        self.x.clone_from(&self.x_trial);
        self.f = f_trial;
        self.g.clone_from(grad_trial);
        self.g_norm = g_trial_norm;
    }

    /// The stopping rules at the end of an outer iteration, in SciPy's order.
    /// Returns whether the run goes on.
    pub(super) fn end_iteration(&mut self, cfg: &TrustRegionConfig) -> bool {
        if self.g_norm < cfg.gtol() {
            self.stop(Termination::GradTol);
            return false;
        }
        if self.iterations >= cfg.maxiter() {
            self.stop(Termination::MaxIter);
            return false;
        }
        true
    }
}

/// Solves `‖z + t·d‖₂ = trust_radius` for `t`, returning the two roots from low
/// to high (SciPy's `get_boundaries_intersections`). They are NaN or infinite
/// for `d = 0` and when the line misses the boundary.
pub(super) fn boundary_intersections<V: Vector>(
    ctx: &mut V::Ctx,
    z: &V,
    d: &V,
    trust_radius: f64,
) -> (f64, f64) {
    let a = d.dot(ctx, d);
    let b = 2.0 * z.dot(ctx, d);
    let c = z.dot(ctx, z) - trust_radius * trust_radius;
    quadratic_roots(a, b, c)
}

/// The roots of `a t² + b t + c = 0` from low to high, in the numerically
/// stable form of Golub & Van Loan, *Matrix Computations*, p. 97. Which of the
/// two expressions is the larger root depends on the sign of `b`.
fn quadratic_roots(a: f64, b: f64, c: f64) -> (f64, f64) {
    let sqrt_discriminant = (b * b - 4.0 * a * c).sqrt();
    let aux = b + sqrt_discriminant.copysign(b);
    let ta = -aux / (2.0 * a);
    let tb = -2.0 * c / aux;
    if ta <= tb {
        (ta, tb)
    } else {
        (tb, ta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roots_are_ordered_for_every_sign_of_b() {
        // Exact in binary floating point.
        assert_eq!(quadratic_roots(1.0, 2.0, -3.0), (-3.0, 1.0));
        assert_eq!(quadratic_roots(1.0, -2.0, -3.0), (-1.0, 3.0));
        assert_eq!(quadratic_roots(2.0, 0.0, -8.0), (-2.0, 2.0));
        assert_eq!(quadratic_roots(2.0, -0.0, -8.0), (-2.0, 2.0));
    }

    #[test]
    fn degenerate_quadratics_have_no_finite_root_pair() {
        for (a, b, c) in [(1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, f64::NAN, -1.0)] {
            let (lo, hi) = quadratic_roots(a, b, c);
            assert!(!(lo.is_finite() && hi.is_finite()), "{a} {b} {c}");
        }
    }

    #[test]
    fn boundary_points_lie_on_the_boundary() {
        // z = (0, 3), d = (1, 0), radius 5: t = ±4.
        let (z, d) = (vec![0.0, 3.0], vec![1.0, 0.0]);
        assert_eq!(boundary_intersections(&mut (), &z, &d, 5.0), (-4.0, 4.0));
    }
}
