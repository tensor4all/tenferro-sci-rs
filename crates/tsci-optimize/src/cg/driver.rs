//! Closure drivers for nonlinear conjugate gradient.

use super::{CgConfig, CgState, Step, Termination};
use crate::finite_diff::{approx_fprime, StepSize};
use crate::Vector;

/// Final result of a conjugate-gradient run.
///
/// # Examples
///
/// ~~~
/// let report = tsci_optimize::cg::fmin_cg(|x: &[f64]| x[0] * x[0], vec![1.0]);
/// assert!(report.evaluations >= report.iterations + 1);
/// ~~~
#[derive(Clone, Debug)]
pub struct Report<V> {
    /// Last accepted point.
    pub x: V,
    /// Objective at x.
    pub f: f64,
    /// Gradient at x.
    pub grad: V,
    /// Why the solver stopped.
    pub termination: Termination,
    /// Accepted iterations, SciPy nit.
    pub iterations: usize,
    /// Objective evaluations, SciPy nfev.
    pub evaluations: usize,
    /// Gradient requests, SciPy njev.
    pub gradient_requests: usize,
    /// Fallback calls to Wolfe2.
    pub wolfe2_calls: usize,
    /// PR+ descent checks on strong-Wolfe candidates.
    pub extra_condition_checks: usize,
    /// Strong-Wolfe candidates rejected by the PR+ descent condition.
    pub extra_condition_rejections: usize,
}

fn report<V: Vector>(state: CgState<V>, termination: Termination) -> Report<V> {
    Report {
        x: state.x().clone(),
        f: state.f(),
        grad: state.grad().clone(),
        termination,
        iterations: state.iterations(),
        evaluations: state.evaluations(),
        gradient_requests: state.gradient_requests(),
        wolfe2_calls: state.wolfe2_calls(),
        extra_condition_checks: state.extra_condition_checks(),
        extra_condition_rejections: state.extra_condition_rejections(),
    }
}

fn same_vector<V: Vector>(ctx: &mut V::Ctx, a: &V, b: &V, scratch: &mut V) -> bool {
    scratch.clone_from(a);
    scratch.axpy(ctx, -1.0, b);
    scratch.norm_inf(ctx) == 0.0
}

/// Minimizes with a combined objective and analytic-gradient callback.
///
/// The callback evaluates value and gradient together. The driver caches both at the most recent
/// point, while the state counts only the fields requested by SciPy's line-search protocol.
///
/// # Examples
///
/// ~~~
/// use tsci_optimize::cg::{CgConfig, Termination};
/// let f = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
///     g[0] = x[0] - 3.0;
///     0.5 * (x[0] - 3.0).powi(2)
/// };
/// let report = tsci_optimize::cg::minimize(f, vec![0.0], &CgConfig::scipy_default(1), &mut ());
/// assert_eq!(report.termination, Termination::GradTol);
/// ~~~
pub fn minimize<V, F>(mut f: F, x0: V, cfg: &CgConfig, ctx: &mut V::Ctx) -> Report<V>
where
    V: Vector,
    F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
{
    let mut state = CgState::new(cfg, ctx, x0.clone());
    let mut cache_x = x0.clone();
    let mut cache_g = x0.clone();
    let mut scratch = x0.clone();
    let mut point = x0;
    let mut cache_f = f64::NAN;
    let mut cache_valid = false;
    let (mut value_known, mut gradient_known) = (false, false);
    let termination = loop {
        match state.ask() {
            Step::Evaluate { x } => {
                point.clone_from(x);
                if !cache_valid || !same_vector(ctx, &point, &cache_x, &mut scratch) {
                    cache_x.clone_from(&point);
                    cache_valid = true;
                    value_known = false;
                    gradient_known = false;
                }
                if !value_known || !gradient_known {
                    cache_f = f(ctx, &point, &mut cache_g);
                    value_known = true;
                    gradient_known = true;
                }
                let needs = state.needs();
                let value = needs.value().then_some(cache_f);
                let gradient = needs.gradient().then_some(&cache_g);
                state.tell_parts(cfg, ctx, value, gradient);
            }
            Step::Converged(reason) => break reason,
        }
    };
    report(state, termination)
}

/// Minimizes an objective using SciPy fmin_cg's default forward-difference gradient.
///
/// The absolute perturbation is sqrt(f64::EPSILON), matching fmin_cg's default epsilon.
///
/// # Examples
///
/// ~~~
/// let report = tsci_optimize::cg::minimize_numerical(
///     |x: &[f64]| (x[0] - 2.0).powi(2),
///     vec![0.0],
///     &tsci_optimize::cg::CgConfig::scipy_default(1),
/// );
/// assert!((report.x[0] - 2.0).abs() < 1e-4);
/// ~~~
pub fn minimize_numerical<F>(mut f: F, x0: Vec<f64>, cfg: &CgConfig) -> Report<Vec<f64>>
where
    F: FnMut(&[f64]) -> f64,
{
    let mut ctx = ();
    let mut state = CgState::new(cfg, &mut ctx, x0.clone());
    let mut cache_x = x0.clone();
    let mut cache_f = f64::NAN;
    let mut cache_g = vec![0.0; x0.len()];
    let mut point = x0;
    let mut cache_valid = false;
    let (mut value_known, mut gradient_known) = (false, false);
    let termination = loop {
        match state.ask() {
            Step::Evaluate { x } => {
                point.clone_from(x);
                if !cache_valid || point != cache_x {
                    cache_x.clone_from(&point);
                    cache_valid = true;
                    value_known = false;
                    gradient_known = false;
                }
                let needs = state.needs();
                if needs.value() && !value_known {
                    cache_f = f(&point);
                    value_known = true;
                }
                if needs.gradient() && !gradient_known {
                    // Wolfe2 asks for the value before the gradient at each trial point, so the
                    // cached value is the base evaluation needed by `approx_fprime`.
                    debug_assert!(
                        value_known,
                        "a CG finite-difference gradient needs the cached value at this point"
                    );
                    let base = cache_f;
                    let mut probe_calls = 0usize;
                    let jac = approx_fprime(
                        &point,
                        |probe: &[f64]| {
                            if probe == point.as_slice() {
                                base
                            } else {
                                probe_calls += 1;
                                f(probe)
                            }
                        },
                        Some(StepSize::Scalar(f64::EPSILON.sqrt())),
                    );
                    let jac = match jac {
                        Ok(jac) => jac,
                        Err(_) => {
                            state.add_evaluations(probe_calls);
                            state.abort(Termination::NonFiniteValue);
                            break Termination::NonFiniteValue;
                        }
                    };
                    for (i, entry) in cache_g.iter_mut().enumerate() {
                        *entry = jac.get(0, i).unwrap_or(f64::NAN);
                    }
                    state.add_evaluations(probe_calls);
                    gradient_known = true;
                }
                let value = needs.value().then_some(cache_f);
                let gradient = needs.gradient().then_some(&cache_g);
                state.tell_parts(cfg, &mut ctx, value, gradient);
            }
            Step::Converged(reason) => break reason,
        }
    };
    report(state, termination)
}

/// SciPy fmin_cg with default solver parameters and numerical gradient.
///
/// For custom tolerances or iteration limits use minimize_numerical with CgConfig.
///
/// # Examples
///
/// ~~~
/// let report = tsci_optimize::cg::fmin_cg(|x: &[f64]| (x[0] - 1.0).powi(2), vec![3.0]);
/// assert!((report.x[0] - 1.0).abs() < 1e-4);
/// ~~~
pub fn fmin_cg<F>(f: F, x0: Vec<f64>) -> Report<Vec<f64>>
where
    F: FnMut(&[f64]) -> f64,
{
    let cfg = CgConfig::scipy_default(x0.len());
    minimize_numerical(f, x0, &cfg)
}
