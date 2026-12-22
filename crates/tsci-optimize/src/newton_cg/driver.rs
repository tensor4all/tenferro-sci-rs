//! Closure drivers for Newton-CG.

use super::{NewtonCgConfig, NewtonCgState, Step, Termination};
use crate::Vector;

/// Final result of a Newton-CG run.
///
/// # Examples
///
/// ```
/// use tsci_optimize::newton_cg::{minimize, NewtonCgConfig, Termination};
///
/// // f(x) = (x - 3)^2 / 2, f'(x) = x - 3, H(x) = 1
/// let f = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
///     g[0] = x[0] - 3.0;
///     0.5 * (x[0] - 3.0) * (x[0] - 3.0)
/// };
/// let hessp = |_: &mut (), _x: &Vec<f64>, p: &Vec<f64>, hp: &mut Vec<f64>| {
///     hp[0] = p[0];
/// };
/// let rep = minimize(f, hessp, vec![0.0], &NewtonCgConfig::scipy_default(1), &mut ());
/// assert_eq!(rep.termination, Termination::Success);
/// assert!((rep.x[0] - 3.0).abs() < 1e-4);
/// ```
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
    /// Hessian-vector product requests, SciPy nhev (hessp path).
    pub hess_vec_requests: usize,
}

fn report<V: Vector>(state: NewtonCgState<V>, termination: Termination) -> Report<V> {
    Report {
        x: state.x().clone(),
        f: state.f(),
        grad: state.grad().clone(),
        termination,
        iterations: state.iterations(),
        evaluations: state.evaluations(),
        gradient_requests: state.gradient_requests(),
        hess_vec_requests: state.hess_vec_requests(),
    }
}

/// Minimizes with a combined objective+gradient callback and a Hessian-vector product
/// callback.
///
/// The objective callback evaluates value and gradient together, as in
/// [`crate::cg::minimize`]. The Hessian-vector callback receives the current iterate `x`
/// and a direction `p`, and writes `H(x) · p` into `hp`. It is called once per CG inner
/// iteration; the caller may answer by automatic differentiation, finite differences,
/// closed form, or by multiplying a cached dense Hessian.
///
/// # Examples
///
/// ```
/// use tsci_optimize::newton_cg::{minimize, NewtonCgConfig, Termination};
///
/// // Rosenbrock's function with analytic gradient and Hessian-vector product.
/// let rosen = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
///     let (a, b) = (x[0], x[1]);
///     g[0] = -2.0 * (1.0 - a) - 400.0 * a * (b - a * a);
///     g[1] = 200.0 * (b - a * a);
///     (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2)
/// };
/// let rosen_hessp = |_: &mut (), x: &Vec<f64>, p: &Vec<f64>, hp: &mut Vec<f64>| {
///     let (a, b) = (x[0], x[1]);
///     let h00 = 2.0 - 400.0 * b + 1200.0 * a * a;
///     let h01 = -400.0 * a;
///     let h11 = 200.0;
///     hp[0] = h00 * p[0] + h01 * p[1];
///     hp[1] = h01 * p[0] + h11 * p[1];
/// };
/// let rep = minimize(rosen, rosen_hessp, vec![-1.2, 1.0],
///     &NewtonCgConfig::scipy_default(2), &mut ());
/// assert_eq!(rep.termination, Termination::Success);
/// assert!((rep.x[0] - 1.0).abs() < 1e-3 && (rep.x[1] - 1.0).abs() < 1e-3);
/// ```
pub fn minimize<V, F, H>(
    mut f: F,
    mut hessp: H,
    x0: V,
    cfg: &NewtonCgConfig,
    ctx: &mut V::Ctx,
) -> Report<V>
where
    V: Vector,
    F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
    H: FnMut(&mut V::Ctx, &V, &V, &mut V),
{
    let mut state = NewtonCgState::new(cfg, ctx, x0.clone());
    let mut grad = x0.clone();
    let mut hp = x0.clone();
    let mut point = x0.clone();
    let mut dir = x0;
    let termination = loop {
        match state.ask() {
            Step::Evaluate { x } => {
                point.clone_from(x);
                let value = f(ctx, &point, &mut grad);
                state.tell(cfg, ctx, value, &grad);
            }
            Step::HessVec { x, p } => {
                point.clone_from(x);
                dir.clone_from(p);
                hessp(ctx, &point, &dir, &mut hp);
                state.tell_hessp(cfg, ctx, &hp);
            }
            Step::Converged(reason) => break reason,
        }
    };
    report(state, termination)
}

/// SciPy `fmin_ncg` with default solver parameters: minimizes with a combined
/// objective+gradient callback and a Hessian-vector product callback.
///
/// # Examples
///
/// ```
/// use tsci_optimize::newton_cg::{fmin_ncg, Termination};
///
/// let f = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
///     g[0] = x[0] - 3.0;
///     0.5 * (x[0] - 3.0) * (x[0] - 3.0)
/// };
/// let hessp = |_: &mut (), _x: &Vec<f64>, p: &Vec<f64>, hp: &mut Vec<f64>| {
///     hp[0] = p[0];
/// };
/// let rep = fmin_ncg(f, hessp, vec![0.0], &mut ());
/// assert_eq!(rep.termination, Termination::Success);
/// assert!((rep.x[0] - 3.0).abs() < 1e-4);
/// ```
pub fn fmin_ncg<V, F, H>(f: F, hessp: H, x0: V, ctx: &mut V::Ctx) -> Report<V>
where
    V: Vector,
    F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
    H: FnMut(&mut V::Ctx, &V, &V, &mut V),
{
    let cfg = NewtonCgConfig::scipy_default(x0.dim());
    minimize(f, hessp, x0, &cfg, ctx)
}
